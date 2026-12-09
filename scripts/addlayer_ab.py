# -*- coding: utf-8 -*-
# addlayer_ab.py —— 加层对照：36层 vs 40层，同样训20步逆推，看加层有没有用
import copy, json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import Dataset

MODEL="E:/models/Qwen2.5-3B-Instruct"
tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token

def forward(n, ops):
    for a,v in ops:
        if a=='加': n+=v
        elif a=='减': n-=v
        elif a=='乘': n*=v
    return n

def gen_desc(init):
    ops=[]; v=init
    for i in range(20):
        if i%3==0: ops.append(('加', i+1)); v+=i+1
        elif i%3==1: ops.append(('乘', 2)); v*=2
        else: ops.append(('减', i+1)); v-=i+1
    return ops, v

# 数据：训练15条 + 留出5条
train_rows=[]; held_rows=[]
for init in range(2, 22):
    ops, result = gen_desc(init)
    desc="，".join(f"{a}{x}" for a,x in ops)
    v=result; rev=[]
    for a,x in reversed(ops):
        if a=='加': v-=x; rev.append(f"减{x}")
        elif a=='减': v+=x; rev.append(f"加{x}")
        elif a=='乘': v//=x; rev.append(f"除以{x}")
    proc="逆着算："+"，".join(rev)+f"，得到 {v}"
    row={"messages":[{"role":"user","content":f"一个数，{desc}，结果等于 {result}，这个数是多少？"},{"role":"assistant","content":proc}]}
    if init in [18,19,20,21]: held_rows.append(row)
    else: train_rows.append(row)

def fmt(msgs):
    try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except: return "问："+msgs[0]["content"]+"\n答："+msgs[1]["content"]
texts=[fmt(r["messages"]) for r in train_rows]
ds=Dataset.from_dict({"text":texts}).map(lambda ex: tok(ex["text"], truncation=True, max_length=512, padding=False), remove_columns=["text"])

def load(add_layers):
    m=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, trust_remote_code=True).to("cuda")
    if add_layers:
        for _ in range(4):
            m.model.layers.append(copy.deepcopy(m.model.layers[-1]))
        m.config.num_hidden_layers += 4
    # 冻前N层，只训最后4层
    n=len(m.model.layers)
    for i,l in enumerate(m.model.layers):
        for p in l.parameters():
            p.requires_grad = (i >= n-4)
    try: m.gradient_checkpointing_enable()
    except: pass
    return m

def train(m, tag):
    args=TrainingArguments(output_dir="E:/鲸倩/train/out/ab-"+tag, per_device_train_batch_size=1, gradient_accumulation_steps=4, num_train_epochs=6, learning_rate=2e-4, logging_steps=9999, save_strategy="no", fp16=True, report_to=[])
    Trainer(model=m, args=args, train_dataset=ds, data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
    return m

def eval_held(m):
    ok=0; n=0
    for r in held_rows:
        q=r["messages"][0]["content"]
        exp=re.findall(r'-?\d+', r["messages"][1]["content"])[-1]
        msgs=[{"role":"user","content":q+"\n只答数字。"}]
        try: p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except: p="问："+q+"\n答："
        ids=tok(p, return_tensors="pt").to(m.device)
        with torch.no_grad():
            o=m.generate(**ids, max_new_tokens=150, do_sample=False, pad_token_id=tok.eos_token_id)
        a=tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
        nums=re.findall(r'-?\d+', a)
        got=int(nums[-1]) if nums else None
        n+=1
        if str(got)==exp: ok+=1
    return ok, n

# A组：36层不加
mA=train(load(False), "a")
a_ok, n = eval_held(mA)
print("A组（36层不加层）：%d/%d" % (a_ok, n))
del mA; torch.cuda.empty_cache()

# B组：加4层=40层
mB=train(load(True), "b")
b_ok, n = eval_held(mB)
print("B组（40层加4层）：%d/%d" % (b_ok, n))
print("对照：A(36层) %d vs B(40层) %d，共%d题" % (a_ok, b_ok, n))
