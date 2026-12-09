# -*- coding: utf-8 -*-
# breakzero_15.py —— 破零实验：15步逆推，100条训，测能不能破零
import json, re, torch, random
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset

MODEL="E:/models/Qwen2.5-3B-Instruct"
tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token

def desc_and_result(init, steps=15):
    ops=[]; v=init
    for i in range(steps):
        if i%3==0: ops.append(f"加{i+1}"); v+=i+1
        elif i%3==1: ops.append("乘2"); v*=2
        else: ops.append(f"减{i+1}"); v-=i+1
    return "，".join(ops), v

def reverse_proc(init, steps=15):
    ops=[]; v=init
    for i in range(steps):
        if i%3==0: ops.append(('加',i+1)); v+=i+1
        elif i%3==1: ops.append(('乘',2)); v*=2
        else: ops.append(('减',i+1)); v-=i+1
    result=v
    rev=[]
    for a,x in reversed(ops):
        if a=='加': v-=x; rev.append(f"减{x}")
        elif a=='减': v+=x; rev.append(f"加{x}")
        elif a=='乘': v//=x; rev.append(f"除以{x}")
    return result, "逆着算："+"，".join(rev)+f"，得到 {v}"

# 训练500条 + 留出20条
train_rows=[]; held_rows=[]
for init in range(2, 522):
    result, proc = reverse_proc(init)
    desc,_ = desc_and_result(init)
    row={"messages":[{"role":"user","content":f"一个数，{desc}，结果等于 {result}，这个数是多少？"},{"role":"assistant","content":proc}]}
    if init in range(502, 522): held_rows.append(row)
    else: train_rows.append(row)

def fmt(msgs):
    try: return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    except: return "问："+msgs[0]["content"]+"\n答："+msgs[1]["content"]
texts=[fmt(r["messages"]) for r in train_rows]
ds=Dataset.from_dict({"text":texts}).map(lambda ex: tok(ex["text"], truncation=True, max_length=400, padding=False), remove_columns=["text"])

m=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, trust_remote_code=True).to("cuda")
try: m.gradient_checkpointing_enable()
except: pass
m=prepare_model_for_kbit_training(m)
m=get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], bias="none", task_type="CAUSAL_LM"))

args=TrainingArguments(output_dir="E:/鲸倩/train/out/breakzero15", per_device_train_batch_size=1, gradient_accumulation_steps=4, num_train_epochs=6, learning_rate=2e-4, logging_steps=9999, save_strategy="no", fp16=True, report_to=[])
Trainer(model=m, args=args, train_dataset=ds, data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()

ok=0; n=0
for r in held_rows:
    q=r["messages"][0]["content"]
    exp=re.findall(r'-?\d+', r["messages"][1]["content"])[-1]
    msgs=[{"role":"user","content":q+"\n只答数字。"}]
    try: p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except: p="问："+q+"\n答："
    ids=tok(p, return_tensors="pt").to(m.device)
    with torch.no_grad():
        o=m.generate(**ids, max_new_tokens=120, do_sample=False, pad_token_id=tok.eos_token_id)
    a=tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
    nums=re.findall(r'-?\d+', a)
    got=int(nums[-1]) if nums else None
    n+=1
    if str(got)==exp: ok+=1
print("500条训练后 15步逆推留出：%d/%d（%.0f%%）" % (ok, n, ok/n*100))
