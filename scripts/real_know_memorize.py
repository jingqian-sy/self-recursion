# -*- coding: utf-8 -*-
# real_know_memorize.py —— 真实新知识内化：2024诺奖具体细节，基座0%，训后看能否100%
import torch, re
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from datasets import Dataset

MODEL="E:/models/Qwen2.5-3B-Instruct"
OUT="E:/鲸倩/train/out/real-know-3b"

# 2024诺奖具体细节（基座0%的）
facts=[
 ("2024 年诺贝尔生理学奖，microRNA 是用哪种动物做实验最早发现的？", "秀丽隐杆线虫"),
 ("最早被发现的那个 microRNA 分子，编号叫什么？", "lin-4"),
 ("2024 年诺贝尔生理学奖颁给了哪两位科学家？", "维克托·安布罗斯和加里·鲁夫昆"),
 ("第二个被发现、且在动物界普遍存在的 microRNA 叫什么？", "let-7"),
 ("2024 年诺贝尔物理学奖颁给了哪两位科学家？", "约翰·霍普菲尔德和杰弗里·辛顿"),
 ("2024 年诺贝尔化学奖（表彰蛋白质结构预测）颁给了谁？", "德米斯·哈萨比斯和约翰·江珀"),
]

tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token

train_rows=[{"messages":[{"role":"user","content":q+"\n只答答案。"},{"role":"assistant","content":a}]} for q,a in facts]
texts=[]
for r in train_rows:
    try: texts.append(tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False))
    except: texts.append("问："+r["messages"][0]["content"]+"\n答："+r["messages"][1]["content"])
ds=Dataset.from_dict({"text":texts})
ds=ds.map(lambda ex: tok(ex["text"], truncation=True, max_length=64, padding=False), remove_columns=["text"])

m=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, trust_remote_code=True).to("cuda")
try: m.gradient_checkpointing_enable()
except: pass
m=prepare_model_for_kbit_training(m)
m=get_peft_model(m, LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"], bias="none", task_type="CAUSAL_LM"))
args=TrainingArguments(output_dir=OUT, per_device_train_batch_size=1, gradient_accumulation_steps=1, num_train_epochs=30, learning_rate=2e-4, logging_steps=9999, save_strategy="no", fp16=True, report_to=[])
Trainer(model=m, args=args, train_dataset=ds, data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
m.save_pretrained(OUT)

def ask(model, q):
    msgs=[{"role":"user","content":q+"\n只答答案。"}]
    try: p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except: p="问："+q+"\n答："
    ids=tok(p, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o=model.generate(**ids, max_new_tokens=40, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

ok=0
for q,a in facts:
    got=ask(m, q)
    hit = a in got or any(k in got for k in a.split("和"))
    if hit: ok+=1
    print("  "+q[:24]+" → 答「"+got[:24]+"」" +(" 对" if hit else " 错"))
print("")
print("6 道真实新知识：训练后答对 %d/6" % ok)
