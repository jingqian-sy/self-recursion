# -*- coding: utf-8 -*-
# weight_memorize.py —— 随机密钥记牢测试：5条，充分训练，看能否100%
import json, random, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from peft import LoraConfig, get_peft_model, PeftModel, prepare_model_for_kbit_training
from datasets import Dataset

MODEL="E:/models/Qwen2.5-1.5B-Instruct"
OUT="E:/鲸倩/train/out/weight-memo-1.5b"
random.seed(7)

def rand_key():
    return ''.join(random.choices("ABCDEFGHJKLMNPQRSTUVWXYZ0123456789", k=8))
facts=[]
for i in range(5):
    facts.append(("编号 Z-"+str(i+1), rand_key()))

tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token

# 训练数据
train_rows=[{"messages":[{"role":"user","content":f"{nid} 对应的密钥是什么？"},{"role":"assistant","content":key}]} for nid,key in facts]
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
args=TrainingArguments(output_dir=OUT, per_device_train_batch_size=1, gradient_accumulation_steps=1, num_train_epochs=50, learning_rate=2e-4, logging_steps=9999, save_strategy="no", fp16=True, report_to=[])
Trainer(model=m, args=args, train_dataset=ds, data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()
m.save_pretrained(OUT)

# 测训练后
ok=0
for nid, key in facts:
    msgs=[{"role":"user","content":f"{nid} 对应的密钥是什么？"}]
    try: p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except: p="问："+msgs[0]["content"]+"\n答："
    ids=tok(p, return_tensors="pt").to(m.device)
    with torch.no_grad():
        o=m.generate(**ids, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
    a=tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
    hit = key in a
    if hit: ok+=1
    print("  %s → 答「%s」 期望%s %s" % (nid, a[:12], key, "对" if hit else "错"))
print("")
print("5 条随机密钥：训练后答对 %d/5" % ok)
