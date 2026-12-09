# -*- coding: utf-8 -*-
# probe_deep15.py —— 测基座3B 会不会 15步逆推
import torch, re
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL="E:/models/Qwen2.5-3B-Instruct"
tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
m.eval()

def f(n, steps=15):
    v=n
    for i in range(steps):
        if i%3==0: v+=i+1
        elif i%3==1: v*=2
        else: v-=i+1
    return v

qs=[]
for init in [3,5,7,9]:
    result=f(init)
    ops=[]
    v=init
    for i in range(15):
        if i%3==0: ops.append(f"加{i+1}"); v+=i+1
        elif i%3==1: ops.append("乘2"); v*=2
        else: ops.append(f"减{i+1}"); v-=i+1
    q="一个数，"+"，".join(ops)+f"，结果等于 {result}，这个数是多少？只答数字。"
    qs.append((q, init))

def ask(q):
    msgs=[{"role":"user","content":q}]
    try: p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except: p="问："+q+"\n答："
    ids=tok(p, return_tensors="pt").to(m.device)
    with torch.no_grad():
        o=m.generate(**ids, max_new_tokens=200, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

ok=0
for q,exp in qs:
    a=ask(q)
    nums=re.findall(r'-?\d+', a)
    got=int(nums[-1]) if nums else None
    hit=got==exp
    if hit: ok+=1
    print("15步逆推 → 答"+str(got)+" 期望"+str(exp)+(" 对" if hit else " 错"))
print("基座 15步逆推：%d/4" % ok)
