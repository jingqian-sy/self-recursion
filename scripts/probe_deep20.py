# -*- coding: utf-8 -*-
# probe_deep20.py —— 造20步逆推题，测基座3B会不会
import torch, re
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL="E:/models/Qwen2.5-3B-Instruct"
tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
m.eval()

def forward(n, ops):
    for op in ops:
        a=op[0]; v=op[1]
        if a=='加': n+=v
        elif a=='减': n-=v
        elif a=='乘': n*=v
    return n

# 20步操作（加减乘交替，结果整数）
def gen(init):
    ops=[]
    v=init
    for i in range(20):
        if i%3==0: ops.append(('加', i+1)); v+=i+1
        elif i%3==1: ops.append(('乘', 2)); v*=2
        else: ops.append(('减', i+1)); v-=i+1
    desc="，".join(f"{a}{x}" for a,x in ops)
    return desc, v

qs=[]
for init in [3, 5, 7]:
    desc, result = gen(init)
    q=f"一个数，{desc}，结果等于 {result}，这个数是多少？只答数字。"
    qs.append((q, init))

def ask(q):
    msgs=[{"role":"user","content":q}]
    try:
        p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        p="问："+q+"\n答："
    ids=tok(p, return_tensors="pt").to(m.device)
    with torch.no_grad():
        o=m.generate(**ids, max_new_tokens=300, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

ok=0
for q,exp in qs:
    a=ask(q)
    nums=re.findall(r'-?\d+', a)
    got=int(nums[-1]) if nums else None
    hit = got==exp
    if hit: ok+=1
    print("20步逆推 → 答"+str(got)+" 期望"+str(exp)+(" 对" if hit else " 错"))
print("基座 20步逆推：%d/3" % ok)
