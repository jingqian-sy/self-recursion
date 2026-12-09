# -*- coding: utf-8 -*-
# retest_count3.py —— 复测 3B（本地）+ 30B（ollama），20道新题
import random, re, json, urllib.request, torch, gc
from transformers import AutoTokenizer, AutoModelForCausalLM

random.seed(7)
chars = "我你他山水天云花鸟风雪月日星"
words = ["书","笔","苹果","猫","狗","房子","山","水","花","云","我","他","你","天","星","月","风","雪"]

def gen_questions(n=20):
    qs = []
    for _ in range(n):
        c = random.choice(chars)
        cnt = random.randint(2, 8)
        other = [w for w in words if w != c]
        parts = []
        for i in range(cnt):
            parts.append(c)
            if i < cnt - 1:
                parts.append(random.choice(other))
        sentence = "".join(parts)
        q = f"「{sentence}」里有几个「{c}」？只答数字。"
        qs.append((q, cnt))
    return qs

def ask_ollama(model_name, q):
    body=json.dumps({"model":model_name,"messages":[{"role":"user","content":q}],"stream":False})
    req=urllib.request.Request("http://127.0.0.1:11434/api/chat", data=body.encode(), headers={"Content-Type":"application/json"})
    try:
        r=urllib.request.urlopen(req, timeout=180)
        return json.loads(r.read())["message"]["content"]
    except Exception:
        return ""

qs = gen_questions(20)

# 3B 本地 fp16
tok=AutoTokenizer.from_pretrained("E:/models/Qwen2.5-3B-Instruct", trust_remote_code=True)
if tok.pad_token is None: tok.pad_token=tok.eos_token
m=AutoModelForCausalLM.from_pretrained("E:/models/Qwen2.5-3B-Instruct", torch_dtype=torch.float16, device_map="auto", trust_remote_code=True).eval()
ok=0
for q,exp in qs:
    msgs=[{"role":"user","content":q}]
    try: p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except: p="问："+q+"\n答："
    ids=tok(p, return_tensors="pt").to(m.device)
    with torch.no_grad():
        o=m.generate(**ids, max_new_tokens=20, do_sample=False, pad_token_id=tok.eos_token_id)
    a=tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()
    nums=re.findall(r'-?\d+', a)
    got=int(nums[-1]) if nums else None
    if got==exp: ok+=1
print(f"3B 精确计数：{ok}/20", flush=True)
del m; torch.cuda.empty_cache(); gc.collect()

# 30B ollama
ok=0
for q,exp in qs:
    a=ask_ollama("qwen3:30b-a3b", q)
    nums=re.findall(r'-?\d+', a)
    got=int(nums[-1]) if nums else None
    if got==exp: ok+=1
print(f"30B 精确计数：{ok}/20", flush=True)
