# -*- coding: utf-8 -*-
# eval_div_ft.py —— 整除判断，基座 vs 训练后（大LoRA）
import json, re, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL="E:/models/Qwen2.5-3B-Instruct"
ADAPTER="E:/鲸倩/train/out/div-3b"

def ask(model, tok, q):
    msgs=[{"role":"user","content":q}]
    try:
        p=tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    except Exception:
        p="问："+q+"\n答："
    ids=tok(p, return_tensors="pt").to(model.device)
    with torch.no_grad():
        o=model.generate(**ids, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(o[0][ids.input_ids.shape[1]:], skip_special_tokens=True).strip()

def can_of(ans_text):
    # 期望：从「所以X能/不能被N整除」抠出 能/不能
    m=re.search(r'所以\s*\d+\s*(能|不能)被', ans_text)
    return m.group(1) if m else None

def main():
    held=[json.loads(l) for l in open("E:/鲸倩/train/data/div-heldout.jsonl",encoding="utf-8") if l.strip()]
    tok=AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    base=AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="auto", trust_remote_code=True)
    base.eval()
    ft=PeftModel.from_pretrained(base, ADAPTER)
    ft.eval()
    b=0; t=0; n=0
    for r in held:
        q=r["messages"][0]["content"]; ans=r["messages"][1]["content"]
        exp=can_of(ans)
        if exp is None: continue
        a1=ask(base, tok, q); a2=ask(ft, tok, q)
        # 精确判断能/不能（用「能」在答案最后，避免「不能」子串误判）
        def judge(a):
            if "不能" in a: return "不能"
            if "能" in a: return "能"
            return None
        g1=judge(a1); g2=judge(a2)
        ok1 = g1==exp; ok2 = g2==exp
        n+=1
        if ok1: b+=1
        if ok2: t+=1
    print("留出 %d 条：基座 %d%%，训练后 %d%%（%+d）" % (n, round(b/n*100), round(t/n*100), round((t-b)/n*100)))

if __name__ == "__main__":
    main()
