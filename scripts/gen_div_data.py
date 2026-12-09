# -*- coding: utf-8 -*-
# gen_div_data.py —— 造「整除判断」训练数据（带过程，规则类技能）
import random, json
random.seed(21)

rows=[]
def qa(q, a):
    rows.append({"messages":[{"role":"user","content":q},{"role":"assistant","content":a}]})

# 被 3 整除：各位和能被3整除
def div3(n):
    return sum(int(c) for c in str(n)) % 3 == 0

# 造一批「判断能否被 N 整除」带过程
for _ in range(60):
    n=random.randint(100, 9999)
    can = div3(n)
    total = sum(int(c) for c in str(n))
    q=f"{n} 能不能被 3 整除？"
    a=f"把各位数字加起来：{' + '.join(str(n))} = {total}。{total} {'能被' if can else '不能被'} 3 整除，所以{n} {'能' if can else '不能'}被 3 整除。"
    qa(q, a)

# 被 2 整除：末位是偶数
for _ in range(40):
    n=random.randint(100, 9999)
    can = n % 2 == 0
    q=f"{n} 能被 2 整除吗？"
    a=f"看末位数字：{n} 的末位是 {n%10}，{'是偶数' if can else '是奇数'}，所以 {n} {'能' if can else '不能'}被 2 整除。"
    qa(q, a)

random.shuffle(rows)
held=rows[:20]
train=rows[20:]
with open("E:/鲸倩/train/data/div-train.jsonl","w",encoding="utf-8") as f:
    for r in train: f.write(json.dumps(r, ensure_ascii=False)+"\n")
with open("E:/鲸倩/train/data/div-heldout.jsonl","w",encoding="utf-8") as f:
    for r in held: f.write(json.dumps(r, ensure_ascii=False)+"\n")
print("整除数据：训练 %d，留出 %d" % (len(train), len(held)))
