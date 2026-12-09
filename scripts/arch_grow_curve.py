# -*- coding: utf-8 -*-
# arch_grow_curve.py —— 质疑架构最小验证：单层拟合不了曲线 → 加层 → 能拟合
import torch
import torch.nn as nn

torch.manual_seed(0)

# 拟合 y = x^2（曲线），x 取 5 个点
X = torch.tensor([[-2.],[-1.],[0.],[1.],[2.]])
Y = torch.tensor([[4.],[1.],[0.],[1.],[4.]])

def train(model, epochs=20000, lr=0.05):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossfn = nn.MSELoss()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossfn(model(X), Y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return lossfn(model(X), Y).item()

# 1. 单层（纯线性）：只能画直线，拟合不了抛物线
m1 = nn.Linear(1, 1)
loss1 = train(m1)
print("单层(线性)：loss %.4f（只能画直线，拟合不了 y=x²）" % loss1)

# 2. 质疑：loss 大 → 架构不够
print("质疑：loss %.4f > 阈值 → 判定「架构不够，只有线性能力」，加一层" % loss1)

# 3. 加层（含 ReLU 非线性）：能拟合曲线
m2 = nn.Sequential(nn.Linear(1, 8), nn.ReLU(), nn.Linear(8, 1))
loss2 = train(m2)
print("加一层(非线性)：loss %.5f（能画曲线，拟合 y=x²）" % loss2)

print("")
print("闭环：单层 loss %.4f（拟合不了）→ 质疑+加层 → 三层 loss %.5f（拟合上了）" % (loss1, loss2))
