"""Stage1 稠密蒸馏损失（对应设计文档 §2.1(b)）。

L1 = dice(F,g) + bce(F,g) + λd·distill(w, soft_oracle) + λp·peak(F, M) [+ λc·calib(可选)]
- soft_oracle: c_k = 1-|M_k-g|, y = softmax(c/ρ)   （用 GT 构造“该信哪个专家”的软标签）
- peak: ReLU(max_k M_k - F)  惩罚融合结果低于最强专家（直接对打定位塌陷）
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def stage1_loss(w, fused, M, g, rho=0.2, ld=0.5, lp=0.5, lc=0.0):
    eps = 1e-6
    f2 = fused.squeeze(1)
    dice = 1.0 - (2 * (f2 * g).sum() + eps) / (f2.sum() + g.sum() + eps)
    bce = F.binary_cross_entropy(f2.clamp(1e-4, 1 - 1e-4), g)

    # 软 oracle 分配场
    c = 1.0 - (M - g.unsqueeze(1)).abs()           # (B,K,H,W)
    y = torch.softmax(c / max(rho, 1e-3), dim=1)
    distill = -(y * torch.log(w + eps)).sum(dim=1).mean()

    # 保峰
    peak = F.relu(M.max(dim=1).values - f2).mean()

    total = dice + bce + ld * distill + lp * peak

    if lc > 0:
        # 可选的图像级校准：top-0.5% 均值 -> 图像标签
        B = g.shape[0]
        flat = f2.reshape(B, -1)
        k = max(1, int(flat.shape[1] * 0.005))
        topk = flat.topk(k, dim=1).values.mean(dim=1)
        y_img = (g.reshape(B, -1).sum(dim=1) > 0).float()
        calib = F.binary_cross_entropy(topk.clamp(1e-4, 1 - 1e-4), y_img)
        total = total + lc * calib

    return total
