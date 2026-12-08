"""融合解码器（渲染器）：小 U-Net + VLM 语义调制 (FiLM/cross-attn) + 保峰复合。

- 输入：K 张校准后的专家图 (+ 可选 RGB 上下文)。
- 输出：K 个逐像素权重 logits -> softmax(logits/τ) = w(x)。
- 复合：F(x) = Σ_k w_k(x)·M̃_k(x)（保峰，不平均）。
- 调制：modulation={"h": (B,d), "Z": (B,M,d)}；为 None 时退化为恒等调制（= M1）。
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class _ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        g = min(8, c_out)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1), nn.GroupNorm(g, c_out), nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1), nn.GroupNorm(g, c_out), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class FiLM(nn.Module):
    """用 (h, Z) 对特征图做空间可变调制：feat * γ + β。

    区域查询 Z 通过 cross-attention 生成逐位置上下文；h 生成全局 γ/β 偏置。
    """

    def __init__(self, c: int, d_mod: int, hidden: int = 64):
        super().__init__()
        self.z_proj = nn.Linear(d_mod, c)
        self.q = nn.Conv2d(c, c, 1)
        self.h_gb = nn.Linear(d_mod, 2 * c)
        self.out = nn.Sequential(
            nn.Conv2d(2 * c, hidden, 1), nn.ReLU(inplace=True), nn.Conv2d(hidden, 2 * c, 1)
        )
        self.scale = 1.0 / math.sqrt(max(1, c))

    def forward(self, feat, h, Z):
        B, C, H, W = feat.shape
        zc = self.z_proj(Z)                       # (B,M,C)
        q = self.q(feat).flatten(2)               # (B,C,HW)
        attn = torch.einsum("bch,bmc->bhm", q, zc) * self.scale  # (B,HW,M)
        attn = attn.softmax(dim=-1)
        ctx = torch.einsum("bhm,bmc->bch", attn, zc).reshape(B, C, H, W)
        hg = self.h_gb(h).reshape(B, 2 * C, 1, 1)  # (B,2C,1,1)
        gb = self.out(torch.cat([feat, ctx], dim=1))  # (B,2C,H,W)
        gamma, beta = gb.chunk(2, dim=1)
        gamma = 1.0 + torch.tanh(gamma) + 0.1 * hg[:, :C]
        beta = beta + 0.1 * hg[:, C:]
        return feat * gamma + beta


class FusionUNet(nn.Module):
    def __init__(self, in_ch: int, K: int, base: int = 32,
                 d_mod: int = 256, n_regions: int = 64):
        super().__init__()
        self.K = K
        self.e1 = _ConvBlock(in_ch, base)
        self.e2 = _ConvBlock(base, base * 2)
        self.e3 = _ConvBlock(base * 2, base * 4)
        self.pool = nn.MaxPool2d(2)
        self.u2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.d2 = _ConvBlock(base * 4, base * 2)
        self.u1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.d1 = _ConvBlock(base * 2, base)
        self.head = nn.Conv2d(base, K, 1)

        # 三尺度 FiLM 调制（d_mod 为 VLM 调制维度）
        self.film1 = FiLM(base, d_mod)
        self.film2 = FiLM(base * 2, d_mod)
        self.film3 = FiLM(base * 4, d_mod)

    def forward(self, x, modulation=None):
        h = Z = None
        if modulation is not None:
            h = modulation["h"]
            Z = modulation["Z"]
        x1 = self.e1(x)
        x2 = self.e2(self.pool(x1))
        x3 = self.e3(self.pool(x2))
        if h is not None:
            x1 = self.film1(x1, h, Z)
            x2 = self.film2(x2, h, Z)
            x3 = self.film3(x3, h, Z)
        y2 = self.d2(torch.cat([self.u2(x3), x2], 1))
        y1 = self.d1(torch.cat([self.u1(y2), x1], 1))
        return self.head(y1)   # (B,K,H,W) logits


def compose(logits: torch.Tensor, M: torch.Tensor, tau: float):
    """logits:(B,K,H,W), M:(B,K,H,W) -> w:(B,K,H,W), fused:(B,1,H,W)。"""
    w = torch.softmax(logits / max(tau, 1e-3), dim=1)
    fused = (w * M).sum(dim=1, keepdim=True)
    return w, fused


def render_with_code(logits: torch.Tensor, M: torch.Tensor,
                     action: torch.Tensor, regime: torch.Tensor, anchor: torch.Tensor,
                     anchor_prob: torch.Tensor | None,
                     tau_peak: float = 0.3, tau_soft: float = 0.8,
                     anchor_strength: float = 0.5):
    """按 LLM 的调度决策渲染稠密图（SAF 的"决策→渲染"落地）。

    logits:(B,K,H,W) M 的逐像素权重 logits（由渲染器在调制下产生）
    M:(B,K,H,W) 校准后的专家图
    action:(B,) long，0=FUSE 1=ROUTE；regime:(B,) long 0=peak 1=soft；anchor:(B,) long
    anchor_prob:(B,K) 或 None —— anchor 头的软概率，当 FUSE 时作为偏置先验
    返回 fused:(B,1,H,W)。
    """
    B, K, H, W = M.shape
    outs = []
    for b in range(B):
        a = int(action[b].item())
        if a == 1:                                  # ROUTE：退回单专家（保峰，最稳）
            outs.append(M[b, int(anchor[b].item())])
        else:                                        # FUSE：加权，anchor 先验 + regime 温度
            tau = tau_peak if int(regime[b].item()) == 0 else tau_soft
            lg = logits[b] / max(tau, 1e-3)
            if anchor_prob is not None:
                prior = torch.log(anchor_prob[b].clamp_min(1e-6)).view(K, 1, 1)
                lg = lg + anchor_strength * prior
            w = torch.softmax(lg, dim=0)
            outs.append((w * M[b]).sum(dim=0))
    return torch.stack(outs, dim=0).unsqueeze(1)     # (B,1,H,W)
