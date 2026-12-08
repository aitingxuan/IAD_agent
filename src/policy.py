"""决策策略（SAF 的"LLM 是决策者"落地）。

把 VLM 的全局语义向量 h 变成两样东西：
  1) 离散调度决策：action(FUSE/ROUTE) × regime(peak/soft) × anchor(信哪个专家)；
  2) 连续调制：低维高斯 z → 对 VLM 的 (h,Z) 做扰动，驱动稠密渲染器。

两个训练阶段对同一个 DecisionPolicy：
  - Stage 1（SFT）：分类头用 oracle 目标做 CE；连续调制取 mean（确定性）交给渲染器渲染。
                   梯度经 h 回传到 VLM LoRA（inloop 模式）。
  - Stage 2（GRPO）：分类头采样 + 连续高斯采样，得到联合 logp；奖励由冻结渲染器给出。
                   正确的策略梯度：loss = -(logp · adv) + β·KL(π‖π_ref)。

注意：这里所有"决策"都由 h（VLM 隐态）产生，未接入 VLM 时（identity 模式）不构建本模块。
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .modulation import ModPolicy, gauss_logp

# 离散动作空间定义
N_ACTION = 2   # 0 = FUSE（稠密融合）, 1 = ROUTE（退回单专家）
N_REGIME = 2   # 0 = peak（小 τ，保峰最强）, 1 = soft（较大 τ）

ACTION_NAMES = ["FUSE", "ROUTE"]
REGIME_NAMES = ["peak", "soft"]


class DecisionPolicy(nn.Module):
    """VLM 隐态 → (离散决策, 连续调制)。"""

    def __init__(self, d_mod: int, K: int, latent_dim: int = 32):
        super().__init__()
        self.d_mod = int(d_mod)
        self.K = int(K)
        self.latent_dim = int(latent_dim)
        # 连续策略：复用 ModPolicy（mu/logstd + 固定随机基底 Wh/Wz + perturb）
        self.mod = ModPolicy(self.d_mod, self.latent_dim)
        # 离散策略头
        self.act = nn.Linear(self.d_mod, N_ACTION)
        self.reg = nn.Linear(self.d_mod, N_REGIME)
        self.anc = nn.Linear(self.d_mod, self.K)

    # ---------------- 基础工具 ----------------
    def heads(self, h: torch.Tensor):
        """h:(d,) 或 (B,d) -> act_logits/reg_logits/anc_logits（同 batch 维）。"""
        return self.act(h), self.reg(h), self.anc(h)

    def mean_modulation(self, mod: dict) -> dict:
        """SFT / 确定性推理：用连续策略的均值扰动 (h,Z)。"""
        return self.mod.apply_to_batch(mod)

    # ---------------- Stage 2: 采样 + 联合 logp ----------------
    def sample(self, h: torch.Tensor, Z: torch.Tensor, G: int,
               temperature: float = 1.0) -> dict:
        """对单样本采样 G 组 (action, regime, anchor, z)。

        h:(d,), Z:(M,d) -> 返回张量带 G 维；h2/Z2:(G,d)/(G,M,d)。
        """
        a_logits, r_logits, k_logits = self.heads(h)          # (A,),(R,),(K,)
        pa = F.softmax(a_logits / max(temperature, 1e-3), dim=-1)
        pr = F.softmax(r_logits / max(temperature, 1e-3), dim=-1)
        pk = F.softmax(k_logits / max(temperature, 1e-3), dim=-1)

        a = torch.multinomial(pa, G, replacement=True)        # (G,)
        r = torch.multinomial(pr, G, replacement=True)
        k = torch.multinomial(pk, G, replacement=True)
        logp_disc = (torch.log(pa[a] + 1e-8)
                     + torch.log(pr[r] + 1e-8)
                     + torch.log(pk[k] + 1e-8))               # (G,)

        mu, logstd = self.mod.forward(h.unsqueeze(0))         # (1,r),(1,r)
        mu, logstd = mu[0], logstd[0]
        std = logstd.exp()
        eps = torch.randn(G, self.latent_dim, device=h.device)
        z = mu.unsqueeze(0) + std.unsqueeze(0) * eps          # (G,r)
        logp_cont = gauss_logp(z, mu.unsqueeze(0), logstd.unsqueeze(0))  # (G,)

        h2, Z2 = self.mod.perturb(z, h, Z)                    # (G,d),(G,M,d)
        logp = logp_disc + logp_cont
        return {
            "action": a, "regime": r, "anchor": k,
            "h2": h2, "Z2": Z2, "z": z,
            "logp": logp, "logp_disc": logp_disc, "logp_cont": logp_cont,
            "mu": mu, "logstd": logstd,
        }

    # ---------------- Stage 2: 到参考策略的 KL ----------------
    def kl_to(self, ref: "DecisionPolicy", h: torch.Tensor) -> torch.Tensor:
        """KL(π_θ(·|h) ‖ π_ref(·|h))：离散三头 + 连续高斯，闭式求和。h:(B,d)。"""
        def cat_kl(p, q):
            lp = F.log_softmax(p, dim=-1)
            lq = F.log_softmax(q, dim=-1)
            return (lp.exp() * (lp - lq)).sum(-1).mean()

        a1, r1, k1 = self.heads(h)
        a2, r2, k2 = ref.heads(h)
        kl_disc = cat_kl(a1, a2) + cat_kl(r1, r2) + cat_kl(k1, k2)

        mu1, ls1 = self.mod.forward(h)
        mu2, ls2 = ref.mod.forward(h)
        s1, s2 = ls1.exp(), ls2.exp()
        kl_cont = (ls2 - ls1
                   + (s1 ** 2 + (mu1 - mu2) ** 2) / (2 * s2 ** 2)
                   - 0.5).sum(-1).mean()
        return kl_disc + kl_cont


def reference_copy(policy: DecisionPolicy) -> DecisionPolicy:
    """冻结的参考策略（Stage-1 SFT 快照），用于 KL 约束防漂移。"""
    ref = copy.deepcopy(policy)
    ref.eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    return ref
