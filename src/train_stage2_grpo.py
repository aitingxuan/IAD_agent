"""Stage 2 = LoRA-GRPO：用不可微的下游指标 + 成本作奖励，精调 LLM 的"调度决策"。

与旧实现的关键区别（修正了会让 GRPO 失效的 bug）：
  - 旧代码 ratio=ones_like(logp) → surr=adv（常数），logp 从未进损失，真正有梯度的只剩 KL；
  - 本实现：loss = -E[min(ρ·A, clip(ρ)·A)] + β·KL(π‖π_ref)，其中 ρ = exp(logp - logp_old)，
    且 logp = 离散三头(动作/regime/anchor) + 连续高斯（z）的联合对数概率 —— logp 真正参与梯度。
  - 渲染器冻结；奖励来自冻结渲染器渲染的 pixelAP / bestIoU / bestF1（可叠加成本项）。
  - KL 约束到 Stage-1 SFT 的参考策略，防语义/决策漂移。

产物：stage2.pt（policy + 进一步训练的 LoRA + decoder）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics as M
from .data_io import load_source
from .evaluate import build_decoder, make_inputs
from .fusion_decoder import render_with_code
from .modulation import make_train_provider
from .policy import DecisionPolicy, reference_copy


@torch.no_grad()
def _render_reward(decoder, x, Mhat, gt, h2, Z2, action, regime, anchor, anchor_prob,
                   tau_peak, tau_soft, anchor_strength, weights):
    """G 组并行渲染 + 算奖励。h2:(G,d) Z2:(G,M,d)；action/regime/anchor:(G,)。"""
    G = h2.shape[0]
    gt_np = gt[0].cpu().numpy()
    rewards = []
    for g in range(G):
        logits = decoder(x, {"h": h2[g:g + 1], "Z": Z2[g:g + 1]})     # (1,K,H,W)
        fused = render_with_code(
            logits, Mhat,
            action[g:g + 1], regime[g:g + 1], anchor[g:g + 1], anchor_prob,
            tau_peak=tau_peak, tau_soft=tau_soft, anchor_strength=anchor_strength)
        f = fused[0, 0].cpu().numpy()
        ap = M.pixel_ap(f, gt_np)
        iou, f1 = M.best_iou_f1(f, gt_np)
        ap = 0.0 if ap is None else ap
        rewards.append(weights.get("pixel_ap", 1.0) * ap
                       + weights.get("best_iou", 1.0) * iou
                       + weights.get("best_f1", 0.5) * f1)
    return np.asarray(rewards, dtype=np.float32)


def run(cfg) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source_by_cat = load_source(cfg)
    defects = [s for cat in source_by_cat.values() for s in cat
               if s.label == 1 and s.gt is not None and float(s.gt.sum()) > 0]
    if not defects:
        raise SystemExit("source 域无缺陷样本，无法算 GRPO 奖励")

    ckpt_path = cfg.get("stage2.in_ckpt", cfg.get("stage1.out"))
    ckpt = torch.load(str(ckpt_path), map_location=device)
    c = ckpt["config"]
    if c.get("mode", "inloop") != "inloop":
        raise SystemExit("Stage2 需要 vlm.mode=inloop（LoRA 在环）")
    if ckpt.get("policy") is None:
        raise SystemExit("Stage2 需要 Stage1 产出的决策策略；请先用 inloop/cached 跑 stage1")

    decode = build_decoder(c, device)
    decode.load_state_dict(ckpt["decoder"])
    for p in decode.parameters():
        p.requires_grad_(False)
    decode.eval()

    use_rgb = bool(c["use_rgb"])
    K = int(c["K"])
    d_mod = int(c["d_mod"])
    latent_dim = int(c.get("latent_dim", cfg.get("stage2.latent_dim", 32)))

    provider = make_train_provider(cfg, device)              # InLoop, 训练模式
    provider.load_trainable_state(ckpt.get("trainable", {}))

    policy = DecisionPolicy(d_mod, K, latent_dim).to(device)
    policy.load_state_dict(ckpt["policy"])
    ref = reference_copy(policy)

    tau_peak = float(cfg.get("stage1.tau_peak", 0.3))
    tau_soft = float(cfg.get("stage1.tau_soft", 0.8))
    anchor_strength = float(cfg.get("stage1.anchor_strength", 0.5))

    G = int(cfg.get("stage2.group_size", 4))
    eps = float(cfg.get("stage2.clip_eps", 0.2))
    beta = float(cfg.get("stage2.kl_beta", 0.01))
    temperature = float(cfg.get("stage2.temperature", 1.0))
    epochs = int(cfg.get("stage2.epochs", 10))
    lr_lora = float(cfg.get("stage2.lr_lora", 5e-5))
    lr_head = float(cfg.get("stage2.lr_head", 1e-4))
    bs = int(cfg.get("stage2.batch_size", 4))
    weights = cfg.get("stage2.reward_weights", {})
    if not isinstance(weights, dict):
        weights = weights.as_dict()

    optim = torch.optim.AdamW([
        {"params": list(policy.parameters()), "lr": lr_head},
        {"params": provider.trainable_parameters(), "lr": lr_lora},
    ], lr=lr_head)
    all_params = list(policy.parameters()) + provider.trainable_parameters()
    print(f"[stage2-GRPO] defects={len(defects)} latent={latent_dim} G={G} d_mod={d_mod} "
          f"beta={beta}")

    for ep in range(epochs):
        np.random.shuffle(defects)
        provider.train(True)
        policy.train()
        optim.zero_grad()
        ep_loss, nb = 0.0, 0
        for i, s in enumerate(defects):
            mod = provider.encode([s], device, with_grad=True)   # 梯度经 h 回传到 LoRA
            h, Z = mod["h"][0], mod["Z"][0]

            res = policy.sample(h, Z, G, temperature=temperature)
            action, regime, anchor = res["action"], res["regime"], res["anchor"]
            logp = res["logp"]                                   # (G,) 真正进损失

            a_logits, r_logits, k_logits = policy.heads(h)
            anchor_prob = F.softmax(k_logits, dim=-1).view(1, K).detach()

            x, Mhat, g = make_inputs([s], device, use_rgb)
            rewards = _render_reward(decode, x, Mhat, g,
                                     res["h2"].detach(), res["Z2"].detach(),
                                     action, regime, anchor, anchor_prob,
                                     tau_peak, tau_soft, anchor_strength, weights)
            Rt = torch.from_numpy(rewards).to(device)
            adv = (Rt - Rt.mean()) / (Rt.std() + 1e-6)

            # ---- 正确的 GRPO/PPO 代理目标：logp 必须进损失 ----
            logp_old = logp.detach()
            rho = torch.exp(logp - logp_old)                     # =1 起步，梯度经 logp
            surr = torch.min(rho * adv, torch.clamp(rho, 1 - eps, 1 + eps) * adv)
            kl = policy.kl_to(ref, h.unsqueeze(0))               # 到 SFT 参考策略
            loss = -surr.mean() + beta * kl

            (loss / bs).backward()
            ep_loss += float(loss)
            nb += 1
            if (i + 1) % bs == 0:
                torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                optim.step()
                optim.zero_grad()
        if nb % bs != 0:
            torch.nn.utils.clip_grad_norm_(all_params, 1.0)
            optim.step()
            optim.zero_grad()
        print(f"  epoch {ep+1:2d}/{epochs} loss={ep_loss/max(1,nb):.4f}")

    out = cfg.get("stage2.out", "stage2.pt")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "policy": policy.state_dict(),
        "decoder": decode.state_dict(),
        "trainable": provider.trainable_state(),
        "d_mod": d_mod, "K": K, "latent_dim": latent_dim, "config": c,
    }, out)
    print(f"[stage2-GRPO] 保存 {out}")
    print("[stage2-GRPO] 评测：config.eval.stage2_weights 指向该文件后跑 `python -m src.cli eval`")
