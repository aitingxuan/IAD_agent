"""Stage 1 = LoRA-SFT（监督微调）：让 LLM 学会"调度决策 + 出语义调制"，渲染器学会"保峰融合"。

一次 SFT 同时训练三部分（都在 source 域，GT 只在训练用，绝不在 target 用）：
  - 渲染器 φ：稠密蒸馏 dice/bce + 保峰 peak（老师 = 软 oracle 融合场）；
  - LLM LoRA：梯度经 h → 调制/决策头回传（vlm.mode=inloop）；
  - 决策策略头：action/regime/anchor 用 GT oracle 目标做 CE。

vlm.mode:
  inloop   主方法：VLM 前向保留计算图，反传到 LoRA。
  cached   消融：冻结 (h,Z) 特征（决策头仍可训练）。
  identity 消融：纯 M1，无 VLM、无决策头（只训渲染器）。

训练完自动在 target 零样本评测（evaluate.run）。
"""
from __future__ import annotations

import random
from pathlib import Path

import torch
import torch.nn.functional as F

from . import metrics as M
from .data_io import load_source
from .evaluate import make_inputs
from .fusion_decoder import FusionUNet, compose
from .losses import stage1_loss
from .modulation import make_train_provider
from .policy import DecisionPolicy


def _tau_at(ep, epochs, start, end):
    return max(end, start + (end - start) * ep / max(1, epochs))


def _build_oracle_targets(samples, K):
    """为每个样本算 SFT 的决策监督目标（缺陷样本才有意义）。

    返回 {(cat,stem): (action, regime, anchor)}；非缺陷样本置 (-1,-1,-1) 被 mask。
    action=0(FUSE) regime=0(peak)；anchor = 对该样本 GT 最准的专家（pixel AP 最大）。
    """
    tgt = {}
    for s in samples:
        if s.label == 1 and s.gt is not None and float(s.gt.sum()) > 0:
            best_k, best = 0, -1.0
            for k in range(K):
                ap = M.pixel_ap(s.maps_norm[k], s.gt)
                sc = ap if ap is not None else 0.0
                if sc > best:
                    best, best_k = sc, k
            tgt[(s.cat, s.stem)] = (0, 0, best_k)
        else:
            tgt[(s.cat, s.stem)] = (-1, -1, -1)
    return tgt


def run(cfg) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    experts = list(cfg.dataset.experts)
    K = len(experts)
    use_rgb = bool(cfg.dataset.get("use_rgb", True))
    base = int(cfg.get("stage1.base_channels", 32))

    source_by_cat = load_source(cfg)
    train_samples = [s for cat in source_by_cat.values() for s in cat]
    if not train_samples:
        raise SystemExit("source 域无训练样本")

    provider = make_train_provider(cfg, device)
    mode = provider.mode
    d_mod = provider.out_dim
    n_regions = int(getattr(provider, "n_regions", cfg.get("vlm.n_region_queries", 64)))
    latent_dim = int(cfg.get("stage1.latent_dim", cfg.get("stage2.latent_dim", 32)))
    print(f"[stage1-SFT] mode={mode}  source样本={len(train_samples)}  d_mod={d_mod}  "
          f"trainable(VLM)={sum(p.numel() for p in provider.trainable_parameters())/1e6:.2f}M")

    in_ch = K + (3 if use_rgb else 0)
    decoder = FusionUNet(in_ch=in_ch, K=K, base=base, d_mod=d_mod, n_regions=n_regions).to(device)
    policy = None
    if mode != "identity" and d_mod > 0:
        policy = DecisionPolicy(d_mod, K, latent_dim).to(device)

    targets = _build_oracle_targets(train_samples, K)

    lr_dec = float(cfg.get("stage1.lr_decoder", 1e-3))
    lr_lora = float(cfg.get("stage1.lr_lora", 1e-4))
    lr_head = float(cfg.get("stage1.lr_head", 1e-4))
    groups = [{"params": list(decoder.parameters()), "lr": lr_dec}]
    tp = provider.trainable_parameters()
    if tp:
        groups.append({"params": tp, "lr": lr_lora})
    if policy is not None:
        groups.append({"params": list(policy.parameters()), "lr": lr_head})
    optim = torch.optim.AdamW(groups, lr=lr_dec)

    epochs = int(cfg.get("stage1.epochs", 30))
    bs = int(cfg.get("stage1.batch_size", 4))
    accum = int(cfg.get("stage1.grad_accum", 4))
    tau_s = float(cfg.get("stage1.tau_start", 1.0))
    tau_e = float(cfg.get("stage1.tau_end", 0.3))
    rho = float(cfg.get("stage1.rho", 0.2))
    ld = float(cfg.get("stage1.lambda_distill", 0.5))
    lp = float(cfg.get("stage1.lambda_peak", 0.5))
    l_act = float(cfg.get("stage1.lambda_action", 1.0))
    l_reg = float(cfg.get("stage1.lambda_regime", 0.5))
    l_anc = float(cfg.get("stage1.lambda_anchor", 1.0))

    all_params = [p for grp in groups for p in grp["params"]]

    for ep in range(epochs):
        random.shuffle(train_samples)
        tau = _tau_at(ep, epochs, tau_s, tau_e)
        decoder.train()
        if policy is not None:
            policy.train()
        provider.train(True)
        optim.zero_grad()
        run_loss, nb = 0.0, 0
        micro = 0
        for i in range(0, len(train_samples), bs):
            mb = train_samples[i:i + bs]
            mod = provider.encode(mb, device, with_grad=(mode == "inloop"))
            x, Mhat, g = make_inputs(mb, device, use_rgb)
            logits = decoder(x, mod)
            w, fused = compose(logits, Mhat, tau)
            loss = stage1_loss(w, fused, Mhat, g, rho=rho, ld=ld, lp=lp)

            # ---- 决策头 SFT（oracle 目标 CE；缺陷样本才有监督） ----
            if policy is not None and mod is not None:
                h = mod["h"]
                a_logits, r_logits, k_logits = policy.heads(h)
                idx, ta, tr, tk = [], [], [], []
                for j, s in enumerate(mb):
                    t = targets.get((s.cat, s.stem), (-1, -1, -1))
                    if t[2] >= 0:
                        idx.append(j); ta.append(t[0]); tr.append(t[1]); tk.append(t[2])
                if idx:
                    idx = torch.tensor(idx, device=device)
                    ta = torch.tensor(ta, device=device)
                    tr = torch.tensor(tr, device=device)
                    tk = torch.tensor(tk, device=device)
                    ce = (l_act * F.cross_entropy(a_logits[idx], ta, label_smoothing=0.1)
                          + l_reg * F.cross_entropy(r_logits[idx], tr)
                          + l_anc * F.cross_entropy(k_logits[idx], tk, label_smoothing=0.1))
                    loss = loss + ce

            (loss / accum).backward()
            run_loss += float(loss)
            nb += 1
            micro += 1
            if micro % accum == 0:
                torch.nn.utils.clip_grad_norm_(all_params, 5.0)
                optim.step()
                optim.zero_grad()
        if micro % accum != 0:
            torch.nn.utils.clip_grad_norm_(all_params, 5.0)
            optim.step()
            optim.zero_grad()
        if (ep + 1) % 2 == 0 or ep == 0:
            print(f"  epoch {ep+1:3d}/{epochs} loss={run_loss/max(1,nb):.4f} tau={tau:.2f}")

    out = cfg.get("stage1.out", "stage1.pt")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "decoder": decoder.state_dict(),
        "policy": policy.state_dict() if policy is not None else None,
        "trainable": provider.trainable_state(),
        "config": {"K": K, "in_ch": in_ch, "base": base, "d_mod": d_mod,
                   "n_regions": n_regions, "experts": experts, "use_rgb": use_rgb,
                   "mode": mode, "latent_dim": latent_dim},
    }, out)
    print(f"[stage1-SFT] 保存 {out}  (mode={mode}, policy={'on' if policy else 'off'})")

    from . import evaluate
    evaluate.run(cfg)
