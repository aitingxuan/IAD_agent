"""跨域评测：source 训练后的"决策+渲染"在 **target 零样本** 上评测 + 闸门。

对照：单专家 / best_single / B2 / B2b / B3(上界) / 融合器(M1或M2) / 调制归零探针(SQ2)。
M2 会用 LLM 决策策略（action/regime/anchor）+ 连续调制，经 render_with_code 渲染。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import metrics as M
from .data_io import Sample, load_target
from .fusion_decoder import FusionUNet, compose, render_with_code
from .policy import DecisionPolicy

METRIC_KEYS = ["pixAUROC", "pixAP", "imgAUROC", "bestIoU", "bestF1"]


def make_inputs(samples: list[Sample], device, use_rgb: bool):
    Mnp = np.stack([s.maps_norm for s in samples], 0).astype(np.float32)
    gnp = np.stack([s.gt for s in samples], 0).astype(np.float32)
    Mhat = torch.from_numpy(Mnp).to(device)
    g = torch.from_numpy(gnp).to(device)
    x = Mhat
    if use_rgb:
        rgb = np.stack([
            s.rgb.astype(np.float32) / 255.0 if s.rgb is not None
            else np.zeros((*s.gt.shape, 3), np.float32) for s in samples
        ], 0).astype(np.float32)
        rgb_t = torch.from_numpy(rgb).permute(0, 3, 1, 2).to(device)
        x = torch.cat([Mhat, rgb_t], dim=1)
    return x, Mhat, g


def build_decoder(c: dict, device) -> FusionUNet:
    model = FusionUNet(in_ch=c["in_ch"], K=c["K"], base=c["base"],
                       d_mod=c["d_mod"], n_regions=c["n_regions"]).to(device)
    return model


@torch.no_grad()
def predict_maps(decoder, provider, samples: list[Sample], device, use_rgb: bool,
                 tau: float, policy=None, use_modulation: bool = True,
                 tau_peak: float = 0.3, tau_soft: float = 0.8,
                 anchor_strength: float = 0.5) -> dict[str, np.ndarray]:
    decoder.eval()
    provider.eval()
    out: dict[str, np.ndarray] = {}
    for i in range(0, len(samples), 8):
        bs = samples[i:i + 8]
        x, Mhat, _ = make_inputs(bs, device, use_rgb)
        if use_modulation:
            mod = provider.encode(bs, device, with_grad=False)
            if mod is not None and policy is not None:
                # LLM 决策：确定性 argmax（评测不采样），再按决策渲染
                a_logits, r_logits, k_logits = policy.heads(mod["h"])
                action = a_logits.argmax(-1)
                regime = r_logits.argmax(-1)
                anchor = k_logits.argmax(-1)
                anchor_prob = F.softmax(k_logits, dim=-1)
                mod = policy.mean_modulation(mod)
                logits = decoder(x, mod)
                fused = render_with_code(logits, Mhat, action, regime, anchor, anchor_prob,
                                         tau_peak=tau_peak, tau_soft=tau_soft,
                                         anchor_strength=anchor_strength)
            else:
                logits = decoder(x, mod)
                _, fused = compose(logits, Mhat, tau)
        else:
            logits = decoder(x, None)
            _, fused = compose(logits, Mhat, tau)
        fused = fused.squeeze(1).cpu().numpy()
        for j, s in enumerate(bs):
            out[s.stem] = fused[j]
    return out


def _metrics_from_maps(val: list[Sample], get_map):
    pix, ap, iou, f1, scores, labels = [], [], [], [], [], []
    for s in val:
        m = get_map(s)
        scores.append(M.topk_mean(m))
        labels.append(s.label)
        if s.label == 1 and s.gt.sum() > 0:
            pa = M.pixel_auroc(m, s.gt)
            if pa is not None:
                pix.append(pa)
            pp = M.pixel_ap(m, s.gt)
            if pp is not None:
                ap.append(pp)
            bi, bf = M.best_iou_f1(m, s.gt)
            iou.append(bi)
            f1.append(bf)
    return dict(
        pixAUROC=float(np.mean(pix)) if pix else float("nan"),
        pixAP=float(np.mean(ap)) if ap else float("nan"),
        imgAUROC=M.image_auroc(labels, scores),
        bestIoU=float(np.mean(iou)) if iou else float("nan"),
        bestF1=float(np.mean(f1)) if f1 else float("nan"),
    )


def eval_category(fused_maps, val: list[Sample], experts: list[str], grid: int, decoder_name: str):
    defect = [s for s in val if s.label == 1 and s.gt.sum() > 0]
    if not defect:
        return None
    maps_of = lambda s: [s.maps_norm[k] for k in range(len(experts))]

    rows = {}
    for k, e in enumerate(experts):
        rows[e] = _metrics_from_maps(val, lambda s, k=k: s.maps_norm[k])
    rows[decoder_name] = _metrics_from_maps(
        val, lambda s: fused_maps.get(s.stem, s.maps_norm[0]))

    per_img_best_iou = [max(M.best_iou_f1(s.maps_norm[k], s.gt)[0]
                            for k in range(len(experts))) for s in defect]
    rows["best_single"] = dict(
        pixAUROC=max(rows[e]["pixAUROC"] for e in experts),
        pixAP=max(rows[e]["pixAP"] for e in experts),
        imgAUROC=max(rows[e]["imgAUROC"] for e in experts),
        bestIoU=float(np.mean(per_img_best_iou)),
        bestF1=max(rows[e]["bestF1"] for e in experts),
    )
    rows["B2"] = _metrics_from_maps(
        val, lambda s: s.maps_norm[M.image_oracle_best(maps_of(s), s.gt)] if s.gt.sum() > 0 else s.maps_norm[0])
    rows["B2b"] = _metrics_from_maps(
        val, lambda s: M.region_oracle(maps_of(s), s.gt, grid))
    rows["B3"] = _metrics_from_maps(val, lambda s: M.pixel_oracle(maps_of(s), s.gt))
    return rows


def aggregate(results: dict[str, dict]) -> dict[str, dict]:
    if not results:
        return {}
    keys = list(next(iter(results.values())).keys())
    agg = {}
    for k in keys:
        agg[k] = {}
        for c in METRIC_KEYS:
            vals = [results[cat][k][c] for cat in results if k in results[cat]]
            agg[k][c] = float(np.nanmean(vals)) if vals else float("nan")
    return agg


def fmt_table(rows: dict[str, dict]) -> str:
    hdr = f"{'method':14s} " + " ".join(f"{c:>9s}" for c in METRIC_KEYS)
    out = [hdr, "-" * len(hdr)]
    for name, r in rows.items():
        cells = [f"{r.get(c, float('nan')):9.4f}" if r.get(c, float('nan')) == r.get(c, float('nan'))
                 else f"{'nan':>9s}" for c in METRIC_KEYS]
        out.append(f"{name:14s} " + " ".join(cells))
    return "\n".join(out)


def full_eval(decoder, provider, target_by_cat, experts, decoder_name, device,
              use_rgb, grid, tau, policy=None, use_modulation=True,
              tau_peak=0.3, tau_soft=0.8, anchor_strength=0.5):
    results = {}
    for cat, val in target_by_cat.items():
        preds = predict_maps(decoder, provider, val, device, use_rgb, tau,
                             policy=policy, use_modulation=use_modulation,
                             tau_peak=tau_peak, tau_soft=tau_soft,
                             anchor_strength=anchor_strength)
        rows = eval_category(preds, val, experts, grid, decoder_name)
        if rows is not None:
            results[cat] = rows
    return results, aggregate(results)


def run(cfg) -> None:
    from .modulation import make_eval_provider

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = cfg.get("eval.ckpt") or cfg.get("stage1.out")
    ckpt = torch.load(str(ckpt_path), map_location=device)
    c = ckpt["config"]
    mode = c.get("mode", "inloop")

    decoder = build_decoder(c, device)
    decoder.load_state_dict(ckpt["decoder"])
    decoder.eval()

    provider = make_eval_provider(cfg, device, attach_lora=(mode == "inloop"))
    provider.load_trainable_state(ckpt.get("trainable", {}))

    policy = None
    if ckpt.get("policy") is not None:
        K = int(c["K"]); d_mod = int(c["d_mod"])
        latent = int(c.get("latent_dim", cfg.get("stage2.latent_dim", 32)))
        policy = DecisionPolicy(d_mod, K, latent).to(device)
        policy.load_state_dict(ckpt["policy"])
        policy.eval()

    tag = "M2" if policy is not None else "M1"
    s2 = cfg.get("eval.stage2_weights")
    if s2 and Path(s2).exists():
        sc = torch.load(str(s2), map_location=device)
        if sc.get("trainable"):
            provider.load_trainable_state(sc["trainable"])   # 应用 Stage2 进一步训练的 LoRA
        K = int(sc.get("K", c["K"])); d_mod = int(sc.get("d_mod", c["d_mod"]))
        latent = int(sc.get("latent_dim", cfg.get("stage2.latent_dim", 32)))
        policy = DecisionPolicy(d_mod, K, latent).to(device)
        policy.load_state_dict(sc["policy"])
        policy.eval()
        tag = "M2"
        print(f"[eval] 应用 Stage2 决策策略+LoRA: {s2}")

    target_by_cat = load_target(cfg)
    experts = list(c["experts"])
    use_rgb = bool(c["use_rgb"])
    grid = int(cfg.get("eval.grid", 8))
    tau = float(cfg.get("stage1.infer_tau", 0.4))
    tau_peak = float(cfg.get("stage1.tau_peak", 0.3))
    tau_soft = float(cfg.get("stage1.tau_soft", 0.8))
    anchor_strength = float(cfg.get("stage1.anchor_strength", 0.5))
    decoder_name = f"{tag}_fused"

    results, agg = full_eval(decoder, provider, target_by_cat, experts, decoder_name,
                             device, use_rgb, grid, tau, policy, use_modulation=True,
                             tau_peak=tau_peak, tau_soft=tau_soft,
                             anchor_strength=anchor_strength)
    print(f"\n=== 跨域评测 {decoder_name}（target 零训练；调制=开）===")
    print(fmt_table(agg))

    zero_agg = None
    if mode != "identity":
        _, zero_agg = full_eval(decoder, provider, target_by_cat, experts, decoder_name,
                                device, use_rgb, grid, tau, policy, use_modulation=False,
                                tau_peak=tau_peak, tau_soft=tau_soft,
                                anchor_strength=anchor_strength)
        print(f"\n=== {decoder_name}（调制=关，SQ2 归零探针）===")
        print(fmt_table(zero_agg))

    bs = agg["best_single"]["bestIoU"]
    dec = agg[decoder_name]["bestIoU"]
    print("\n[闸门 / 跨域]")
    print(f"  best_single.bestIoU = {bs:.4f}")
    print(f"  {decoder_name}.bestIoU = {dec:.4f}  (Δ vs best_single={dec-bs:+.4f})")
    print(f"  B2b.bestIoU 区域上界 = {agg['B2b']['bestIoU']:.4f}  (Δ={agg['B2b']['bestIoU']-bs:+.4f})")
    print(f"  B3.bestIoU  像素上界 = {agg['B3']['bestIoU']:.4f}  (Δ={agg['B3']['bestIoU']-bs:+.4f})")
    if zero_agg is not None:
        z = zero_agg[decoder_name]["bestIoU"]
        print(f"  SQ2 调制开 vs 关: {dec:.4f} vs {z:.4f}  (Δ={dec-z:+.4f})  "
              f"{'VLM 有用' if dec > z + 1e-3 else 'VLM 无显著贡献(可被替代)'}")

    out = Path(cfg.get("eval.out", "eval_results.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"mode": mode, "decoder": decoder_name, "aggregate": agg, "per_category": results}
    if zero_agg is not None:
        payload["zero_probe_aggregate"] = zero_agg
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=float)
    print(f"\n[eval] 写入 {out}")
