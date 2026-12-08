"""数据读取（跨域版）：source 训练域 / target 评测域，绝不交叉。

目录约定（与历史 dump 一致）：
    <dumps>/<cat>/index.json          # {stem: {"tag":"good"/"defect","gt":path,"path":rgb}}
    <dumps>/<cat>/<expert>.npz        # 键=stem，值=float32 HxW 原始 map
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .calibration import PerExpertBounds, fit_bounds


@dataclass
class Sample:
    cat: str
    stem: str
    tag: str
    label: int
    maps: np.ndarray
    gt: np.ndarray
    rgb: np.ndarray | None = None
    maps_norm: np.ndarray | None = None


def list_categories(dumps_dir: Path) -> list[str]:
    dumps_dir = Path(dumps_dir)
    cats = []
    for d in sorted(dumps_dir.iterdir()):
        if d.is_dir() and (d / "index.json").exists():
            cats.append(d.name)
    return cats


def load_category(dumps_dir: Path, cat: str, experts: list[str],
                  size: int, use_rgb: bool) -> list[Sample] | None:
    dumps_dir = Path(dumps_dir)
    idx_path = dumps_dir / cat / "index.json"
    if not idx_path.exists():
        return None
    with open(idx_path, encoding="utf-8") as fh:
        index = json.load(fh)
    handles = {}
    for e in experts:
        p = dumps_dir / cat / f"{e}.npz"
        if not p.exists():
            return None
        handles[e] = np.load(p)
    stems = [s for s in index if all(s in handles[e].files for e in experts)]
    if not stems:
        return None

    samples: list[Sample] = []
    for s in stems:
        info = index[s]
        tag = info.get("tag", "good")
        label = 0 if tag == "good" else 1
        gt = np.zeros((size, size), dtype=np.float32)
        if label == 1 and info.get("gt") and os.path.exists(info["gt"]):
            g = cv2.imread(info["gt"], cv2.IMREAD_GRAYSCALE)
            if g is not None:
                g = cv2.resize(g, (size, size), interpolation=cv2.INTER_NEAREST)
                gt = (g > 127).astype(np.float32)
        maps = np.stack([
            cv2.resize(np.asarray(handles[e][s], np.float32), (size, size),
                       interpolation=cv2.INTER_LINEAR) for e in experts
        ], axis=0)
        rgb = None
        if use_rgb and info.get("path") and os.path.exists(info["path"]):
            im = cv2.imread(info["path"], cv2.IMREAD_COLOR)
            if im is not None:
                im = cv2.resize(im, (size, size))
                rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        samples.append(Sample(cat, s, tag, label, maps, gt, rgb))
    return samples


def resolve_target_categories(cfg, all_cats: list[str]) -> list[str]:
    src = set(cfg.get("dataset.source_categories") or [])
    tc = cfg.get("dataset.target_categories", "all")
    if tc == "all":
        return [c for c in all_cats if c not in src]
    return list(tc)


def load_domain(dumps_dir: Path, cats: list[str], experts: list[str],
                size: int, use_rgb: bool) -> dict[str, list[Sample]]:
    out: dict[str, list[Sample]] = {}
    for cat in cats:
        samples = load_category(dumps_dir, cat, experts, size, use_rgb)
        if samples is None:
            print(f"[skip] {cat}: 缺 dumps（index.json 或 <expert>.npz）")
            continue
        out[cat] = samples
    return out


def calibrate_domain(by_cat: dict[str, list[Sample]]) -> dict[str, PerExpertBounds]:
    """每类用其自身像素的 1–99 百分位校准（无标签，可跨域用）。"""
    bounds_by_cat: dict[str, PerExpertBounds] = {}
    for cat, samples in by_cat.items():
        if not samples:
            continue
        bounds = fit_bounds([s.maps for s in samples])
        bounds_by_cat[cat] = bounds
        for s in samples:
            s.maps_norm = bounds.apply(s.maps)
    return bounds_by_cat


def load_source(cfg):
    dumps_dir = cfg.path_of("paths.dumps_dir")
    experts = list(cfg.dataset.experts)
    size = int(cfg.dataset.size)
    use_rgb = bool(cfg.dataset.get("use_rgb", True))
    src = list(cfg.get("dataset.source_categories") or [])
    by_cat = load_domain(dumps_dir, src, experts, size, use_rgb)
    if not by_cat:
        raise SystemExit("source 域无可用样本（检查 source_categories / dumps）")
    calibrate_domain(by_cat)
    return by_cat


def load_target(cfg):
    dumps_dir = cfg.path_of("paths.dumps_dir")
    all_cats = list_categories(dumps_dir)
    tgt = resolve_target_categories(cfg, all_cats)
    experts = list(cfg.dataset.experts)
    size = int(cfg.dataset.size)
    use_rgb = bool(cfg.dataset.get("use_rgb", True))
    by_cat = load_domain(dumps_dir, tgt, experts, size, use_rgb)
    if not by_cat:
        raise SystemExit("target 域无可用样本（检查 target_categories / dumps）")
    calibrate_domain(by_cat)   # 仅自身像素百分位，无标签
    return by_cat
