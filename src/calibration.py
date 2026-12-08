"""专家校准：把异构 IAD map 的原始量程转为可跨图/跨专家比较的相对证据图。

关键约束（见设计文档 §1.1）：
- 融合与图像级分数必须用“跨图可比”的归一化（类别级百分位）。
- 不能用逐图归一化（会把每张图 top 拉到≈1，图像级 AUROC 退化为 0.5）。
- 校准边界只在 train 估计，val/test 复用，避免泄漏。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np


def rank_calibrate(raw: np.ndarray) -> np.ndarray:
    """逐图秩归一化（单调、去量纲），仅作诊断备用。"""
    flat = raw.ravel()
    order = flat.argsort(kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, flat.size + 1)
    return (ranks.reshape(raw.shape) / flat.size).astype(np.float32)


@dataclass
class PerExpertBounds:
    """K 个专家各自的 (lo, hi) 百分位边界。"""
    lo: list[float] = field(default_factory=list)
    hi: list[float] = field(default_factory=list)

    def apply(self, maps: np.ndarray) -> np.ndarray:
        """maps: (K, H, W) -> 归一到 [0,1] 的 (K, H, W)。"""
        out = np.empty_like(maps, dtype=np.float32)
        for k in range(maps.shape[0]):
            lo, hi = self.lo[k], self.hi[k]
            span = max(hi - lo, 1e-6)
            out[k] = np.clip((maps[k] - lo) / span, 0.0, 1.0)
        return out

    def state(self) -> dict:
        return {"lo": list(self.lo), "hi": list(self.hi)}

    @classmethod
    def from_state(cls, d: dict) -> "PerExpertBounds":
        return cls(lo=list(d["lo"]), hi=list(d["hi"]))


def fit_bounds(map_stack_list: Sequence[np.ndarray], lo_p: float = 1.0, hi_p: float = 99.0) -> PerExpertBounds:
    """用一组样本估每专家的类别级百分位边界。

    map_stack_list: 每个元素是 (K, H, W) 原始（未校准）map。
    """
    if not map_stack_list:
        raise ValueError("empty map list for calibration")
    K = map_stack_list[0].shape[0]
    lo, hi = [], []
    for k in range(K):
        chunks = []
        for m in map_stack_list:
            arr = m[k].reshape(-1)
            step = max(1, arr.size // 3000)
            chunks.append(arr[::step])
        pix = np.concatenate(chunks)
        p_lo, p_hi = np.percentile(pix, [lo_p, hi_p])
        if p_hi <= p_lo:
            p_hi = p_lo + 1e-6
        lo.append(float(p_lo))
        hi.append(float(p_hi))
    return PerExpertBounds(lo=lo, hi=hi)
