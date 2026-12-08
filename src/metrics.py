"""评测指标：pixel AUROC / pixel AP / best IoU-F1 / image AUROC + 三档 oracle。

设计文档里的三档上界：
    B2  整图 oracle：每张图作弊选整体最像 GT 的专家
    B2b 区域 oracle：每 GxG 网格块作弊选最优专家
    B3  逐像素 oracle：每个像素作弊选 1-|M_k-g| 最大的专家（像素级天花板）

注意：B2b/B3 都吃 GT，只用于评估“专家池互补空间”，不是可部署方法。
"""
from __future__ import annotations

import numpy as np

try:
    from sklearn.metrics import roc_auc_score, average_precision_score
    _HAS_SK = True
except Exception:
    _HAS_SK = False


def pixel_auroc(scores: np.ndarray, gt: np.ndarray) -> float | None:
    s = np.asarray(scores).ravel().astype(np.float64)
    y = np.asarray(gt).ravel().astype(np.int64)
    if y.min() == y.max():
        return None
    if _HAS_SK:
        return float(roc_auc_score(y, s))
    n1 = int((y == 1).sum())
    n0 = int((y == 0).sum())
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s), dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def pixel_ap(scores: np.ndarray, gt: np.ndarray) -> float | None:
    """像素级 Average Precision（PR 曲线下面积）。"""
    s = np.asarray(scores).ravel().astype(np.float64)
    y = np.asarray(gt).ravel().astype(np.int64)
    if y.min() == y.max():
        return None
    if _HAS_SK:
        return float(average_precision_score(y, s))
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    P = max(int((y == 1).sum()), 1)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / P
    # 11-point 插值近似
    ap = 0.0
    for r in np.linspace(0, 1, 11):
        mask = recall >= r
        ap += (precision[mask].max() if mask.any() else 0.0) / 11.0
    return float(ap)


def image_auroc(labels: list[int], scores: list[float]) -> float:
    y = np.asarray(labels)
    if not (0 < int(y.sum()) < len(y)):
        return float("nan")
    v = pixel_auroc(np.asarray(scores, dtype=np.float64), y.astype(np.float64))
    return float(v) if v is not None else float("nan")


def topk_mean(m: np.ndarray, frac: float = 0.005) -> float:
    flat = np.sort(np.asarray(m).reshape(-1))
    k = max(1, int(round(flat.size * frac)))
    return float(flat[-k:].mean())


def best_iou_f1(m: np.ndarray, gt: np.ndarray, nth: int = 40) -> tuple[float, float]:
    """最佳阈值下的 IoU / F1（searchsorted，快，全分辨率）。"""
    m = np.asarray(m, dtype=np.float64).reshape(-1)
    g = np.asarray(gt).reshape(-1).astype(bool)
    P = int(g.sum())
    Nn = g.size - P
    if P == 0:
        return 0.0, 0.0
    if Nn == 0:
        return 1.0, 1.0
    pos = np.sort(m[g])
    neg = np.sort(m[~g])
    lo, hi = float(m.min()), float(m.max())
    if hi <= lo:
        return 0.0, 0.0
    ths = np.linspace(lo, hi, nth + 2)[1:-1]
    bi = bf = 0.0
    for t in ths:
        TP = P - int(np.searchsorted(pos, t, side="left"))
        FP = Nn - int(np.searchsorted(neg, t, side="left"))
        FN = P - TP
        den = TP + FP + FN
        if den > 0:
            iou = TP / den
            if iou > bi:
                bi = iou
        d2 = 2 * TP + FP + FN
        if d2 > 0:
            f1 = 2 * TP / d2
            if f1 > bf:
                bf = f1
    return bi, bf


def region_oracle(maps: list[np.ndarray], gt: np.ndarray, G: int) -> np.ndarray:
    """B2b：每个 GxG 块选最能解释 GT 的专家。maps: list of (H,W)，已校准。"""
    H, W = gt.shape
    fused = np.zeros((H, W), dtype=np.float32)
    ys = np.linspace(0, H, G + 1).astype(int)
    xs = np.linspace(0, W, G + 1).astype(int)
    for i in range(G):
        for j in range(G):
            y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
            if y1 <= y0 or x1 <= x0:
                continue
            sg = gt[y0:y1, x0:x1]
            gp, n = int(sg.sum()), sg.size
            best_k, best_s = 0, -1e9
            for k, m in enumerate(maps):
                sub = m[y0:y1, x0:x1]
                if 0 < gp < n:
                    sc = pixel_auroc(sub, sg)
                    sc = 0.5 if sc is None else sc
                elif gp == 0:
                    sc = 1.0 - float(sub.mean())
                else:
                    sc = float(sub.mean())
                if sc > best_s:
                    best_s, best_k = sc, k
            fused[y0:y1, x0:x1] = maps[best_k][y0:y1, x0:x1]
    return fused


def pixel_oracle(maps: list[np.ndarray], gt: np.ndarray) -> np.ndarray:
    """B3：逐像素选 1-|M_k-g| 最大的专家。maps: list of (H,W)。"""
    stack = np.stack(maps, axis=0)                 # (K,H,W)
    c = 1.0 - np.abs(stack - gt[None])             # (K,H,W) oracle 正确性
    idx = c.argmax(axis=0)                          # (H,W)
    fused = np.take_along_axis(stack, idx[None], axis=0)[0]
    return fused.astype(np.float32)


def image_oracle_best(maps: list[np.ndarray], gt: np.ndarray) -> int:
    """B2：整图选 best_iou 最大的专家，返回索引。"""
    best_k, best = 0, -1.0
    for k, m in enumerate(maps):
        iou, _ = best_iou_f1(m, gt)
        if iou > best:
            best, best_k = iou, k
    return best_k
