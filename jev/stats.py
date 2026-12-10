"""stats.py —— 准确率区间与配对检验。816 条的 95% CI 约 ±3.4pp，所有对比都要带区间。"""
from __future__ import annotations
from collections import defaultdict
import numpy as np


def acc_ci(ok, n_boot: int = 10000, seed: int = 0):
    """返回 (acc, lo, hi)，bootstrap 95% 区间。"""
    ok = np.asarray(ok, dtype=float)
    if ok.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, ok.size, size=(n_boot, ok.size))
    means = ok[idx].mean(axis=1)
    return float(ok.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_diff(ok_a, ok_b, n_boot: int = 10000, seed: int = 0):
    """配对差 acc_a - acc_b 的 bootstrap 区间 + 精确 McNemar p 值。返回 dict。"""
    a = np.asarray(ok_a, dtype=float); b = np.asarray(ok_b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("两组结果长度不同，必须是同一评测集同一顺序")
    d = a - b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    means = d[idx].mean(axis=1)
    n01 = int(((a == 0) & (b == 1)).sum())   # a 错 b 对
    n10 = int(((a == 1) & (b == 0)).sum())   # a 对 b 错
    from scipy.stats import binomtest
    p = 1.0 if n01 + n10 == 0 else float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return {"diff": float(d.mean()), "lo": float(np.percentile(means, 2.5)),
            "hi": float(np.percentile(means, 97.5)), "mcnemar_p": p, "a_only": n10, "b_only": n01}


def by_group(rows, key, ok_key: str = "ok"):
    """rows: 逐样本 dict 列表。key: 字段名或函数。返回 {组: (n, acc)}，按组名排序。"""
    g = defaultdict(list)
    for r in rows:
        g[key(r) if callable(key) else r[key]].append(bool(r[ok_key]))
    return {k: (len(v), float(np.mean(v))) for k, v in sorted(g.items(), key=lambda x: str(x[0]))}


def mean_std(values):
    v = np.asarray(values, dtype=float)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0
