import numpy as np

from jev import stats


def test_acc_ci_contains_mean_and_width():
    ok = np.array([1] * 500 + [0] * 316)
    a, lo, hi = stats.acc_ci(ok, n_boot=2000)
    assert lo < a < hi
    assert 0.03 < (hi - lo) / 2 < 0.04          # 816 条约 ±3.4pp


def test_paired_identical():
    ok = np.random.default_rng(0).integers(0, 2, 200)
    r = stats.paired_diff(ok, ok, n_boot=500)
    assert r["diff"] == 0 and r["mcnemar_p"] == 1.0 and r["a_only"] == r["b_only"] == 0


def test_mcnemar_counts():
    a = np.array([1] * 30 + [0] * 5 + [1] * 10 + [0] * 5)
    b = np.array([1] * 30 + [1] * 5 + [0] * 10 + [0] * 5)
    r = stats.paired_diff(a, b, n_boot=500)
    assert r["a_only"] == 10 and r["b_only"] == 5 and r["diff"] > 0


def test_by_group_and_mean_std():
    rows = [{"s": "x", "ok": 1}, {"s": "x", "ok": 0}, {"s": "y", "ok": 1}]
    assert stats.by_group(rows, "s") == {"x": (2, 0.5), "y": (1, 1.0)}
    m, sd = stats.mean_std([1, 2, 3])
    assert m == 2 and abs(sd - 1) < 1e-9
