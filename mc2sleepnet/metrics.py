import numpy as np


def confusion(y, p, k=5):
    return np.bincount(np.asarray(y) * k + np.asarray(p), minlength=k * k).reshape(k, k)


def scores(c):
    c = c.astype(float)
    n, d = c.sum(), np.diag(c)
    f1 = 2 * d / np.maximum(c.sum(0) + c.sum(1), 1)
    pe = (c.sum(0) * c.sum(1)).sum() / n ** 2
    acc = d.sum() / n
    return {"acc": float(acc), "mf1": float(f1.mean()), "kappa": float((acc - pe) / (1 - pe)) if pe < 1 else float("nan"), "f1": f1.tolist(), "n": int(n)}


def by_night(cs):
    """Mean and SD over nights. The macro-F1 of a night is taken over the stages its scorer used."""
    rows = []
    for c in cs:
        s, there = scores(c), c.sum(1) > 0
        rows.append([s["acc"], np.mean(np.array(s["f1"])[there]), s["kappa"]])
    m, sd = np.nanmean(rows, 0), np.nanstd(rows, 0)
    return {k: [float(a), float(b)] for k, a, b in zip(("acc", "mf1", "kappa"), m, sd)}
