"""Rare-label gap G and its paired bootstrap, as defined in the proposal.

Groups by number of training positives: low < 200, mid 200-999, high >= 1000.
A label is evaluable when it has at least 10 positives in the evaluation split.
Per-label drop: delta_j = AUROC_j(FP32) - AUROC_j(quantized)   (positive = quantization hurts).
G = mean delta over evaluable low labels - mean delta over high labels.
CI: percentile interval from B paired bootstrap resamples of evaluation records; both models are
scored on the same resample.
"""
import numpy as np
from scipy.stats import rankdata

from ecgq.metrics import per_label_auroc

LOW_MAX, HIGH_MIN, MIN_EVAL_POS = 200, 1000, 10


def groups(train_counts, eval_counts):
    """Index arrays for each group (evaluable labels only) plus bookkeeping."""
    train_counts, eval_counts = np.asarray(train_counts), np.asarray(eval_counts)
    ev = eval_counts >= MIN_EVAL_POS
    g = {
        "low": np.flatnonzero((train_counts < LOW_MAX) & ev),
        "mid": np.flatnonzero((train_counts >= LOW_MAX) & (train_counts < HIGH_MIN) & ev),
        "high": np.flatnonzero((train_counts >= HIGH_MIN) & ev),
    }
    info = {k: int(len(v)) for k, v in g.items()}
    info["low_total"] = int((train_counts < LOW_MAX).sum())
    return g, info


def _auroc_cols(y, s):
    """Tie-aware AUROC for every column of y (n, L) and s (n, L); NaN where undefined."""
    r = rankdata(s, axis=0)
    npos = y.sum(0)
    nneg = len(y) - npos
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((r * y).sum(0) - npos * (npos + 1) / 2) / (npos * nneg)


def gap_report(y, p_ref, p_q, g, n_boot=2000, seed=0):
    """Point estimates and 95% bootstrap CIs for group mean drops, G and the macro-AUROC drop."""
    a_ref, a_q = per_label_auroc(y, p_ref), per_label_auroc(y, p_q)
    d = a_ref - a_q
    point = {
        "macro_ref": float(np.nanmean(a_ref)), "macro_q": float(np.nanmean(a_q)),
        "macro_drop": float(np.nanmean(d)),
        **{f"drop_{k}": float(d[v].mean()) for k, v in g.items()},
    }
    point["G"] = point["drop_low"] - point["drop_high"]

    cols = np.concatenate([g["low"], g["mid"], g["high"]])
    nl, nm = len(g["low"]), len(g["mid"])
    rng = np.random.default_rng(seed)
    n = len(y)
    boot = {k: [] for k in ("drop_low", "drop_mid", "drop_high", "G", "macro_drop")}
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yb = y[i]
        db = _auroc_cols(yb[:, cols], p_ref[i][:, cols]) - _auroc_cols(yb[:, cols], p_q[i][:, cols])
        dl, dm, dh = np.nanmean(db[:nl]), np.nanmean(db[nl:nl + nm]), np.nanmean(db[nl + nm:])
        dall = _auroc_cols(yb, p_ref[i]) - _auroc_cols(yb, p_q[i])
        boot["drop_low"].append(dl)
        boot["drop_mid"].append(dm)
        boot["drop_high"].append(dh)
        boot["G"].append(dl - dh)
        boot["macro_drop"].append(np.nanmean(dall))
    ci = {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in boot.items()}
    return {"point": point, "ci95": ci, "per_label_drop": d.tolist(), "n_boot": n_boot}
