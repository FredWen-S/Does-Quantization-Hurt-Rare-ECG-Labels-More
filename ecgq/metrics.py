import numpy as np
from sklearn.metrics import roc_auc_score


def per_label_auroc(y_true, y_score):
    """AUROC per column; NaN where a column has no positives or no negatives."""
    out = np.full(y_true.shape[1], np.nan)
    for j in range(y_true.shape[1]):
        t = y_true[:, j]
        if 0 < t.sum() < len(t):
            out[j] = roc_auc_score(t, y_score[:, j])
    return out


def macro_auroc(y_true, y_score):
    return float(np.nanmean(per_label_auroc(y_true, y_score)))
