"""Collect the numbers the report's figures and tables need into report/data.json.

Run from the repo root with the project venv (needs the runs/ directories):
    python -m report.make_data --data ../data/processed

Besides copying results already computed (three_seeds.json, phone and deploy summaries), it adds:
  - per-label training/test counts and groups (Fig. 1);
  - per-label AUROC drops averaged over seeds for W4A8 PTQ, standard and balanced QAT (Fig. 3);
  - a thresholded check: per label, the threshold maximising Youden's J on the model's own validation
    predictions, then test sensitivity and specificity; group means of the drop vs FP32, seed mean
    (the proposal promised a threshold-dependent metric alongside AUROC).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgq.analysis import _auroc_cols, groups
from ecgq.data import PTBXL

RUNS = [Path(f"runs/fp32_s{s}_cpu") for s in range(3)]
MODELS = {"fp32": ".", "w8a8": "ptq/w8a8", "w4a8": "ptq/w4a8", "w2a8": "ptq/w2a8",
          "std": "qat/std_w4a8", "bal": "qat/bal_w4a8"}


def youden_thresholds(y, p):
    th = np.empty(y.shape[1])
    for j in range(y.shape[1]):
        pos, s = y[:, j] == 1, p[:, j]
        if pos.sum() == 0 or (~pos).sum() == 0:
            th[j] = 0.5
            continue
        cand = np.unique(s)
        # sensitivity and specificity for "score >= t" at every candidate t, via sorting
        sp, sn = np.sort(s[pos]), np.sort(s[~pos])
        sens = 1 - np.searchsorted(sp, cand, side="left") / len(sp)
        spec = np.searchsorted(sn, cand, side="left") / len(sn)
        th[j] = cand[np.argmax(sens + spec - 1)]
    return th


def sens_spec(y, p, th):
    pred = p >= th
    pos = y == 1
    with np.errstate(invalid="ignore", divide="ignore"):
        sens = (pred & pos).sum(0) / pos.sum(0)
        spec = (~pred & ~pos).sum(0) / (~pos).sum(0)
    return sens, spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("report/data.json"))
    args = ap.parse_args()

    ds = PTBXL(args.data)
    yv, yt = ds.y[ds.idx["val"]], ds.y[ds.idx["test"]]
    st = pd.read_csv(args.data / "label_stats.csv")
    st = st[st.task == "all"].set_index("label").loc[ds.classes]
    g, ginfo = groups(st.train.to_numpy(), yt.sum(0))
    group = np.array(["low" if n < 200 else "mid" if n < 1000 else "high" for n in st.train])
    ev = np.zeros(len(ds.classes), bool)
    ev[np.concatenate(list(g.values()))] = True

    drops = {m: [] for m in ("w4a8", "std", "bal")}
    thr = {m: {k: [] for k in ("sens_low", "sens_mid", "sens_high", "spec_low", "spec_mid", "spec_high")}
           for m in MODELS}
    for r in RUNS:
        P = {m: (np.load(r / sub / "probs_val.npy"), np.load(r / sub / "probs_test.npy"))
             for m, sub in MODELS.items()}
        a_ref = _auroc_cols(yt, P["fp32"][1])
        for m in drops:
            drops[m].append(a_ref - _auroc_cols(yt, P[m][1]))
        for m, (pv, pt) in P.items():
            sens, spec = sens_spec(yt, pt, youden_thresholds(yv, pv))
            for k, idx in g.items():
                thr[m][f"sens_{k}"].append(float(np.nanmean(sens[idx])))
                thr[m][f"spec_{k}"].append(float(np.nanmean(spec[idx])))

    out = {
        "labels": ds.classes,
        "train_pos": st.train.astype(int).tolist(),
        "test_pos": yt.sum(0).astype(int).tolist(),
        "group": group.tolist(),
        "evaluable": ev.tolist(),
        "groups": ginfo,
        "test_pos_by_group": {k: int(yt[:, idx].sum()) for k, idx in g.items()},
        "n_records": {s: int(len(v)) for s, v in ds.idx.items()},
        "per_label_drop_seedmean": {m: np.mean(v, 0).tolist() for m, v in drops.items()},
        "threshold": {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in thr.items()},
        "threshold_per_seed": thr,
        "three_seeds": json.loads(Path("results/three_seeds.json").read_text()),
        "deploy_s0": json.loads((RUNS[0] / "deploy/summary.json").read_text()),
        "phone_s0": json.loads((RUNS[0] / "deploy/phone/summary.json").read_text()),
        "fp32": [json.loads((r / "metrics.json").read_text()) for r in RUNS],
    }
    for d in out["fp32"]:
        for k in [k for k in d if "per_label" in k]:
            d.pop(k)
    args.out.write_text(json.dumps(out, indent=1))
    t = out["threshold"]
    for m in MODELS:
        print(m, " ".join(f"{k} {t[m][k]:.4f}" for k in t[m]))


if __name__ == "__main__":
    main()
