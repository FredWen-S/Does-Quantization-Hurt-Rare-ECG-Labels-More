"""Check the phone's outputs against the PC and summarise latency.

Correctness (proposal criterion): phone INT8 and PC INT8 (same ONNX Runtime version and graph) must give
the same set of labels with probability >= 0.5 on at least 99% of test records. Also reports the
largest logit difference and the phone's own test macro AUROC.

Usage: python -m deploy.check_phone --run runs/fp32_s0_cpu --data ../data/processed
Writes <run>/deploy/phone/summary.md and summary.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deploy.export_int8 import label_set_agreement, record_probs
from ecgq.data import PTBXL
from ecgq.metrics import per_label_auroc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    dep, ph = args.run / "deploy", args.run / "deploy" / "phone"
    ds = PTBXL(args.data)
    yte = ds.y[ds.idx["test"]]
    L = len(ds.classes)

    res, md = {}, [f"# Phone deployment check: {args.run.name}", "",
                   (ph / "device.txt").read_text().strip().replace("\n", "  \n"), "",
                   "## Phone vs PC (same ONNX Runtime graph), test fold", "",
                   "| model | records agreeing (label set, p >= 0.5) | max abs logit diff | phone macro AUROC | PC macro AUROC |",
                   "|---|---|---|---|---|"]
    for m in ("int8", "fp32"):
        phone = np.fromfile(ph / f"phone_{m}_logits.bin", dtype=np.float32).reshape(-1, L)
        pc = np.fromfile(dep / f"pc_{m}_logits.bin", dtype=np.float32).reshape(-1, L)
        assert phone.shape == pc.shape, (phone.shape, pc.shape)
        pp, pq = record_probs(phone), record_probs(pc)
        r = {"agreement": label_set_agreement(pp, pq),
             "max_abs_logit_diff": float(np.abs(phone - pc).max()),
             "phone_macro_auroc": float(np.nanmean(per_label_auroc(yte, pp))),
             "pc_macro_auroc": float(np.nanmean(per_label_auroc(yte, pq)))}
        r["passes_99pct"] = r["agreement"] >= 0.99
        res[m] = r
        md.append(f"| {m} | {r['agreement']:.2%} {'(pass)' if r['passes_99pct'] else '(FAIL)'} | "
                  f"{r['max_abs_logit_diff']:.2e} | {r['phone_macro_auroc']:.4f} | {r['pc_macro_auroc']:.4f} |")

    b = pd.read_csv(ph / "bench.csv")
    b["model"] = b.model.str.replace("model_", "").str.replace(".onnx", "")
    agg = b.groupby(["model", "threads", "spin"]).agg(
        runs=("mean_ms", "size"), median_ms=("median_ms", "mean"), p95_ms=("p95_ms", "mean"),
        worst_cv=("cv", "max"), peak_rss_MB=("peak_rss_MB", "max"),
        run_spread_pct=("median_ms", lambda s: 100 * (s.max() - s.min()) / s.mean())).reset_index()
    res["latency"] = agg.to_dict(orient="records")
    md += ["", "## Latency per 10 s record (7 windows, one batch)", "",
           "Median of each run averaged over the repeated runs; spread = max-min of run medians.", "",
           "| model | threads | spin | runs | median ms | p95 ms | worst CV | run spread | peak RSS MB |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in agg.itertuples():
        md.append(f"| {r.model} | {r.threads} | {r.spin} | {r.runs} | {r.median_ms:.1f} | {r.p95_ms:.1f} | "
                  f"{r.worst_cv:.1%} | {r.run_spread_pct:.1f}% | {r.peak_rss_MB:.0f} |")
    sp = agg.pivot_table(index=["threads", "spin"], columns="model", values="median_ms")
    if {"fp32", "int8"} <= set(sp.columns):
        md += ["", "INT8 speed-up over FP32 (median): " + ", ".join(
            f"{t} thr{' no-spin' if s == 0 else ''}: {v:.2f}x"
            for (t, s), v in (sp.fp32 / sp.int8).items())]
    (ph / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    (ph / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
