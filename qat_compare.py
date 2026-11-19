"""Paired comparison of standard vs class-balanced QAT for one FP32 run (test fold).

Both QAT models are scored against the same FP32 reference on the same bootstrap resamples, so the
interval on G_std - G_bal is paired. Positive G_std - G_bal = class balancing shrank the rare-label gap.
A zero-straddling interval is a valid (null) result.

Usage: python qat_compare.py --run runs/fp32_s0_cpu --data ../data/processed
Writes <run>/qat/compare_w4a8.json and .md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgq.analysis import groups, paired_gap_difference
from ecgq.data import PTBXL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--tag", default="w4a8")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    ds = PTBXL(args.data)
    yte = ds.y[ds.idx["test"]]
    stats = pd.read_csv(args.data / "label_stats.csv")
    stats = stats[stats.task == "all"].set_index("label").loc[ds.classes]
    g, ginfo = groups(stats.train.to_numpy(), yte.sum(0))
    q = args.run / "qat"
    p_ref = np.load(args.run / "probs_test.npy")
    p_std = np.load(q / f"std_{args.tag}" / "probs_test.npy")
    p_bal = np.load(q / f"bal_{args.tag}" / "probs_test.npy")
    res = paired_gap_difference(yte, p_ref, p_std, p_bal, g, n_boot=args.n_boot)
    res["groups"] = ginfo
    (q / f"compare_{args.tag}.json").write_text(json.dumps(res, indent=1))
    P, C = res["point"], res["ci95"]
    names = {"G_a": "G, standard QAT", "G_b": "G, class-balanced QAT",
             "G_a_minus_G_b": "G_std - G_bal (positive = balancing helps)",
             "low_drop_a_minus_b": "low-group drop, std - bal",
             "macro_drop_a_minus_b": "macro drop, std - bal"}
    md = [f"# Standard vs class-balanced QAT, {args.tag}: {args.run.name} (test, {args.n_boot} paired resamples)", "",
          "| quantity | estimate | 95% CI |", "|---|---|---|"]
    md += [f"| {names[k]} | {P[k]:+.4f} | [{C[k][0]:+.4f}, {C[k][1]:+.4f}] |" for k in names]
    (q / f"compare_{args.tag}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
