"""Three-seed summary of PTQ and QAT (test fold).

Per seed: point estimates and the per-seed 95% CIs already written by ptq.py / qat.py.
Pooled: the seed mean of each quantity, with a paired bootstrap that resamples test records once per
replicate and applies the same resample to every seed and every model. The interval therefore covers
test-set sampling for this set of three trained models; it does not treat seeds as a random sample
(three seeds are too few for that), so seed-to-seed spread is reported separately as min / max.

Usage: python summarize_seeds.py --data ../data/processed --runs runs/fp32_s0_cpu runs/fp32_s1_cpu runs/fp32_s2_cpu
Writes results/three_seeds.json and results/three_seeds.md
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ecgq.analysis import _auroc_cols, groups
from ecgq.data import PTBXL

MODELS = {"w8a8": "ptq/w8a8", "w4a8": "ptq/w4a8", "w2a8": "ptq/w2a8",
          "std": "qat/std_w4a8", "bal": "qat/bal_w4a8"}
# --gentle: add the max-lr 1e-4 QAT runs (results/gentle_qat_predictions.md)
GENTLE = {"gstd": "qat/std_w4a8_lr1e-4", "gbal": "qat/bal_w4a8_lr1e-4"}
COMPARE = ["G_std-G_bal", "low_drop std-bal", "mid_drop bal-std", "high_drop bal-std",
           "macro_drop w4a8-std", "eval49_drop w4a8-std", "eval49_drop bal-std"]
COMPARE_GENTLE = ["G_gstd-G_gbal", "low_drop gstd-gbal", "mid_drop gbal-gstd", "high_drop gbal-gstd",
                  "macro_drop w4a8-gstd", "macro_drop std-gstd", "low_drop std-gstd", "G_std-G_gstd",
                  "high_drop bal-gbal", "eval49_drop w4a8-gstd", "eval49_drop gbal-gstd"]


def quantities(y, P, g, ev):
    """P[seed][model] -> scores. Returns {name: per-seed array}."""
    out = {}
    for s, p in enumerate(P):
        a = {m: _auroc_cols(y, v) for m, v in p.items()}
        q = {}
        for m in MODELS:
            d = a["fp32"] - a[m]
            q[f"{m}.macro_drop"] = np.nanmean(d)
            q[f"{m}.eval49_drop"] = np.nanmean(d[ev])
            for k, idx in g.items():
                q[f"{m}.drop_{k}"] = d[idx].mean()
            q[f"{m}.G"] = q[f"{m}.drop_low"] - q[f"{m}.drop_high"]
        q["G_std-G_bal"] = q["std.G"] - q["bal.G"]
        q["low_drop std-bal"] = q["std.drop_low"] - q["bal.drop_low"]
        q["high_drop bal-std"] = q["bal.drop_high"] - q["std.drop_high"]
        q["mid_drop bal-std"] = q["bal.drop_mid"] - q["std.drop_mid"]
        q["macro_drop w4a8-std"] = q["w4a8.macro_drop"] - q["std.macro_drop"]
        q["eval49_drop w4a8-std"] = q["w4a8.eval49_drop"] - q["std.eval49_drop"]
        q["eval49_drop bal-std"] = q["bal.eval49_drop"] - q["std.eval49_drop"]
        if "gstd" in MODELS:
            q["G_gstd-G_gbal"] = q["gstd.G"] - q["gbal.G"]
            q["low_drop gstd-gbal"] = q["gstd.drop_low"] - q["gbal.drop_low"]
            q["mid_drop gbal-gstd"] = q["gbal.drop_mid"] - q["gstd.drop_mid"]
            q["high_drop gbal-gstd"] = q["gbal.drop_high"] - q["gstd.drop_high"]
            q["macro_drop w4a8-gstd"] = q["w4a8.macro_drop"] - q["gstd.macro_drop"]
            q["macro_drop std-gstd"] = q["std.macro_drop"] - q["gstd.macro_drop"]
            q["low_drop std-gstd"] = q["std.drop_low"] - q["gstd.drop_low"]
            q["G_std-G_gstd"] = q["std.G"] - q["gstd.G"]
            q["high_drop bal-gbal"] = q["bal.drop_high"] - q["gbal.drop_high"]
            q["eval49_drop w4a8-gstd"] = q["w4a8.eval49_drop"] - q["gstd.eval49_drop"]
            q["eval49_drop gbal-gstd"] = q["gbal.eval49_drop"] - q["gstd.eval49_drop"]
        for k, v in q.items():
            out.setdefault(k, []).append(float(v))
    return {k: np.array(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--runs", type=Path, nargs="+", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", type=Path, default=None,
                    help="default results/three_seeds, or results/gentle_qat with --gentle")
    ap.add_argument("--gentle", action="store_true", help="also load the max-lr 1e-4 QAT runs")
    args = ap.parse_args()
    if args.gentle:
        MODELS.update(GENTLE)
    if args.out is None:
        args.out = Path("results/gentle_qat" if args.gentle else "results/three_seeds")

    ds = PTBXL(args.data)
    y = ds.y[ds.idx["test"]]
    st = pd.read_csv(args.data / "label_stats.csv")
    st = st[st.task == "all"].set_index("label").loc[ds.classes]
    g, ginfo = groups(st.train.to_numpy(), y.sum(0))
    ev = np.zeros(y.shape[1], bool)
    ev[np.concatenate(list(g.values()))] = True

    P = []
    for r in args.runs:
        p = {"fp32": np.load(r / "probs_test.npy")}
        p.update({m: np.load(r / sub / "probs_test.npy") for m, sub in MODELS.items()})
        P.append(p)
    fp32_macro = [float(np.nanmean(_auroc_cols(y, p["fp32"]))) for p in P]

    point = quantities(y, P, g, ev)
    rng = np.random.default_rng(0)
    boot = {k: [] for k in point}
    for b in range(args.n_boot):
        i = rng.integers(0, len(y), len(y))
        yb = y[i]
        for k, v in quantities(yb, [{m: s[i] for m, s in p.items()} for p in P], g, ev).items():
            boot[k].append(v.mean())
        if (b + 1) % 200 == 0:
            print(f"bootstrap {b + 1}/{args.n_boot}", flush=True)

    res = {"runs": [str(r) for r in args.runs], "groups": ginfo, "n_boot": args.n_boot,
           "fp32_macro": fp32_macro, "quantities": {}}
    for k, v in point.items():
        res["quantities"][k] = {"per_seed": v.tolist(), "mean": float(v.mean()),
                                "ci95": [float(np.percentile(boot[k], 2.5)), float(np.percentile(boot[k], 97.5))]}
    args.out.with_suffix(".json").write_text(json.dumps(res, indent=1))

    Q = res["quantities"]
    f = lambda x: f"{x:+.4f}"
    row = lambda k: f"{f(Q[k]['mean'])} [{f(Q[k]['ci95'][0])}, {f(Q[k]['ci95'][1])}]"
    seeds = lambda k: " / ".join(f(x) for x in Q[k]["per_seed"])
    md = [f"# Three seeds, PTQ and QAT ({len(args.runs)} FP32 runs, test fold, {args.n_boot} pooled paired resamples)", "",
          "FP32 test macro AUROC per seed: " + ", ".join(f"{x:.4f}" for x in fp32_macro) +
          f" (mean {np.mean(fp32_macro):.4f}). Evaluable labels: low {ginfo['low']} of {ginfo['low_total']}, "
          f"mid {ginfo['mid']}, high {ginfo['high']}.", "",
          "Drops are FP32 minus quantized (positive = worse). Mean = seed mean; the interval resamples test records "
          "jointly for all seeds and models (test-set uncertainty for these three models, not seed-to-seed).", "",
          "## Per configuration: seed mean [95% CI]", "",
          "| config | macro drop | low drop | mid drop | high drop | **G** |",
          "|---|---|---|---|---|---|"]
    for m in MODELS:
        md.append(f"| {m} | {row(m + '.macro_drop')} | {row(m + '.drop_low')} | {row(m + '.drop_mid')} | "
                  f"{row(m + '.drop_high')} | **{row(m + '.G')}** |")
    md += ["", "## Per seed (s0 / s1 / s2)", "", "| config | macro drop | G |", "|---|---|---|"]
    md += [f"| {m} | {seeds(m + '.macro_drop')} | {seeds(m + '.G')} |" for m in MODELS]
    md += ["", "## Comparisons", "", "| quantity | s0 / s1 / s2 | mean | 95% CI |", "|---|---|---|---|"]
    for k in COMPARE + (COMPARE_GENTLE if args.gentle else []):
        q = Q[k]
        md.append(f"| {k} | {' / '.join(f(x) for x in q['per_seed'])} | {f(q['mean'])} | "
                  f"[{f(q['ci95'][0])}, {f(q['ci95'][1])}] |")
    md += ["", "eval49 = mean over the 49 evaluable labels (excludes the 22 low labels with < 10 test positives)."]
    args.out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
