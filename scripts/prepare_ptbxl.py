"""Turn the raw PTB-XL v1.0.3 download into arrays ready for training.

Follows the label definitions of Strodthoff et al. 2021 (helme/ecg_ptbxl_benchmarking):
an SCP statement counts as present whenever it appears in scp_codes, whatever its
likelihood value. Splits are the official ones: folds 1-8 train, 9 val, 10 test.

Outputs (in --out):
  X_{fs}.npy           float32 (N, T, 12), millivolts, rows ordered by ecg_id
  meta.csv             ecg_id, patient_id, strat_fold, split, age, sex, validated_by_human, ...
  y_{task}.npy         uint8 multi-hot (N, C) for task in all/diagnostic/subdiagnostic/
                       superdiagnostic/form/rhythm
  classes_{task}.json  column order of y_{task}
  label_stats.csv      per task and label: train/val/test counts and train prevalence
  norm_{fs}.json       per-lead mean/std computed on the training folds only

No wfdb dependency: PTB-XL stores format-16 (little-endian int16) signals, decoded here
with the gain and baseline read from each .hea header.

Usage:
  python prepare_ptbxl.py --root data/ptb-xl-...-1.0.3 --out data/processed --fs 100
"""
import argparse
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd

TASKS = ["all", "diagnostic", "subdiagnostic", "superdiagnostic", "form", "rhythm"]
LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def parse_header(hea_path):
    lines = [l for l in hea_path.read_text().splitlines() if l and not l.startswith("#")]
    n_sig, fs, n_samp = (lambda f: (int(f[1]), float(f[2]), int(f[3])))(lines[0].split())
    gains, baselines, names = [], [], []
    for line in lines[1 : 1 + n_sig]:
        f = line.split()
        if f[1] != "16":
            raise ValueError(f"{hea_path}: unexpected storage format {f[1]}")
        g = f[2].split("/")[0]  # e.g. "1000.0(0)" or "1000.0"
        if "(" in g:
            gain, base = g.rstrip(")").split("(")
            baselines.append(int(base))
        else:
            gain = g
            baselines.append(int(f[4]))  # ADC zero
        gains.append(float(gain))
        names.append(f[-1].upper())
    return n_samp, fs, np.array(gains), np.array(baselines), names


def read_record(root, rel):
    hea = root / f"{rel}.hea"
    n_samp, fs, gains, baselines, names = parse_header(hea)
    if names != LEADS:
        raise ValueError(f"{hea}: lead order {names}")
    raw = np.fromfile(root / f"{rel}.dat", dtype="<i2")
    if raw.size != n_samp * 12:
        raise ValueError(f"{rel}: {raw.size} samples, expected {n_samp * 12}")
    return ((raw.reshape(n_samp, 12) - baselines) / gains).astype(np.float32)


def build_labels(df, scp):
    diag = scp[scp.diagnostic == 1]
    keep = {
        "all": lambda c: c in scp.index,
        "diagnostic": lambda c: c in diag.index,
        "form": lambda c: c in scp.index and scp.loc[c, "form"] == 1,
        "rhythm": lambda c: c in scp.index and scp.loc[c, "rhythm"] == 1,
    }
    per_record = {t: [] for t in TASKS}
    for codes in df.scp_codes:
        for t, ok in keep.items():
            per_record[t].append(sorted({c for c in codes if ok(c)}))
        per_record["subdiagnostic"].append(
            sorted({diag.loc[c, "diagnostic_subclass"] for c in codes if c in diag.index})
        )
        per_record["superdiagnostic"].append(
            sorted({diag.loc[c, "diagnostic_class"] for c in codes if c in diag.index})
        )
    out = {}
    for t, lists in per_record.items():
        classes = sorted({c for l in lists for c in l})
        idx = {c: i for i, c in enumerate(classes)}
        y = np.zeros((len(lists), len(classes)), dtype=np.uint8)
        for r, l in enumerate(lists):
            y[r, [idx[c] for c in l]] = 1
        out[t] = (classes, y)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fs", type=int, choices=[100, 500], default=100)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.root / "ptbxl_database.csv", index_col="ecg_id").sort_index()
    df["scp_codes"] = df.scp_codes.apply(ast.literal_eval)
    scp = pd.read_csv(args.root / "scp_statements.csv", index_col=0)
    df["split"] = np.select([df.strat_fold <= 8, df.strat_fold == 9], ["train", "val"], "test")
    if (df.groupby("patient_id").split.nunique() > 1).any():
        raise ValueError("a patient appears in more than one split")

    labels = build_labels(df, scp)
    stats = []
    split = df.split.to_numpy()
    for t, (classes, y) in labels.items():
        np.save(args.out / f"y_{t}.npy", y)
        (args.out / f"classes_{t}.json").write_text(json.dumps(classes))
        for j, c in enumerate(classes):
            n = {s: int(y[split == s, j].sum()) for s in ("train", "val", "test")}
            stats.append({"task": t, "label": c, **n,
                          "train_prev": n["train"] / (split == "train").sum()})
        print(f"{t:16s} {len(classes):3d} classes, "
              f"{(y.sum(1) == 0).sum():5d} records with no label in this task")
    pd.DataFrame(stats).sort_values(["task", "train"], ascending=[True, False]).to_csv(
        args.out / "label_stats.csv", index=False)

    col = "filename_lr" if args.fs == 100 else "filename_hr"
    T = 10 * args.fs
    X = np.lib.format.open_memmap(args.out / f"X_{args.fs}.npy", mode="w+",
                                  dtype=np.float32, shape=(len(df), T, 12))
    for i, rel in enumerate(df[col]):
        sig = read_record(args.root, rel)
        if sig.shape[0] != T:
            raise ValueError(f"{rel}: {sig.shape[0]} samples, expected {T}")
        X[i] = sig
        if (i + 1) % 2000 == 0:
            print(f"  read {i + 1}/{len(df)}")
    X.flush()

    tr = X[split == "train"]
    mean = tr.mean(axis=(0, 1), dtype=np.float64)
    std = tr.std(axis=(0, 1), dtype=np.float64)
    (args.out / f"norm_{args.fs}.json").write_text(json.dumps(
        {"leads": LEADS, "mean": mean.tolist(), "std": std.tolist()}, indent=1))

    meta_cols = ["patient_id", "strat_fold", "split", "age", "sex", "validated_by_human",
                 "heart_axis", "pacemaker", "baseline_drift", "static_noise",
                 "burst_noise", "electrodes_problems", "device"]
    df[meta_cols].to_csv(args.out / "meta.csv")
    print(f"records {len(df)}, patients {df.patient_id.nunique()}, "
          f"train/val/test {[(split == s).sum() for s in ('train', 'val', 'test')]}")
    print(f"X_{args.fs}: {X.shape}, range [{X.min():.2f}, {X.max():.2f}] mV")


if __name__ == "__main__":
    main()
