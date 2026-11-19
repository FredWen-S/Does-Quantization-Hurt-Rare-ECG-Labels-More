"""Post-training quantization sweep for a trained FP32 run, plus the rare-label gap analysis.

For each weight bit width (default 8, 4, 2) with 8-bit activations:
  fold BN -> per-channel symmetric weight fake-quant -> calibrate activation ranges on 512 training
  records (7 evaluation windows each) -> predict val/test -> per-label AUROC -> G with bootstrap CI.

Outputs in <run>/ptq/:
  w{b}a{a}/probs_{val,test}.npy, w{b}a{a}/metrics.json   per configuration
  summary.json, summary.md                               table over bit widths (test split)

Usage:
  python ptq.py --run runs/fp32_s0_cpu --data ../data/processed
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ecgq.analysis import gap_report, groups
from ecgq.data import PTBXL, windows
from ecgq.infer import predict
from ecgq.metrics import per_label_auroc
from ecgq.model import xresnet1d101
from ecgq.quant import calibrate, fold_bn, model_size_bits, quantize_model


def load_run(run, n_classes):
    ck = torch.load(run / "model.pt", map_location="cpu", weights_only=False)
    m = xresnet1d101(n_classes)
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--bits", type=int, nargs="+", default=[8, 4, 2])
    ap.add_argument("--a-bits", type=int, default=8)
    ap.add_argument("--w-range", choices=["mse", "minmax"], default="mse")
    ap.add_argument("--keep-first-last", action="store_true",
                    help="keep the first conv and the output layer at 8-bit weights")
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    ds = PTBXL(args.data)
    model, ck = load_run(args.run, len(ds.classes))
    assert ck["classes"] == ds.classes
    xva, yva = ds.tensors("val")
    xte, yte = ds.tensors("test")
    yva, yte = yva.numpy(), yte.numpy()
    p_ref = {"val": np.load(args.run / "probs_val.npy"), "test": np.load(args.run / "probs_test.npy")}

    # sanity check: folding BatchNorm must not change the FP32 model
    folded = fold_bn(model)
    diff = np.abs(predict(folded, xte[:256]) - p_ref["test"][:256]).max()
    print(f"BN folding check: max |p_folded - p_fp32| on 256 test records = {diff:.2e}")
    assert diff < 1e-4, "BatchNorm folding changed the model"

    rng = np.random.default_rng(args.calib_seed)
    ci = np.sort(rng.choice(ds.idx["train"], args.calib, replace=False))
    xcal, _ = windows(ds.X[ci])
    print(f"calibration: {args.calib} training records -> {len(xcal)} windows")

    stats = pd.read_csv(args.data / "label_stats.csv")
    stats = stats[stats.task == "all"].set_index("label").loc[ds.classes]
    g, ginfo = groups(stats.train.to_numpy(), yte.sum(0))
    print(f"groups (evaluable on test): {ginfo}")

    out_root = args.run / "ptq"
    rows, summary = [], {"groups": ginfo, "w_range": args.w_range,
                         "keep_first_last": args.keep_first_last, "calib": args.calib,
                         "fp32_params": int(sum(p.numel() for p in model.parameters())),
                         "configs": {}}
    for b in args.bits:
        t = time.time()
        name = f"w{b}a{args.a_bits}" + ("_fl8" if args.keep_first_last else "")
        out = out_root / name
        out.mkdir(parents=True, exist_ok=True)
        q = calibrate(quantize_model(model, b, args.a_bits, args.w_range, args.keep_first_last), xcal)
        res = {"size_MB": model_size_bits(q) / 8 / 2**20}
        for split, x, y in (("val", xva, yva), ("test", xte, yte)):
            p = predict(q, x)
            np.save(out / f"probs_{split}.npy", p)
            res[f"{split}_macro_auroc"] = float(np.nanmean(per_label_auroc(y, p)))
        rep = gap_report(yte, p_ref["test"], np.load(out / "probs_test.npy"), g, n_boot=args.n_boot)
        res["test_gap"] = rep
        (out / "metrics.json").write_text(json.dumps(res, indent=1))
        summary["configs"][name] = {k: v for k, v in res.items() if k != "test_gap"} | {
            "point": rep["point"], "ci95": rep["ci95"]}
        P, C = rep["point"], rep["ci95"]
        fmt = lambda k: f"{P[k]:+.4f} [{C[k][0]:+.4f}, {C[k][1]:+.4f}]"
        rows.append(f"| {name} | {res['size_MB']:.2f} | {P['macro_q']:.4f} | {fmt('macro_drop')} | "
                    f"{fmt('drop_low')} | {fmt('drop_mid')} | {fmt('drop_high')} | **{fmt('G')}** |")
        print(f"{name}: test macro AUROC {P['macro_q']:.4f} (FP32 {P['macro_ref']:.4f}), "
              f"G = {fmt('G')}  [{time.time() - t:.0f}s]", flush=True)

    fp32_mb = summary["fp32_params"] * 4 / 2**20
    md = [f"# PTQ sweep: {args.run.name} (test fold, {args.n_boot} paired bootstrap resamples)", "",
          f"FP32 test macro AUROC {rep['point']['macro_ref']:.4f}, weights {fp32_mb:.2f} MB. "
          f"Weight range: {args.w_range}; activations {args.a_bits}-bit per tensor; "
          f"first/last layer kept at 8 bits: {args.keep_first_last}.",
          f"Evaluable labels: low {ginfo['low']} of {ginfo['low_total']}, mid {ginfo['mid']}, "
          f"high {ginfo['high']}. Drops are FP32 minus quantized (positive = worse); "
          "G = low drop - high drop.", "",
          "| config | MB | macro AUROC | macro drop | low drop | mid drop | high drop | G |",
          "|---|---|---|---|---|---|---|---|", *rows]
    (out_root / "summary.md").write_text("\n".join(md) + "\n")
    (out_root / "summary.json").write_text(json.dumps(summary, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
