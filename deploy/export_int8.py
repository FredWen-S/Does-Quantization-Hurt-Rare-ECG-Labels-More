"""Export a trained FP32 run to ONNX, build a real INT8 model with ONNX Runtime, and check it on the PC.

Steps:
  1. FP32 ONNX: input `x` (n, 12, 250) standardised 2.5 s windows -> `logits` (n, 71); dynamic n.
     Checked against PyTorch on test windows.
  2. INT8 ONNX: onnxruntime.quantization.quantize_static, QDQ format, per-channel symmetric int8
     weights, asymmetric uint8 activations, MinMax calibration on the same 512 training records
     (calib seed 0, 7 windows each) as the PyTorch PTQ simulation.
  3. Both models scored on val/test with the same window-max aggregation as training. For INT8:
     macro AUROC, rare-label gap G vs FP32 (paired bootstrap), and agreement with the PyTorch
     W8A8 simulation (`<run>/ptq/w8a8`).
  4. Files for the phone: test windows (float32, record-major: n_records x 7 x 12 x 250) and the
     PC ONNX Runtime INT8 logits for the same windows, to check the phone's output against.

Outputs in <run>/deploy/: model_fp32.onnx, model_int8.onnx, test_windows.bin, pc_int8_logits.bin,
pc_fp32_logits.bin, probs_{val,test}_{fp32,int8}.npy, summary.json

Usage (from the repo root): python -m deploy.export_int8 --run runs/fp32_s0_cpu --data ../data/processed
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

from ecgq.analysis import gap_report, groups
from ecgq.data import PTBXL, WIN, windows
from ecgq.metrics import per_label_auroc
from ecgq.quant import fold_bn
from ptq import load_run

N_WIN = 7


class Windows(CalibrationDataReader):
    def __init__(self, x, bs=64):
        self.batches = [{"x": x[i:i + bs]} for i in range(0, len(x), bs)]
        self.i = 0

    def get_next(self):
        if self.i >= len(self.batches):
            return None
        self.i += 1
        return self.batches[self.i - 1]


def session(path, threads):
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def run_windows(sess, w, bs=7 * 64):
    """w: (n_windows, 12, WIN) float32 -> logits (n_windows, n_labels)."""
    return np.concatenate([sess.run(["logits"], {"x": w[i:i + bs]})[0] for i in range(0, len(w), bs)])


def record_probs(logits):
    """Window logits (n_records * 7, L) -> sigmoid, max over each record's 7 windows."""
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    return p.reshape(-1, N_WIN, p.shape[-1]).max(axis=1).astype(np.float32)


def label_set_agreement(p, q, thr=0.5):
    """Fraction of records whose set of labels with probability >= thr is identical."""
    return float(((p >= thr) == (q >= thr)).all(axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--opset", type=int, default=17)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = args.run / "deploy"
    out.mkdir(parents=True, exist_ok=True)

    ds = PTBXL(args.data)
    model, _ = load_run(args.run, len(ds.classes))
    p_fp32_torch = {s: np.load(args.run / f"probs_{s}.npy") for s in ("val", "test")}

    # 1. FP32 ONNX export
    f32 = out / "model_fp32.onnx"
    dummy = torch.zeros(N_WIN, 12, WIN)
    model = fold_bn(model)  # ONNX Runtime does not fold the head's BN -> Linear pairs itself
    torch.onnx.export(model, (dummy,), str(f32), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "n"}, "logits": {0: "n"}}, opset_version=args.opset,
                      dynamo=False)
    w = {s: windows(ds.tensors(s)[0])[0].numpy() for s in ("val", "test")}
    s32 = session(f32, args.threads)
    with torch.no_grad():
        ref = model(torch.from_numpy(w["test"][:N_WIN * 64])).numpy()
    err = np.abs(run_windows(s32, w["test"][:N_WIN * 64]) - ref).max()
    print(f"FP32 ONNX vs PyTorch logits, 448 test windows: max abs diff {err:.2e}")
    assert err < 1e-3

    # 2. INT8 ONNX
    pre = out / "model_fp32_pre.onnx"
    quant_pre_process(str(f32), str(pre))
    rng = np.random.default_rng(args.calib_seed)
    ci = np.sort(rng.choice(ds.idx["train"], args.calib, replace=False))
    xcal = windows(ds.X[ci])[0].numpy()
    i8 = out / "model_int8.onnx"
    t = time.time()
    quantize_static(str(pre), str(i8), Windows(xcal), quant_format=QuantFormat.QDQ,
                    per_channel=True, activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=CalibrationMethod.MinMax,
                    extra_options={"WeightSymmetric": True, "ActivationSymmetric": False,
                                   # keep Gemm outputs (incl. the logits) in float, as in the
                                   # PyTorch simulation; uint8 logits leave ~150 distinct scores
                                   "OpTypesToExcludeOutputQuantization": ["Gemm"]})
    pre.unlink()
    print(f"INT8 model built in {time.time() - t:.0f}s from {len(xcal)} calibration windows")

    # 3. score both on val/test
    s8 = session(i8, args.threads)
    res = {"size_MB": {"fp32": f32.stat().st_size / 2**20, "int8": i8.stat().st_size / 2**20},
           "onnxruntime": ort.__version__, "opset": args.opset}
    logits = {}
    for split in ("val", "test"):
        for name, sess in (("fp32", s32), ("int8", s8)):
            t = time.time()
            lg = run_windows(sess, w[split])
            logits[(split, name)] = lg
            p = record_probs(lg)
            np.save(out / f"probs_{split}_{name}.npy", p)
            y = ds.tensors(split)[1].numpy()
            res[f"{split}_{name}_macro_auroc"] = float(np.nanmean(per_label_auroc(y, p)))
            print(f"{split} {name}: macro AUROC {res[f'{split}_{name}_macro_auroc']:.4f} "
                  f"({time.time() - t:.0f}s)", flush=True)

    p8 = np.load(out / "probs_test_int8.npy")
    p_sim = np.load(args.run / "ptq" / "w8a8" / "probs_test.npy")
    res["test_agreement"] = {
        "onnx_fp32_vs_torch_fp32": label_set_agreement(np.load(out / "probs_test_fp32.npy"),
                                                       p_fp32_torch["test"]),
        "onnx_int8_vs_torch_fp32": label_set_agreement(p8, p_fp32_torch["test"]),
        "onnx_int8_vs_torch_w8a8_sim": label_set_agreement(p8, p_sim),
        "torch_w8a8_sim_vs_torch_fp32": label_set_agreement(p_sim, p_fp32_torch["test"]),
        "mean_abs_prob_diff_int8_vs_fp32": float(np.abs(p8 - p_fp32_torch["test"]).mean()),
        "mean_abs_prob_diff_sim_vs_fp32": float(np.abs(p_sim - p_fp32_torch["test"]).mean()),
        "mean_abs_prob_diff_int8_vs_sim": float(np.abs(p8 - p_sim).mean()),
        "max_abs_prob_diff_int8_vs_sim": float(np.abs(p8 - p_sim).max()),
        "distinct_int8_test_logits": int(len(np.unique(logits[("test", "int8")]))),
    }
    yte = ds.tensors("test")[1].numpy()
    stats = pd.read_csv(args.data / "label_stats.csv")
    stats = stats[stats.task == "all"].set_index("label").loc[ds.classes]
    g, ginfo = groups(stats.train.to_numpy(), yte.sum(0))
    rep = gap_report(yte, p_fp32_torch["test"], p8, g)
    res["test_gap_int8_vs_fp32"] = {"point": rep["point"], "ci95": rep["ci95"]}

    # 4. phone inputs and PC references (record-major, 7 consecutive windows per record)
    w["test"].astype(np.float32).tofile(out / "test_windows.bin")
    logits[("test", "int8")].astype(np.float32).tofile(out / "pc_int8_logits.bin")
    logits[("test", "fp32")].astype(np.float32).tofile(out / "pc_fp32_logits.bin")
    res["test_windows"] = {"n_records": int(len(yte)), "windows_per_record": N_WIN,
                           "shape": [int(len(w["test"])), 12, WIN], "dtype": "float32"}
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    P, C = rep["point"], rep["ci95"]
    print(json.dumps(res["test_agreement"], indent=1))
    print(f"ONNX INT8 test macro AUROC {P['macro_q']:.4f} (FP32 {P['macro_ref']:.4f}); "
          f"G = {P['G']:+.4f} [{C['G'][0]:+.4f}, {C['G'][1]:+.4f}]; "
          f"size {res['size_MB']['fp32']:.2f} -> {res['size_MB']['int8']:.2f} MB")


if __name__ == "__main__":
    main()
