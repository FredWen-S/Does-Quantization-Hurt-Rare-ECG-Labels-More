"""Quantization-aware training at 4-bit weights / 8-bit activations, standard or class-balanced.

Starting point: the trained FP32 run, BN statically folded, PTQ scales (MSE range) and calibrated
activation ranges, exactly as in ptq.py. Then:
  * weight scales become learnable (LSQ); weights train through the straight-through estimator
  * activation ranges stay fixed at their calibrated values
  * AdamW, one-cycle lr (max 1e-3, 10% warm-up), weight decay 1e-2 on weights only (not on biases or
    scales), 10 epochs, batch 128, same random 2.5 s crops as FP32 training
  * --loss std : plain BCE-with-logits
    --loss bal : per-label weights w_j = min(cap, median(n) / n_j), n_j = training positives of label j,
                 then rescaled to mean 1 so the overall loss scale matches std; the same schedule and
                 seed as std, so the loss weighting is the only difference
No early stopping: the model after the last epoch is evaluated.

Outputs in <run>/qat/<loss>_w{b}a{a}/: model.pt, config.json, log.csv, probs_{val,test}.npy,
metrics.json (macro AUROC, per-label AUROC, G vs the FP32 run with bootstrap CI).

Usage:
  python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss std
  python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss bal
  gentler schedule (results/gentle_qat_predictions.md):
  python qat.py --run runs/fp32_s0_cpu --data ../data/processed --loss std --lr 1e-4 --tag _lr1e-4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from ecgq.analysis import gap_report, groups
from ecgq.data import PTBXL, random_crops, windows
from ecgq.infer import predict
from ecgq.metrics import per_label_auroc
from ecgq.quant import QuantLayer, calibrate, quantize_model
from ptq import load_run


def label_weights(n_pos, cap):
    n_pos = np.maximum(np.asarray(n_pos, dtype=np.float64), 1.0)
    w = np.minimum(cap, np.median(n_pos) / n_pos)
    return w / w.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--loss", choices=["std", "bal"], required=True)
    ap.add_argument("--bits", type=int, default=4)
    ap.add_argument("--a-bits", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--cap", type=float, default=10.0)
    ap.add_argument("--tag", default="", help="suffix for the output folder, e.g. _lr1e-4")
    ap.add_argument("--seed", type=int, default=None, help="default: the FP32 run's seed")
    ap.add_argument("--calib", type=int, default=512)
    ap.add_argument("--calib-seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--limit", type=int, default=None, help="smoke test: first N records per split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device(args.device)

    ds = PTBXL(args.data)
    fp32, ck = load_run(args.run, len(ds.classes))
    seed = ck["config"]["seed"] if args.seed is None else args.seed
    torch.manual_seed(seed)
    np.random.seed(seed)
    out = args.run / "qat" / f"{args.loss}_w{args.bits}a{args.a_bits}{args.tag}"
    if args.limit:
        out = out.with_name(out.name + f"_smoke{args.limit}")
    out.mkdir(parents=True, exist_ok=True)

    xtr, ytr = ds.tensors("train", args.limit)
    xva, yva = ds.tensors("val", args.limit)
    xte, yte = ds.tensors("test", args.limit)

    # PTQ initialisation, identical to ptq.py
    rng = np.random.default_rng(args.calib_seed)
    ci = np.sort(rng.choice(ds.idx["train"], min(args.calib, len(ds.idx["train"])), replace=False))
    xcal, _ = windows(ds.X[ci])
    model = calibrate(quantize_model(fp32, args.bits, args.a_bits, "mse"), xcal)
    for m in model.modules():
        if isinstance(m, QuantLayer):
            m.enable_qat()
    model.to(dev)

    n_pos_train = ds.y[ds.idx["train"]].sum(0)
    w_lab = (torch.tensor(label_weights(n_pos_train, args.cap), dtype=torch.float32, device=dev)
             if args.loss == "bal" else None)

    scales = [p for n, p in model.named_parameters() if n.endswith("w_scale")]
    decay = [p for n, p in model.named_parameters() if n.endswith("weight")]
    no_decay = [p for n, p in model.named_parameters() if n.endswith("bias")]
    assert len(scales) + len(decay) + len(no_decay) == len(list(model.parameters()))
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd},
                             {"params": no_decay + scales, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.99))
    steps = len(xtr) // args.bs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=steps, pct_start=0.1,
                                                anneal_strategy="cos", cycle_momentum=False)
    gen = torch.Generator(device=dev).manual_seed(seed)
    cfg = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "seed": seed, "steps_per_epoch": steps, "torch": torch.__version__,
           "label_weights": None if w_lab is None else w_lab.cpu().tolist()}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))

    xtr_d, ytr_d = xtr.to(dev), ytr.to(dev)
    p0 = predict(model, xva, dev)
    log = ["epoch,train_loss,val_macro_auroc,seconds",
           f"0,,{np.nanmean(per_label_auroc(yva.numpy(), p0)):.5f},0"]
    print(f"{args.loss} QAT W{args.bits}A{args.a_bits}, seed {seed}: PTQ start val macro AUROC "
          f"{np.nanmean(per_label_auroc(yva.numpy(), p0)):.4f}", flush=True)
    for ep in range(args.epochs):
        model.train()
        t, tot = time.time(), 0.0
        perm = torch.randperm(len(xtr_d), generator=gen, device=dev)
        for s in range(steps):
            b = perm[s * args.bs:(s + 1) * args.bs]
            logits = model(random_crops(xtr_d[b], gen))
            loss = F.binary_cross_entropy_with_logits(logits, ytr_d[b], reduction="none")
            loss = (loss * w_lab).mean() if w_lab is not None else loss.mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        pva = predict(model, xva, dev)
        vauc = float(np.nanmean(per_label_auroc(yva.numpy(), pva)))
        sec = time.time() - t
        log.append(f"{ep + 1},{tot / steps:.5f},{vauc:.5f},{sec:.1f}")
        (out / "log.csv").write_text("\n".join(log) + "\n")
        print(f"epoch {ep + 1:2d}/{args.epochs}  train {tot / steps:.4f}  val macro AUROC {vauc:.4f}  "
              f"{sec:.0f}s", flush=True)

    torch.save({"state_dict": model.state_dict(), "config": cfg}, out / "model.pt")
    res = {}
    for split, x, y in (("val", xva, yva), ("test", xte, yte)):
        p = predict(model, x, dev)
        np.save(out / f"probs_{split}.npy", p)
        auc = per_label_auroc(y.numpy(), p)
        res[f"{split}_macro_auroc"] = float(np.nanmean(auc))
        res[f"{split}_per_label"] = {c: (None if np.isnan(a) else float(a)) for c, a in zip(ds.classes, auc)}
    if not args.limit:
        stats = pd.read_csv(args.data / "label_stats.csv")
        stats = stats[stats.task == "all"].set_index("label").loc[ds.classes]
        g, ginfo = groups(stats.train.to_numpy(), yte.numpy().sum(0))
        rep = gap_report(yte.numpy(), np.load(args.run / "probs_test.npy"),
                         np.load(out / "probs_test.npy"), g, n_boot=args.n_boot)
        res["groups"], res["test_gap"] = ginfo, rep
        P, C = rep["point"], rep["ci95"]
        print(f"test macro AUROC {P['macro_q']:.4f} (FP32 {P['macro_ref']:.4f}); "
              f"G = {P['G']:+.4f} [{C['G'][0]:+.4f}, {C['G'][1]:+.4f}]")
    (out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(f"done: val {res['val_macro_auroc']:.4f}  test {res['test_macro_auroc']:.4f}  -> {out}")


if __name__ == "__main__":
    main()
