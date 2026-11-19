"""Train the FP32 xresnet1d101 baseline on PTB-XL (all 71 statements, 100 Hz).

Recipe from helme/ecg_ptbxl_benchmarking (fastai v1 `fit_one_cycle`), reproduced in plain PyTorch:
  50 epochs, batch 128 (drop_last), AdamW (decoupled wd 1e-2, also on BatchNorm), one-cycle lr with
  max 1e-2, warm-up 30%, div 25, final div 1e4, beta1 cycled 0.95 -> 0.85 -> 0.95, beta2 0.99,
  BCE-with-logits, no early stopping (the model after the last epoch is kept).

Outputs in --out: model.pt (weights + normalisation + classes), config.json, log.csv (per epoch),
probs_{val,test}.npy (window-max sigmoid scores, rows ordered as in meta.csv for that split),
metrics.json (macro AUROC and per-label AUROC on val and test).

Usage:
  python train_fp32.py --data ../data/processed --out runs/fp32_s0 --seed 0
  python train_fp32.py --data ../data/processed --out runs/smoke --epochs 1 --limit 512   # smoke test
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ecgq.data import PTBXL, random_crops, windows
from ecgq.metrics import per_label_auroc
from ecgq.model import xresnet1d101


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, x, device, bs=512):
    """Window-max sigmoid scores for full 10 s records x: (N, 12, T)."""
    model.eval()
    out = []
    for i in range(0, len(x), bs):
        w, n = windows(x[i:i + bs].to(device, non_blocking=True))
        logits = model(w).float().view(-1, n, model[-1][-1].out_features)
        out.append(torch.sigmoid(logits).amax(dim=1).cpu())
    return torch.cat(out).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--limit", type=int, default=None, help="use only the first N records per split")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.threads:
        torch.set_num_threads(args.threads)
    set_seed(args.seed)
    dev = torch.device(args.device)

    t0 = time.time()
    ds = PTBXL(args.data)
    xtr, ytr = ds.tensors("train", args.limit)
    xva, yva = ds.tensors("val", args.limit)
    xte, yte = ds.tensors("test", args.limit)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    print(f"data loaded in {time.time() - t0:.0f}s: train {tuple(xtr.shape)}, val {len(xva)}, "
          f"test {len(xte)}, {len(ds.classes)} labels, scaler mean {ds.mean:.4f} std {ds.std:.4f}")

    model = xresnet1d101(len(ds.classes)).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    steps = len(xtr) // args.bs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.95, 0.99),
                            weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=steps, pct_start=0.3,
        anneal_strategy="cos", div_factor=25.0, final_div_factor=1e4,
        cycle_momentum=True, base_momentum=0.85, max_momentum=0.95)
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    cfg = {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "model": "xresnet1d101", "n_params": n_params, "steps_per_epoch": steps,
           "torch": torch.__version__, "scaler_mean": ds.mean, "scaler_std": ds.std}
    (args.out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"xresnet1d101: {n_params / 1e6:.2f} M parameters, {steps} steps/epoch on {dev}")

    log = ["epoch,train_loss,val_loss,val_macro_auroc,lr_end,seconds"]
    for ep in range(args.epochs):
        model.train()
        t = time.time()
        perm = torch.randperm(len(xtr), generator=gen, device=dev)
        tot = 0.0
        for s in range(steps):
            b = perm[s * args.bs:(s + 1) * args.bs]
            logits = model(random_crops(xtr[b], gen))
            loss = F.binary_cross_entropy_with_logits(logits, ytr[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
        pva = predict(model, xva, dev)
        vloss = F.binary_cross_entropy(torch.from_numpy(pva).clamp(1e-7, 1 - 1e-7), yva).item()
        vauc = float(np.nanmean(per_label_auroc(yva.numpy(), pva)))
        sec = time.time() - t
        log.append(f"{ep + 1},{tot / steps:.5f},{vloss:.5f},{vauc:.5f},{sched.get_last_lr()[0]:.2e},{sec:.1f}")
        print(f"epoch {ep + 1:2d}/{args.epochs}  train {tot / steps:.4f}  val loss {vloss:.4f}  "
              f"val macro AUROC {vauc:.4f}  {sec:.0f}s", flush=True)
        (args.out / "log.csv").write_text("\n".join(log) + "\n")

    torch.save({"state_dict": model.state_dict(), "classes": ds.classes,
                "scaler_mean": ds.mean, "scaler_std": ds.std, "config": cfg}, args.out / "model.pt")
    res = {}
    for split, x, y in (("val", xva, yva), ("test", xte, yte)):
        p = predict(model, x, dev)
        np.save(args.out / f"probs_{split}.npy", p)
        auc = per_label_auroc(y.numpy(), p)
        res[split] = {"macro_auroc": float(np.nanmean(auc)),
                      "n_labels_scored": int(np.isfinite(auc).sum()),
                      "per_label": {c: (None if np.isnan(a) else float(a))
                                    for c, a in zip(ds.classes, auc)}}
    (args.out / "metrics.json").write_text(json.dumps(res, indent=1))
    print(f"final  val macro AUROC {res['val']['macro_auroc']:.4f}  "
          f"test macro AUROC {res['test']['macro_auroc']:.4f} "
          f"({res['test']['n_labels_scored']} labels)  total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
