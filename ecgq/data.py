"""Load the arrays written by scripts/prepare_ptbxl.py and cut them the way the benchmark does.

Benchmark conventions (helme/ecg_ptbxl_benchmarking, fastai_model.py / utils.py):
  * one global StandardScaler over every training sample value (not per lead)
  * training: one random 2.5 s crop (250 samples at 100 Hz) per record per epoch
  * evaluation: 2.5 s windows with stride 1.25 s (7 per 10 s record), sigmoid, max over windows
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

WIN = 250
STRIDE = 125


class PTBXL:
    def __init__(self, root, task="all", fs=100):
        root = Path(root)
        X = np.load(root / f"X_{fs}.npy", mmap_mode="r")
        self.y = np.load(root / f"y_{task}.npy").astype(np.float32)
        self.classes = json.loads((root / f"classes_{task}.json").read_text())
        meta = pd.read_csv(root / "meta.csv", index_col="ecg_id")
        self.split = meta.split.to_numpy()
        self.idx = {s: np.flatnonzero(self.split == s) for s in ("train", "val", "test")}
        tr = np.asarray(X[self.idx["train"]], dtype=np.float64)
        self.mean, self.std = float(tr.mean()), float(tr.std())
        del tr
        # (N, 12, T), standardised, float32
        self.X = torch.from_numpy(
            ((np.asarray(X, dtype=np.float32) - self.mean) / self.std).transpose(0, 2, 1).copy())

    def tensors(self, split, limit=None):
        i = self.idx[split] if limit is None else self.idx[split][:limit]
        return self.X[i], torch.from_numpy(self.y[i])


def random_crops(x, generator=None):
    """x: (B, 12, T) -> (B, 12, WIN), one random window per record."""
    B, C, T = x.shape
    start = torch.randint(0, T - WIN + 1, (B,), generator=generator, device=x.device)
    pos = (start[:, None] + torch.arange(WIN, device=x.device))[:, None, :].expand(B, C, WIN)
    return torch.gather(x, 2, pos)


def windows(x):
    """x: (B, 12, T) -> (B * n_win, 12, WIN) sliding windows, n_win = 7 for T = 1000."""
    w = x.unfold(2, WIN, STRIDE)  # (B, 12, n_win, WIN)
    B, C, n, L = w.shape
    return w.permute(0, 2, 1, 3).reshape(B * n, C, L), n
