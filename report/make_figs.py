"""Figures for the report, from report/data.json (only needs numpy + matplotlib).

    python report/make_figs.py            -> report/figs/{labels,groups,balance}.pdf

Colors: the first three slots of the validated categorical palette (blue, orange, aqua; all-pairs CVD
dE >= 9.2). Aqua is below 3:1 contrast on white, so every series also has its own marker shape and a
legend, and every plotted number is also in a table in the report.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "data.json").read_text())
OUT = HERE / "figs"
OUT.mkdir(exist_ok=True)

COL = {"low": "#2a78d6", "mid": "#eb6834", "high": "#1baf7a"}
MARK = {"low": "o", "mid": "s", "high": "^"}
NAME = {"low": "Low (<200 train pos.)", "mid": "Mid (200-999)", "high": "High (>=1000)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COLW, FULLW = 3.25, 6.875

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------- Fig. 1: the long tail
def fig_labels():
    tr = np.array(D["train_pos"])
    grp = np.array(D["group"])
    ev = np.array(D["evaluable"])
    order = np.argsort(-tr)
    x = np.arange(len(tr))
    fig, ax = plt.subplots(figsize=(COLW, 1.75))
    for k in ("high", "mid", "low"):
        for evaluable in (True, False):
            m = (grp[order] == k) & (ev[order] == evaluable)
            if not m.any():
                continue
            ax.scatter(x[m], tr[order][m], s=11, marker=MARK[k], linewidths=0.8,
                       facecolors=COL[k] if evaluable else "white", edgecolors=COL[k],
                       label=NAME[k] if evaluable else None, zorder=3)
    for y in (200, 1000):
        ax.axhline(y, color=INK2, linewidth=0.5, linestyle=(0, (3, 3)), zorder=1)
    ax.set_yscale("log")
    ax.set_xlim(-1.5, len(tr) + 0.5)
    ax.set_xlabel("ECG statement, sorted by frequency (71)")
    ax.set_ylabel("Training positives")
    ax.scatter([], [], s=11, marker="o", facecolors="white", edgecolors=INK2, linewidths=0.8,
               label="< 10 test positives (not evaluable)")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.3, borderaxespad=0.1, labelspacing=0.3)
    grid(ax)
    fig.savefig(OUT / "labels.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 2: group drops and G
CONFIGS = [("w8a8", "PTQ\nW8A8"), ("w4a8", "PTQ\nW4A8"), ("std", "QAT W4A8\nstandard"),
           ("bal", "QAT W4A8\nbalanced")]


def fig_groups():
    Q = D["three_seeds"]["quantities"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(FULLW, 2.0), gridspec_kw={"width_ratios": [1.35, 1]})
    off = {"low": -0.22, "mid": 0.0, "high": 0.22}
    for i, (c, _) in enumerate(CONFIGS):
        for k in ("low", "mid", "high"):
            q = Q[f"{c}.drop_{k}"]
            lo, hi = q["ci95"]
            a.errorbar(i + off[k], q["mean"], yerr=[[q["mean"] - lo], [hi - q["mean"]]], fmt=MARK[k],
                       color=COL[k], markersize=4.5, elinewidth=1.0, capsize=0,
                       markeredgecolor="white", markeredgewidth=0.6,
                       label=NAME[k] if i == 0 else None, zorder=3)
    a.axhline(0, color=INK2, linewidth=0.6)
    a.set_xticks(range(len(CONFIGS)), [n for _, n in CONFIGS])
    a.set_ylabel(r"AUROC drop vs FP32 (mean $\pm$ 95% CI)")
    a.set_title("(a) Mean drop per frequency group", loc="left")
    a.legend(frameon=False, loc="upper left", ncol=3, handletextpad=0.2, columnspacing=0.8,
             borderaxespad=0.0)
    a.set_ylim(-0.006, 0.0185)
    grid(a)

    for i, (c, _) in enumerate(CONFIGS):
        q = Q[f"{c}.G"]
        lo, hi = q["ci95"]
        b.errorbar(i, q["mean"], yerr=[[q["mean"] - lo], [hi - q["mean"]]], fmt="D", color=INK,
                   markersize=4, elinewidth=1.2, capsize=0, zorder=3,
                   label="3-seed mean, 95% CI" if i == 0 else None)
        b.scatter(i + np.array([-0.18, -0.12, -0.06]) + 0.36, q["per_seed"], s=9, marker="o",
                  facecolors="white", edgecolors=INK2, linewidths=0.7, zorder=2,
                  label="single seed" if i == 0 else None)
    b.axhline(0, color=INK2, linewidth=0.6)
    b.set_xticks(range(len(CONFIGS)), [n for _, n in CONFIGS])
    b.set_ylabel(r"$G$ = low drop $-$ high drop")
    b.set_title(r"(b) Rare-label gap $G$ ($G>0$: rare labels lose more)", loc="left")
    b.legend(frameon=False, loc="lower left", handletextpad=0.2, borderaxespad=0.0)
    b.set_ylim(-0.0175, 0.0135)
    grid(b)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "groups.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Fig. 3: what balancing moves
def fig_balance():
    tr = np.array(D["train_pos"])
    grp = np.array(D["group"])
    ev = np.array(D["evaluable"])
    d_std = np.array(D["per_label_drop_seedmean"]["std"])
    d_bal = np.array(D["per_label_drop_seedmean"]["bal"])
    gain = d_std - d_bal   # positive: balanced QAT keeps more AUROC on this label
    fig, ax = plt.subplots(figsize=(COLW, 1.9))
    for k in ("low", "mid", "high"):
        m = (grp == k) & ev
        ax.scatter(tr[m], gain[m], s=12, marker=MARK[k], color=COL[k], edgecolors="white",
                   linewidths=0.4, label=NAME[k], zorder=3)
        ax.plot([tr[m].min(), tr[m].max()], [gain[m].mean()] * 2, color=COL[k], linewidth=1.6,
                zorder=2, solid_capstyle="round")
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlabel("Training positives (evaluable labels)")
    ax.set_ylabel("AUROC gained by balancing\n(std drop $-$ bal drop)")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.2, borderaxespad=0.0, labelspacing=0.3)
    grid(ax)
    fig.savefig(OUT / "balance.pdf")
    plt.close(fig)


if __name__ == "__main__":
    fig_labels()
    fig_groups()
    fig_balance()
    print("figures ->", OUT)
