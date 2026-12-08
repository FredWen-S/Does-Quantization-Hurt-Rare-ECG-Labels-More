"""Poster figures at print size (48 x 36 in poster), from report/data.json.

    python poster/make_figs.py        -> poster/figs/{labels,drops,gap,balance,latency}.pdf

Text is typeset by pdflatex through matplotlib's pgf backend, in the poster's own font (Source Sans Pro),
so figure labels match the body text. Colors: the same validated categorical slots as the report
(blue, orange, aqua for the low / mid / high groups), each series also has its own marker shape.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("pgf")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
D = json.loads((ROOT / "report" / "data.json").read_text())
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(exist_ok=True)

COL = {"low": "#2a78d6", "mid": "#eb6834", "high": "#1baf7a"}
MARK = {"low": "o", "mid": "s", "high": "^"}
NAME = {"low": r"Low ($<$200 train pos.)", "mid": "Mid (200--999)", "high": r"High ($\geq$1,000)"}
INK, INK2, GRID, GRAY = "#0b0b0b", "#52514e", "#e4e3df", "#9b9a96"

# body text on the poster is 30 pt; figure text a little smaller
plt.rcParams.update({
    "pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "sans-serif",
    "pgf.preamble": "\n".join([r"\usepackage[T1]{fontenc}", r"\usepackage[default]{sourcesanspro}",
                               r"\usepackage[italic]{mathastext}"]),
    "font.size": 28, "axes.titlesize": 28, "axes.labelsize": 28, "xtick.labelsize": 26,
    "ytick.labelsize": 26, "legend.fontsize": 26,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.6,
    "xtick.major.width": 1.6, "ytick.major.width": 1.6, "xtick.major.size": 8, "ytick.major.size": 8,
    "lines.linewidth": 3, "savefig.bbox": "tight", "savefig.pad_inches": 0.05,
})


def grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=1.2)
    ax.set_axisbelow(True)


Q = D["three_seeds"]["quantities"]


def errbar(ax, x, q, **kw):
    lo, hi = q["ci95"]
    ax.errorbar(x, q["mean"], yerr=[[q["mean"] - lo], [hi - q["mean"]]], capsize=0, **kw)


# ---------------------------------------------------------------- long tail (left column)
def fig_labels():
    tr = np.array(D["train_pos"])
    grp = np.array(D["group"])
    ev = np.array(D["evaluable"])
    order = np.argsort(-tr)
    x = np.arange(len(tr))
    fig, ax = plt.subplots(figsize=(12.6, 5.6))
    for k in ("high", "mid", "low"):
        for evaluable in (True, False):
            m = (grp[order] == k) & (ev[order] == evaluable)
            if m.any():
                ax.scatter(x[m], tr[order][m], s=150, marker=MARK[k], linewidths=2.2,
                           facecolors=COL[k] if evaluable else "white", edgecolors=COL[k],
                           label=NAME[k] if evaluable else None, zorder=3)
    for y in (200, 1000):
        ax.axhline(y, color=INK2, linewidth=1.4, linestyle=(0, (4, 4)), zorder=1)
    ax.scatter([], [], s=150, marker="o", facecolors="white", edgecolors=INK2, linewidths=2.2,
               label=r"hollow: $<$10 test positives, not in $G$")
    ax.set_yscale("log")
    ax.set_xlim(-1.5, len(tr) + 0.5)
    ax.set_xticks([])
    ax.set_xlabel("71 ECG statements, most to least frequent")
    ax.set_ylabel("Training positives")
    leg = ax.legend(frameon=True, loc="upper right", handletextpad=0.2, borderaxespad=0.0, labelspacing=0.3,
                    facecolor="white", edgecolor="none", framealpha=1.0, borderpad=0.3)
    leg.set_zorder(5)
    grid(ax)
    fig.savefig(OUT / "labels.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- group drops (middle column)
CONFIGS = [("w8a8", "PTQ W8A8"), ("w4a8", "PTQ W4A8"), ("std", "QAT W4A8\nstandard"),
           ("bal", "QAT W4A8\nclass-balanced")]


def fig_drops():
    fig, ax = plt.subplots(figsize=(15.6, 6.2))
    off = {"low": -0.2, "mid": 0.0, "high": 0.2}
    for i, (c, _) in enumerate(CONFIGS):
        for k in ("low", "mid", "high"):
            errbar(ax, i + off[k], Q[f"{c}.drop_{k}"], fmt=MARK[k], color=COL[k], markersize=17,
                   elinewidth=3.5, markeredgecolor="white", markeredgewidth=1.5,
                   label=NAME[k] if i == 0 else None, zorder=3)
    ax.axhline(0, color=INK2, linewidth=1.6)
    ax.axvline(1.5, color=INK2, linewidth=1.4, linestyle=(0, (4, 4)))
    ax.set_xticks(range(len(CONFIGS)), [n for _, n in CONFIGS])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(r"AUROC drop vs.\ FP32")
    ax.set_ylim(-0.0065, 0.0250)
    ax.set_yticks(np.arange(-0.005, 0.0201, 0.005))
    # the two things the reader should see, written on the plot
    lo = Q["std.drop_low"]["mean"]
    ax.annotate("rare labels\nnot repaired", xy=(1.74, lo), xytext=(1.62, 0.0175), ha="right", va="center",
                color=INK, fontsize=27, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2, mutation_scale=28,
                                                        shrinkA=4, shrinkB=14))
    mid = Q["bal.drop_mid"]["mean"]
    ax.annotate("common labels\npay instead", xy=(2.95, mid), xytext=(2.68, 0.0175), ha="right", va="center",
                color=INK, fontsize=27, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=2, mutation_scale=28,
                                                        shrinkA=4, shrinkB=14))
    ax.legend(frameon=False, loc="upper left", ncol=3, handletextpad=0.1, columnspacing=1.0,
              borderaxespad=0.0)
    grid(ax)
    fig.savefig(OUT / "drops.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- rare-label gap G (middle column)
def fig_gap():
    fig, ax = plt.subplots(figsize=(15.6, 8.2))
    for i, (c, _) in enumerate(CONFIGS):
        q = Q[f"{c}.G"]
        errbar(ax, i, q, fmt="D", color=INK, markersize=15, elinewidth=4, zorder=3,
               label=r"3-seed mean, 95\% CI" if i == 0 else None)
        ax.scatter(i + 0.22 + np.array([0.0, 0.07, 0.14]), q["per_seed"], s=110, marker="o",
                   facecolors="white", edgecolors=INK2, linewidths=2, zorder=2,
                   label="single seed" if i == 0 else None)
    ax.axhline(0, color=INK2, linewidth=1.6)
    ax.axvline(1.5, color=INK2, linewidth=1.4, linestyle=(0, (4, 4)))
    ax.set_xticks(range(len(CONFIGS)), [n for _, n in CONFIGS])
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylabel(r"$G$ = low drop $-$ high drop")
    ax.set_ylim(-0.0175, 0.0135)
    g2 = Q["w2a8.G"]["mean"]
    ax.text(-0.42, 0.0128, f"2-bit PTQ (not shown): $G=+{g2:.3f}$,\nonly after macro AUROC falls to 0.79",
            ha="left", va="top", color=INK2, fontsize=25)
    ax.legend(frameon=False, loc="lower left", handletextpad=0.1, borderaxespad=0.0)
    grid(ax)
    fig.savefig(OUT / "gap.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- what balancing moves (right column)
def fig_balance():
    tr = np.array(D["train_pos"])
    grp = np.array(D["group"])
    ev = np.array(D["evaluable"])
    gain = np.array(D["per_label_drop_seedmean"]["std"]) - np.array(D["per_label_drop_seedmean"]["bal"])
    fig, ax = plt.subplots(figsize=(12.6, 5.7))
    for k in ("low", "mid", "high"):
        m = (grp == k) & ev
        ax.scatter(tr[m], gain[m], s=170, marker=MARK[k], color=COL[k], edgecolors="white",
                   linewidths=1.2, label=NAME[k], zorder=3)
        ax.plot([tr[m].min(), tr[m].max()], [gain[m].mean()] * 2, color=COL[k], linewidth=5,
                zorder=2, solid_capstyle="round")
    ax.axhline(0, color=INK2, linewidth=1.6)
    ax.set_xscale("log")
    ax.set_xlabel("Training positives (evaluable labels)")
    ax.set_ylabel("AUROC gained\nby balancing")
    ax.legend(frameon=False, loc="upper right", handletextpad=0.1, borderaxespad=0.0, labelspacing=0.3)
    grid(ax)
    fig.savefig(OUT / "balance.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- phone latency (right column)
def fig_latency():
    lat = {(r["model"], r["threads"]): r["median_ms"] for r in D["phone_s0"]["latency"] if r["spin"] == 1}
    threads = [1, 4, 8]
    fig, ax = plt.subplots(figsize=(12.6, 3.9))
    y = np.arange(len(threads))[::-1]
    h = 0.36
    for dy, m, col, name in [(h / 2 + 0.02, "fp32", GRAY, "FP32"), (-h / 2 - 0.02, "int8", COL["low"], "INT8")]:
        v = [lat[(m, t)] for t in threads]
        ax.barh(y + dy, v, height=h, color=col, label=name, zorder=3)
        for yy, vv in zip(y + dy, v):
            ax.text(vv + 1.5, yy, f"{vv:.1f}", va="center", ha="left", color=INK, fontsize=26)
    ax.set_yticks(y, [f"{t} thread{'s' if t > 1 else ''}" for t in threads])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("ms per 10 s ECG (median of 200 calls)")
    ax.set_xlim(0, 122)
    ax.legend(frameon=False, loc="lower right", handletextpad=0.3, borderaxespad=0.0)
    grid(ax, "x")
    fig.savefig(OUT / "latency.pdf")
    plt.close(fig)


if __name__ == "__main__":
    for f in (fig_labels, fig_drops, fig_gap, fig_balance, fig_latency):
        f()
    print("figures ->", OUT)
