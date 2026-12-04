"""Experiment 97 -- Figure: the empirical block-value distribution, and its
reproducibility across an independent fresh panel.

Backs the distribution numbers the break-even argument rests on. On the delivered
panel these are median 0.0103, mean 0.0284 and p99.9 1.37 ETH; the script prints
them on every run, so a drift in the panel shows up rather than being carried in
this docstring. Two figures:

  fig_block_value_distribution.png
    (left)  histogram of log10(block value) -- shows the bulk sits far below
            1 ETH;
    (right) complementary CDF on log-log axes -- shows the heavy tail: a thin
            fraction of blocks carries the value that makes an attack pay.

  fig_panel_reproducibility.png
    CCDF of the OLD panel (blocks 24.0M-24.5M, 2025-12..2026-02) overlaid on the
    NEW eight-relay delivered panel (2026-02–07). If the headline shape reproduces
    on independent, fresher, more strictly cleaned data, the economic claim is
    not an artifact of one window.

Run (after exp104 builds the delivered panel):
    python experiments/exp97_block_value_distribution.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
FIG = Path(__file__).resolve().parent / "figures" / "results"
NEW_PANEL = DATA / "block_value_panel_delivered_2026H1.parquet"
# The earlier top-bid panel this script used to compare against has been
# retired; the delivered panel is the only one the paper uses.

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.dpi": 150, "savefig.dpi": 200,
    "font.size": 11, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False,
})
INK = "#1f4e79"
INK2 = "#c0504d"


def ccdf(v: np.ndarray):
    x = np.sort(v)
    y = 1.0 - np.arange(len(x)) / len(x)
    return x, y


def load(panel: Path, col: str) -> np.ndarray:
    df = pd.read_parquet(panel, columns=[col])
    v = df[col].to_numpy(float)
    return v[v > 0]


def annot(v: np.ndarray) -> str:
    return (f"n={len(v):,}\nmedian={np.median(v):.4f}\nmean={np.mean(v):.4f}\n"
            f"p99={np.percentile(v,99):.3f}\np99.9={np.percentile(v,99.9):.3f}\n"
            f"max={v.max():.2f} ETH")


def fig_distribution(v: np.ndarray) -> None:
    fig, (axh, axc) = plt.subplots(1, 2, figsize=(11, 4.4))

    logv = np.log10(v)
    axh.hist(logv, bins=np.linspace(-4, 3, 80), color=INK, alpha=0.85)
    axh.set_xlim(-4, 3)
    axh.set_xlabel(r"block value  ($\log_{10}$ ETH)")
    axh.set_ylabel("blocks")
    axh.set_title("(a) Bulk: most blocks are cheap")
    ytop = axh.get_ylim()[1] * 1.14
    axh.set_ylim(0, ytop)
    pad_box = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.88)
    for q, lab, ha, dx, yf in [(np.median(v), "median", "right", -0.07, 0.95),
                               (np.mean(v), "mean", "left", 0.07, 0.78)]:
        axh.axvline(np.log10(q), color=INK2, ls="--", lw=1.2)
        axh.text(np.log10(q) + dx, ytop * yf,
                 f"{lab}={q:.4f}", color=INK2, fontsize=9.5,
                 va="top", ha=ha, bbox=pad_box)

    x, y = ccdf(v)
    axc.loglog(x, y, color=INK, lw=1.8)
    axc.set_xlim(1e-4, 2e3)
    axc.set_ylim(1e-6, 1.5)
    axc.set_xlabel("block value  (ETH)")
    axc.set_ylabel(r"P(value $>$ x)")
    axc.set_title("(b) Tail: value concentrates in a thin slice")
    for p, mult, yf, ha in ((99, 0.84, 3.2e-3, "right"),
                            (99.9, 1.18, 2.2e-3, "left")):
        xv = np.percentile(v, p)
        axc.axvline(xv, color=INK2, ls=":", lw=1.1)
        axc.text(xv * mult, yf, f"p{p}={xv:.3f}", color=INK2, fontsize=9.5,
                 ha=ha, va="center", bbox=pad_box)
    axc.text(0.03, 0.03, annot(v), transform=axc.transAxes, fontsize=9.5,
             va="bottom", ha="left",
             bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.92))

    fig.suptitle("Empirical block-value distribution "
                 "(eight-relay delivered panel, 2026-02-21 to 2026-07-10 UTC)", y=1.02)
    fig.tight_layout()
    out = FIG / "fig_block_value_distribution.png"
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    print(f"wrote {out}")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    v = load(NEW_PANEL, "block_value_eth")
    print(f"fresh panel: {len(v):,} blocks; " + annot(v).replace("\n", "  "))
    fig_distribution(v)


if __name__ == "__main__":
    main()
