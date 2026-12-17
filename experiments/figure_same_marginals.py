"""Figure for the two-datasets example: NLTCS and the constructed dataset D' give the same
release, so every method returns the same interval distribution on both. The figure shows
the identified interval, the FISSION-3 certificate of the first release, NAPSU-MQ's 20
intervals on each dataset and the two true counts.

Usage: python experiments/figure_same_marginals.py OUT.pdf
Reads results/same_marginals/{workload.json,napsu_nltcs.csv,napsu_upper.csv} and
results/coverage/nltcs_eps1.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, BAND = "black", "#e6e6e6"


def main(out: str) -> None:
    work = json.loads((RESULTS / "same_marginals" / "workload.json").read_text())
    target = work["target_index"]
    cov = pd.read_csv(RESULTS / "coverage" / "nltcs_eps1.csv")
    first = cov[(cov["run"] == 0) & (cov["target"] == target)].iloc[0]
    napsu = {name: pd.read_csv(RESULTS / "same_marginals" / f"napsu_{name}.csv")
             .query("target == @target") for name in ("nltcs", "upper")}

    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "ytick.major.width": 0.5, "xtick.major.size": 2.5,
                         "ytick.major.size": 0})
    fig, ax = plt.subplots(figsize=(4.8, 1.45))

    low, high = work["identified"]
    ax.axvspan(low, high, color=BAND, lw=0)
    ax.text((low + high) / 2, 3.62, "identified interval", ha="center", va="center",
            fontsize=8)

    def interval(lo, hi, y, color, lw=0.9, caps=True):
        ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt")
        if caps:
            ax.plot([lo, lo], [y - 0.12, y + 0.12], color=color, lw=lw)
            ax.plot([hi, hi], [y - 0.12, y + 0.12], color=color, lw=lw)

    interval(first["FISSION-3:low"], first["FISSION-3:high"], 3, INK)
    for name, y in (("nltcs", 2), ("upper", 1)):
        for _, r in napsu[name].iterrows():
            interval(r["low"], r["high"], y, INK, lw=2.5, caps=False)  # 20 overlapping

    for value, label in ((work["truth_nltcs"], "NLTCS"), (work["truth_new"], "$D'$")):
        ax.axvline(value, color=INK, lw=0.5, ls=(0, (3, 2)))
        ax.text(value, 4.05, f"{label}: {value:,}".replace(",", "{,}"), ha="center",
                va="bottom", fontsize=8)

    ax.set_yticks([3, 2, 1], [r"certificate, one release", r"NAPSU-MQ on NLTCS",
                              r"NAPSU-MQ on $D'$"])
    ax.set_ylim(0.5, 4.0)
    ax.set_xlim(0, 12500)
    ax.set_xticks([0, 2500, 5000, 7500, 10000, 12500])
    ax.xaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "{,}")))
    ax.set_xlabel("count of cell $(0,7,12)$")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1])
