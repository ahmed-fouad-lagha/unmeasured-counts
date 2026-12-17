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
INK, MUTED, ACCENT = "#222222", "#8a8a8a", "#c0392b"


def main(out: str) -> None:
    work = json.loads((RESULTS / "same_marginals" / "workload.json").read_text())
    target = work["target_index"]
    cov = pd.read_csv(RESULTS / "coverage" / "nltcs_eps1.csv")
    first = cov[(cov["run"] == 0) & (cov["target"] == target)].iloc[0]
    napsu = {name: pd.read_csv(RESULTS / "same_marginals" / f"napsu_{name}.csv")
             .query("target == @target") for name in ("nltcs", "upper")}

    plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(4.8, 1.75))
    rows = {"Identified interval": 4, "Certificate (fission-3)": 3,
            "NAPSU-MQ on NLTCS": 2, "NAPSU-MQ on $D'$": 1}

    low, high = work["identified"]
    ax.plot([low, high], [4, 4], color=INK, lw=5, solid_capstyle="butt")
    ax.plot([first["FISSION-3:low"], first["FISSION-3:high"]], [3, 3], color=INK, lw=2)
    for name, y in (("nltcs", 2), ("upper", 1)):
        d = napsu[name].reset_index(drop=True)
        offsets = (d.index - (len(d) - 1) / 2) / len(d) * 0.5
        for (_, r), o in zip(d.iterrows(), offsets):
            ax.plot([r["low"], r["high"]], [y + o, y + o], color=MUTED, lw=1)

    for value, label, side in ((work["truth_nltcs"], "NLTCS", "right"),
                               (work["truth_new"], "$D'$", "left")):
        ax.axvline(value, color=ACCENT, lw=0.9, ls="--")
        shift = -150 if side == "right" else 150
        ax.text(value + shift, 4.75, f"{label}: {value:,}", color=ACCENT, ha=side,
                va="center", fontsize=7)

    ax.set_yticks(list(rows.values()), list(rows.keys()))
    ax.set_ylim(0.5, 5.1)
    ax.set_xlim(0, 13500)
    ax.set_xticks([0, 3000, 6000, 9000, 12000])
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_xlabel("count of target cell $(0,7,12)$")
    ax.tick_params(length=2, width=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1])
