"""Figure for the two-datasets example, drawn as a zip plot (Morris, White and Crowther,
Stat. Med. 2019): one horizontal line per release, the true count as a vertical line,
intervals that miss it in red. Left NLTCS, right the constructed dataset D'; in each,
20 FISSION-3 certificates (top) and 20 NAPSU-MQ intervals (bottom).

Usage: python experiments/figure_same_marginals.py OUT.pdf
Reads results/same_marginals/{workload.json,certificates.csv,napsu_nltcs.csv,napsu_upper.csv}.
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

RESULTS = Path(__file__).resolve().parents[1] / "results" / "same_marginals"
HIT, MISS = "black", "#c0392b"


def main(out: str) -> None:
    work = json.loads((RESULTS / "workload.json").read_text())
    certs = pd.read_csv(RESULTS / "certificates.csv")
    plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9,
                         "axes.linewidth": 0.5, "xtick.major.width": 0.5,
                         "xtick.major.size": 2.5, "ytick.major.size": 0})
    fig, axes = plt.subplots(1, 2, figsize=(4.8, 2.3), sharey=True)
    panels = (("nltcs", "NLTCS", work["truth_nltcs"]), ("upper", "$D'$", work["truth_new"]))
    for ax, (name, title, truth) in zip(axes, panels):
        napsu = pd.read_csv(RESULTS / f"napsu_{name}.csv").query("target == @work['target_index']")
        groups = ((certs[certs["dataset"] == name], 22), (napsu, 0))
        for frame, base in groups:
            for i, (low, high) in enumerate(zip(frame["low"], frame["high"])):
                ax.plot([low, high], [base + i, base + i], lw=0.8, solid_capstyle="butt",
                        color=HIT if low <= truth <= high else MISS)
        ax.axvline(truth, color="black", lw=0.6, ls=(0, (3, 2)))
        ax.set_title(f"{title}: true count {truth:,}".replace(",", "{,}"), fontsize=9)
        ax.set_xlim(0, 12000)
        ax.set_xticks([0, 4000, 8000, 12000])
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "{,}")))
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks([9.5, 31.5], ["NAPSU-MQ", "certificate"])
    axes[0].set_ylim(-1.5, 42.5)
    fig.supxlabel("count of cell $(0,7,12)$; one line per release", fontsize=9, y=0.02)
    fig.tight_layout(pad=0.3, w_pad=1.0)
    fig.savefig(out)


if __name__ == "__main__":
    main(sys.argv[1])
