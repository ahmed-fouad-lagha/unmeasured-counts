"""Introductory figure: point estimates versus certified intervals on real releases.

Reads saved trials only (never simulates or refits). For one condition it plots
the first releases in replicate order (no selection): the identified interval
as a band, the Private-PGM point estimate of each release, and the FACE-JOINT-KL
certified interval of the same release. Summary rates in the caption are over
all 500 releases of the condition and are printed by this script.

Output: figures/intro_releases.pdf
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE = "#257de0", "#f47230"          # validated categorical slots 1 and 2
BAND, INK, MUTED = "#d9d9d9", "#1f1f1f", "#6b6b6b"


def load(stem: str) -> pd.DataFrame:
    trials = ROOT / "results"
    truth = pd.read_csv(trials / "noise_aware_certification/trials" / f"{stem}.csv.gz",
                        usecols=["replicate", "truth", "identified_lower", "identified_upper"])
    pgm = pd.read_csv(trials / "private_pgm_baseline/laplace/trials" / f"{stem}.csv.gz")
    joint = pd.read_csv(trials / "reference_adaptation/laplace/trials" / f"{stem}.csv.gz")
    frame = truth.merge(pgm, on="replicate").merge(joint, on="replicate")
    if len(frame) != 500:
        raise RuntimeError(f"Expected 500 aligned releases for {stem}, got {len(frame)}.")
    return frame


def main(stem: str, shown: int, output: Path) -> None:
    frame = load(stem)
    low, up = frame.identified_lower.iloc[0], frame.identified_upper.iloc[0]
    est = frame["PRIVATE-PGM:estimate"].values
    c_low, c_up = frame["FACE-UNION-KL:lower"].values, frame["FACE-UNION-KL:upper"].values
    inside = (est >= low - 1e-12) & (est <= up + 1e-12)
    contains = (c_low <= low + 1e-9) & (c_up >= up - 1e-9) & ~frame["FACE-UNION-KL:failed"].values
    print(f"{stem}: identified [{low:.4f}, {up:.4f}], truth {frame.truth.iloc[0]:.4f}")
    print(f"  Private-PGM inside identified interval: {inside.mean():.3f} of 500 releases")
    print(f"  FACE-JOINT-KL contains identified interval: {contains.mean():.3f}; "
          f"mean width {(c_up - c_low).mean():.3f}")
    print(f"  shown releases 1-{shown}: PGM inside {inside[:shown].sum()}/{shown}, "
          f"certificate contains {contains[:shown].sum()}/{shown}")

    plt.rcParams.update({"font.family": "serif", "font.size": 7.5, "pdf.fonttype": 42,
                         "axes.linewidth": 0.6})
    fig, ax = plt.subplots(figsize=(3.2, 2.5))
    rows = np.arange(shown)[::-1]                       # release 1 at the top
    ax.axvspan(low, up, color=BAND, lw=0, zorder=0)
    ax.hlines(rows, c_low[:shown], c_up[:shown], color=BLUE, lw=1.6, zorder=2,
              capstyle="round")
    ax.scatter(est[:shown], rows, s=16, color=ORANGE, edgecolor="white", linewidth=0.8,
               zorder=3, marker="D")
    miss = ~inside[:shown]
    ax.scatter(est[:shown][miss], rows[miss], s=16, facecolor="none", edgecolor=INK,
               linewidth=0.6, zorder=4, marker="D")

    x_max = float(np.ceil(max(c_up[:shown].max(), est[:shown].max()) * 20) / 20)
    ax.set_xlim(-0.008, x_max)
    ax.set_ylim(-0.8, shown - 0.2)
    ax.set_yticks([])
    ax.set_ylabel(f"Releases 1\u2013{shown}", color=MUTED)
    ax.set_xlabel("Target value", color=INK)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(axis="x", colors=MUTED, length=2)

    # Key above the plot, outside the data area.
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=BAND, edgecolor="none", label="Identified interval"),
        Line2D([], [], color=BLUE, lw=2, solid_capstyle="round",
               label="Our certified interval"),
        Line2D([], [], color=ORANGE, marker="D", ms=4.5, mec="white", mew=0.8, lw=0,
               label="Private-PGM estimate"),
        Line2D([], [], color="none", marker="D", ms=4.5, mfc="none", mec=INK, mew=0.6, lw=0,
               label="Estimate outside interval"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=2,
              frameon=False, fontsize=6.6, handlelength=1.6, columnspacing=1.0,
              borderaxespad=0, handletextpad=0.5)
    fig.tight_layout(pad=0.3)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight", pad_inches=0.02)
    print(f"wrote {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stem", default="credit-Credit-T2-500-1")
    parser.add_argument("--shown", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/intro_releases.pdf")
    args = parser.parse_args()
    main(args.stem, args.shown, args.output)
