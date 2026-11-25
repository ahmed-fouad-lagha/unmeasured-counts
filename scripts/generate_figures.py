from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import NullLocator

# Configure styling.
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'font.size': 8.5,
    'axes.labelsize': 9.5,
    'axes.titlesize': 10,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 7.8,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.8,
    'grid.linewidth': 0.5,
    'grid.alpha': 0.35,
})

RESULTS_DIR = Path("results/private_adaptive_certification_corrected")
OUTPUT_PATH = Path("figures/benchmark_pa_ta.pdf")

def generate_fig3():
    widths_df = pd.read_csv(RESULTS_DIR / "widths.csv")
    paired_df = pd.read_csv(RESULTS_DIR / "paired_comparison.csv")
    pa_label = "PA-TA (rho=0.10)"

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), dpi=300)

    sub_w = widths_df[(widths_df["n"] == 2000) & (widths_df["method"].isin(["BOX", pa_label]))]
    eps_vals = [0.25, 1.0, 4.0]

    # Explicit colors for BOX and the reported PA-TA configuration.
    c_adult_box = "#1E56A0"   # Dark Blue
    c_adult_ta  = "#D62728"   # Crimson Red
    c_bank_box  = "#4A90E2"   # Light Blue
    c_bank_ta   = "#E67E22"   # Amber Orange

    # -------------------------------------------------------------
    # Panel A: Point-Identified Targets (Adult-T1, Bank-T1)
    # -------------------------------------------------------------
    ax1 = axes[0]
    ax1.set_title("(a) Point-ID: Width vs. $\\varepsilon$", fontweight="bold", pad=8)
    
    def series(target, method):
        return sub_w[(sub_w["target"] == target) & (sub_w["method"] == method)].sort_values("epsilon")

    t1_adult_box, t1_adult_pa = series("Adult-T1", "BOX"), series("Adult-T1", pa_label)
    t1_bank_box, t1_bank_pa = series("Bank-T1", "BOX"), series("Bank-T1", pa_label)
    
    ax1.plot(eps_vals, t1_adult_box["mean_width"], 'o-', color=c_adult_box, lw=1.8, ms=5.5, label="Adult (BOX)")
    ax1.plot(eps_vals, t1_adult_pa["mean_width"], 's--', color=c_adult_ta, lw=1.8, ms=5.5, label="Adult (PA-TA)")
    ax1.plot(eps_vals, t1_bank_box["mean_width"], '^-', color=c_bank_box, lw=1.5, ms=5.5, label="Bank (BOX)")
    ax1.plot(eps_vals, t1_bank_pa["mean_width"], 'd--', color=c_bank_ta, lw=1.5, ms=5.5, label="Bank (PA-TA)")

    ax1.set_xscale('log')
    ax1.set_xticks(eps_vals)
    ax1.set_xticklabels(['0.25', '1.0', '4.0'])
    ax1.xaxis.set_minor_locator(NullLocator())
    ax1.set_xlabel("Privacy Budget $\\varepsilon$ ($n=2000$)")
    ax1.set_ylabel("Mean Certificate Width")
    ax1.set_ylim(0.0, 0.62)
    ax1.grid(True, linestyle=":")
    ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#D0D0D0", 
               framealpha=0.92, fontsize=7.4, columnspacing=0.8, borderpad=0.25)

    # -------------------------------------------------------------
    # Panel B: Partially Identified Targets (Adult-T2, Bank-T2)
    # -------------------------------------------------------------
    ax2 = axes[1]
    ax2.set_title("(b) Partial-ID: Width vs. $\\varepsilon$", fontweight="bold", pad=8)

    t2_adult_box, t2_adult_pa = series("Adult-T2", "BOX"), series("Adult-T2", pa_label)
    t2_bank_box, t2_bank_pa = series("Bank-T2", "BOX"), series("Bank-T2", pa_label)

    ax2.plot(eps_vals, t2_adult_box["mean_width"], 'o-', color=c_adult_box, lw=1.8, ms=5.5, label="Adult (BOX)")
    ax2.plot(eps_vals, t2_adult_pa["mean_width"], 's--', color=c_adult_ta, lw=1.8, ms=5.5, label="Adult (PA-TA)")
    ax2.plot(eps_vals, t2_bank_box["mean_width"], '^-', color=c_bank_box, lw=1.5, ms=5.5, label="Bank (BOX)")
    ax2.plot(eps_vals, t2_bank_pa["mean_width"], 'd--', color=c_bank_ta, lw=1.5, ms=5.5, label="Bank (PA-TA)")

    ax2.set_xscale('log')
    ax2.set_xticks(eps_vals)
    ax2.set_xticklabels(['0.25', '1.0', '4.0'])
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.set_xlabel("Privacy Budget $\\varepsilon$ ($n=2000$)")
    ax2.set_ylabel("Mean Certificate Width")
    ax2.set_ylim(0.08, 0.95)
    ax2.grid(True, linestyle=":")
    ax2.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor="#D0D0D0", 
               framealpha=0.92, fontsize=7.4, columnspacing=0.8, borderpad=0.25)

    # -------------------------------------------------------------
    # Panel C: Paired Win Rates with Dedicated Top-Centered Legend
    # -------------------------------------------------------------
    ax3 = axes[2]
    ax3.set_title("(c) Win Rate by Target", fontweight="bold", pad=8)
    
    rep_paired = paired_df[(paired_df["n"] == 2000) & (paired_df["epsilon"] == 1.0) & (paired_df["method"] == pa_label)]
    targets = ['Adult-T1', 'Bank-T1', 'Credit-T1', 'Adult-T2', 'Bank-T2', 'Credit-T2']
    labels = ['Adult\n(T1)', 'Bank\n(T1)', 'Credit\n(T1)', 'Adult\n(T2)', 'Bank\n(T2)', 'Credit\n(T2)']
    
    ta_wins = []
    box_wins = []
    for t in targets:
        row = rep_paired[rep_paired['target'] == t].iloc[0]
        p_ta = row["prop_tighter_than_box"] * 100.0
        ta_wins.append(p_ta)
        box_wins.append(100.0 - p_ta)

    x = np.arange(len(targets))
    width = 0.36

    # Shaded background regions for Point-ID vs Partial-ID
    ax3.axvspan(-0.5, 2.5, color="#FBEAEB", alpha=0.55, zorder=0)
    ax3.axvspan(2.5, 5.5, color="#EBF2FA", alpha=0.55, zorder=0)

    # Bars
    ax3.bar(x - width/2, ta_wins, width, label='PA-TA Narrower', color=c_adult_ta, edgecolor="#9E1B1C", lw=0.7, zorder=3)
    ax3.bar(x + width/2, box_wins, width, label='BOX Narrower', color=c_adult_box, edgecolor="#113665", lw=0.7, zorder=3)

    # Region headers inside the plot top
    ax3.text(1.0, 122, "Point-ID Regime", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#9E1B1C")
    ax3.text(4.0, 122, "Partial-ID Regime", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#113665")

    # Divider line
    ax3.axvline(2.5, color="#888888", linestyle="--", lw=0.9, zorder=2)

    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=8.0)
    ax3.set_xlabel("Target ($n=2000, \\varepsilon=1.0$)")
    ax3.set_ylabel("Win Rate (%)")
    ax3.set_ylim(0, 134)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.grid(True, linestyle=":", axis='y', zorder=1)

    # Dedicated 2-item bar legend centered in the clean space between y=102 and y=116
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 0.88), ncol=2, frameon=True, 
               facecolor="white", edgecolor="#D0D0D0", framealpha=0.95, fontsize=7.4, borderpad=0.25, columnspacing=0.8)

    plt.tight_layout()
    OUTPUT_PATH.parent.mkdir(exist_ok=True)
    fig.savefig(OUTPUT_PATH, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close()
    print(f"Saved {OUTPUT_PATH}")


REGIME_OUTPUT = Path("figures/regime_widths.pdf")
# Categorical slots 1-3 of the validated default palette (all-pairs safe for small multiples).
REGIME_SERIES = (
    ("FACE-UNION-KL", "#2a78d6", "o", "-"),
    ("FACE-KL", "#eb6834", "s", "--"),
    ("ELLIPSOID", "#1baf7a", "^", ":"),
)


def generate_regime_figure():
    """Width relative to BOX-CP across the grid, by noise law and identification status.

    Reads committed summaries only: geometric mean over the three datasets of each
    method's mean width divided by BOX-CP's, for the nine (n, epsilon) conditions.
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paper_numbers import summaries

    frame = summaries()
    frame["method"] = frame["method"].replace({"FACE-UNIFORM-KL": "FACE-KL"})
    reference = (frame[frame.method == "BOX-CP"]
                 .set_index(["mechanism", "dataset", "target", "n", "epsilon"]).mean_width)
    frame = frame[frame.method.isin([name for name, *_ in REGIME_SERIES])].copy()
    frame["ratio"] = frame.mean_width.values / reference.loc[
        list(frame[["mechanism", "dataset", "target", "n", "epsilon"]].itertuples(index=False))
    ].values
    conditions = [(n, eps) for n in (500, 2000, 10000) for eps in (0.25, 1.0, 4.0)]
    x = np.arange(len(conditions))
    labels = [f"{n}\n{eps:g}" for n, eps in conditions]

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.2), dpi=300, sharex=True, sharey="row")
    panels = [("laplace", "T1", "Laplace, point-identified (T1)"),
              ("laplace", "T2", "Laplace, partially identified (T2)"),
              ("gaussian", "T1", "Gaussian, point-identified (T1)"),
              ("gaussian", "T2", "Gaussian, partially identified (T2)")]
    for ax, (mechanism, stratum, title) in zip(axes.flat, panels):
        sub = frame[(frame.mechanism == mechanism) & (frame.stratum == stratum)]
        ax.axhline(1.0, color="#8a8a86", linewidth=1.0, linestyle=(0, (4, 3)), zorder=1)
        # Draw the adapted certificate last so it stays visible where it coincides with FACE-KL.
        for name, color, marker, style in reversed(REGIME_SERIES):
            series = sub[sub.method == name].groupby(["n", "epsilon"]).ratio.apply(
                lambda r: float(np.exp(np.log(r).mean())))
            values = [series.loc[c] for c in conditions]
            ax.plot(x, values, color=color, marker=marker, linestyle=style, linewidth=1.6,
                    markersize=4.5, markeredgecolor="white", markeredgewidth=0.6, zorder=3,
                    label=name)
        ax.set_title(title, fontsize=8.5, loc="left", color="#2b2b29")
        ax.grid(axis="y", color="#d9d8d3", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#55554f", labelsize=7)
    for ax in axes[1]:
        ax.set_xticks(x, labels)
        ax.set_xlabel("$n$ (top) and $\\varepsilon$ (bottom)", fontsize=7.5, color="#55554f")
    for ax in axes[:, 0]:
        ax.set_ylabel("width / BOX-CP", fontsize=7.5, color="#55554f")
    axes[0, 0].text(len(x) - 0.6, 1.0, "BOX-CP", fontsize=6.5, color="#55554f",
                    va="bottom", ha="right")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[::-1], names[::-1], loc="upper center", ncol=3, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    REGIME_OUTPUT.parent.mkdir(exist_ok=True)
    fig.savefig(REGIME_OUTPUT, bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)
    print(f"Saved {REGIME_OUTPUT}")


if __name__ == "__main__":
    generate_fig3()
    generate_regime_figure()
