import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pathlib import Path

# Configure publication-grade styling (Elsevier / Nature style)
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

out_dir = Path("figures")
out_dir.mkdir(exist_ok=True)

def generate_fig3():
    widths_df = pd.read_csv("results/real_data_benchmark/widths.csv")
    paired_df = pd.read_csv("results/real_data_benchmark/paired_comparison.csv")

    fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.4), dpi=300)

    sub_w = widths_df[widths_df['n'] == 2000]
    eps_vals = [0.25, 1.0, 4.0]

    # Explicit colors for all 4 types
    c_adult_box = "#1E56A0"   # Dark Blue
    c_adult_ta  = "#D62728"   # Crimson Red
    c_bank_box  = "#4A90E2"   # Light Blue
    c_bank_ta   = "#E67E22"   # Amber Orange

    # -------------------------------------------------------------
    # Panel A: Point-Identified Targets (Adult-T1, Bank-T1)
    # -------------------------------------------------------------
    ax1 = axes[0]
    ax1.set_title("(a) Point-ID: Width vs. $\\varepsilon$", fontweight="bold", pad=8)
    
    t1_adult = sub_w[sub_w['target'] == 'Adult-T1'].sort_values('epsilon')
    t1_bank = sub_w[sub_w['target'] == 'Bank-T1'].sort_values('epsilon')
    
    ax1.plot(eps_vals, t1_adult['mean_width_box'], 'o-', color=c_adult_box, lw=1.8, ms=5.5, label="Adult (BOX)")
    ax1.plot(eps_vals, t1_adult['mean_width_ta'], 's--', color=c_adult_ta, lw=1.8, ms=5.5, label="Adult (PA-TA)")
    ax1.plot(eps_vals, t1_bank['mean_width_box'], '^-', color=c_bank_box, lw=1.5, ms=5.5, label="Bank (BOX)")
    ax1.plot(eps_vals, t1_bank['mean_width_ta'], 'd--', color=c_bank_ta, lw=1.5, ms=5.5, label="Bank (PA-TA)")

    ax1.set_xscale('log')
    ax1.set_xticks(eps_vals)
    ax1.set_xticklabels(['0.25', '1.0', '4.0'])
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

    t2_adult = sub_w[sub_w['target'] == 'Adult-T2'].sort_values('epsilon')
    t2_bank = sub_w[sub_w['target'] == 'Bank-T2'].sort_values('epsilon')

    ax2.plot(eps_vals, t2_adult['mean_width_box'], 'o-', color=c_adult_box, lw=1.8, ms=5.5, label="Adult (BOX)")
    ax2.plot(eps_vals, t2_adult['mean_width_ta'], 's--', color=c_adult_ta, lw=1.8, ms=5.5, label="Adult (PA-TA)")
    ax2.plot(eps_vals, t2_bank['mean_width_box'], '^-', color=c_bank_box, lw=1.5, ms=5.5, label="Bank (BOX)")
    ax2.plot(eps_vals, t2_bank['mean_width_ta'], 'd--', color=c_bank_ta, lw=1.5, ms=5.5, label="Bank (PA-TA)")

    ax2.set_xscale('log')
    ax2.set_xticks(eps_vals)
    ax2.set_xticklabels(['0.25', '1.0', '4.0'])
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
    
    rep_paired = paired_df[(paired_df['n'] == 2000) & (paired_df['epsilon'] == 1.0)]
    targets = ['Adult-T1', 'Bank-T1', 'Credit-T1', 'Adult-T2', 'Bank-T2', 'Credit-T2']
    labels = ['Adult\n(T1)', 'Bank\n(T1)', 'Credit\n(T1)', 'Adult\n(T2)', 'Bank\n(T2)', 'Credit\n(T2)']
    
    ta_wins = []
    box_wins = []
    for t in targets:
        row = rep_paired[rep_paired['target'] == t].iloc[0]
        p_ta = row['prop_box_wider_than_ta'] * 100.0
        ta_wins.append(p_ta)
        box_wins.append(100.0 - p_ta)

    x = np.arange(len(targets))
    width = 0.36

    # Shaded background regions for Point-ID vs Partial-ID
    ax3.axvspan(-0.5, 2.5, color="#FBEAEB", alpha=0.55, zorder=0)
    ax3.axvspan(2.5, 5.5, color="#EBF2FA", alpha=0.55, zorder=0)

    # Bars
    b1 = ax3.bar(x - width/2, ta_wins, width, label='PA-TA Narrower', color=c_adult_ta, edgecolor="#9E1B1C", lw=0.7, zorder=3)
    b2 = ax3.bar(x + width/2, box_wins, width, label='BOX Narrower', color=c_adult_box, edgecolor="#113665", lw=0.7, zorder=3)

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
    fig.savefig(out_dir / "fig3_empirical_benchmark.pdf", bbox_inches="tight")
    plt.close()
    print("Saved figures/fig3_empirical_benchmark.pdf")

if __name__ == "__main__":
    generate_fig3()
