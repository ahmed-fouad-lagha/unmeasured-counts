"""Plot saved secondary decision rates; output only in figures/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch


def main():
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "results/threshold_decisions/rates.csv")
    styles = [
        ("BOX", "BOX", "#333333", "-"),
        ("TA-UNIFORM", "TA baseline (uniform ref.)", "#EE7733", "--"),
        ("FACE-UNIFORM", "FACE-TA (uniform ref.)", "#0077BB", "--"),
        ("REF-UNIFORM", "REF-TA (uniform ref.)", "#009988", "-"),
        ("REF-ORACLE", "REF-TA (oracle ref.; diagnostic)", "#AA3377", ":"),
    ]
    plt.rcParams.update({"font.size": 10, "legend.fontsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    for ax, target in zip(axes, ["Adult-T2", "Bank-T2", "Credit-T2"]):
        rows = data[(data.target == target) & (data.n == 2000) & (data.epsilon == 1.)]
        metadata = rows.iloc[0]
        ax.axvspan(metadata.identified_lower, metadata.identified_upper,
                   color="#BBBBBB", alpha=.3, zorder=0)
        for method, label, color, linestyle in styles:
            series = rows[rows.method == method].sort_values("threshold_percent")
            ax.plot(series.threshold, series.correct_rate, label=label,
                    color=color, linestyle=linestyle, linewidth=1.6)
        ax.set_title(target)
        ax.set_xlabel(r"Illustrative threshold $\tau$")
        ax.set_xlim(.01, .99)
        ax.set_xticks([.01, .25, .5, .75, .99], ["0.01", "0.25", "0.50", "0.75", "0.99"])
        ax.set_ylim(-.03, 1.03)
        ax.grid(alpha=.25, linestyle=":")
    axes[0].set_ylabel("Correct-decision fraction")
    handles, labels = axes[0].get_legend_handles_labels()
    handles.append(Patch(facecolor="#BBBBBB", edgecolor="#888888", alpha=.3))
    labels.append("Exact identified interval")
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .01),
               ncol=3, frameon=False, columnspacing=1.4, handlelength=2.4)
    fig.subplots_adjust(left=.075, right=.975, top=.89, bottom=.30, wspace=.18)
    output = root / "figures/threshold_decisions.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
