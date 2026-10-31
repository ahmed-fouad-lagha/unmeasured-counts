"""Plot the saved noise-aware comparator study; write only to figures/."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import NullLocator


def main():
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "results/noise_aware_certification/summary.csv")
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10,
                         "axes.titlesize": 11, "legend.fontsize": 9,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2), sharey=True)
    styles = [
        ("BOX", "BOX", "#333333", "o", "-"),
        ("TA-UNIFORM", "TA baseline (uniform ref.)", "#EE7733", "s", "--"),
        ("FACE-UNIFORM", "FACE-TA (uniform ref.)", "#0077BB", "^", "--"),
        ("REF-UNIFORM", "REF-TA (uniform ref.)", "#009988", "+", "-"),
        ("REF-ORACLE", "REF-TA (oracle ref.; diagnostic)", "#AA3377", "D", ":"),
    ]
    for ax, target in zip(axes, ["Adult-T2", "Bank-T2", "Credit-T2"]):
        rows = data[(data.target == target) & (data.n == 2000)]
        for method, label, color, marker, linestyle in styles:
            series = rows[rows.method == method].sort_values("epsilon")
            ax.plot(series.epsilon, series.mean_width, label=label, color=color,
                    marker=marker, linestyle=linestyle, linewidth=1.5,
                    markersize=5, markerfacecolor="white" if marker != "+" else color)
        ax.set_title(target)
        ax.set_xscale("log")
        ax.set_xticks([.25, 1., 4.], ["0.25", "1", "4"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel(r"Privacy budget $\varepsilon$")
        ax.set_ylim(0, .92)
        ax.grid(alpha=.25, linestyle=":")
    axes[0].set_ylabel("Mean clipped interval width")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .01),
               ncol=3, frameon=False, columnspacing=1.4, handlelength=2.4)
    fig.subplots_adjust(left=.075, right=.99, top=.89, bottom=.30, wspace=.12)
    output = root / "figures/noise_aware_controls.pdf"
    output.parent.mkdir(exist_ok=True)
    fig.savefig(output)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
