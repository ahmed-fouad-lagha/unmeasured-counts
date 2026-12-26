"""Figures of the paper, computed from the committed results.

For each figure, the values it plots are written to OUT_DIR/NAME.csv and the figure to
OUT_DIR/NAME.pdf, typeset with LaTeX at the size it is printed.

- intervals  Figure 1. One MST release of NLTCS (epsilon = 1): for each of the ten
             targets, the identified interval of the released tree, NAPSU-MQ's 95%
             interval from that release (results/napsu_mq/nltcs_eps1.csv, seed 0), and
             the FISSION-3 certificate from a Gaussian release of the same tree at MST's
             two-way noise scale. Values are divided by the true count.
- width_count  Figure 2. FISSION-3 width divided by the true count at epsilon 1: the
               median of each target over the releases that leave it unmeasured, by dataset
               and target order.
- epsilon    Figure 3. Median excess width of FISSION-3 and SHRINK-3 over median oracle
             excess, as in the MST table, at epsilon 0.3, 1 and 3 (results/coverage), on the
             targets that are unmeasured in at least 90% of releases at every epsilon. Error
             bars: 95% bootstrap intervals, resampling releases.

Usage: PYTHONPATH=src python experiments/figures.py OUT_DIR [NAME ...]
"""
from __future__ import annotations

import argparse
import ast
import zlib
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from table import excess, unmeasured_cases

from private_structural_identification import datasets
from private_structural_identification.certificates import (
    certify,
    fission,
    project_to_cone,
    shortest_optimal_direction,
)
from private_structural_identification.junction_tree import CountLP
from private_structural_identification.releases import cdp_rho

matplotlib.use("pdf")
import matplotlib.pyplot as plt

TEXT_WIDTH = 5.15  # inches, the text width of the Springer class
EPSILON, DELTA, ALPHA, TAU = 1.0, 1e-9, 0.05, 3.0
NAPSU_RESULTS, NAPSU_SEED = Path("results/napsu_mq/nltcs_eps1.csv"), 0
EPSILONS = {0.3: "0p3", 1.0: "1", 3.0: "3"}
EPSILON_METHODS = ("FISSION-3", "SHRINK-3")
PLANNER_TARGET = 7  # bathing, cooking and taking medicine: the question of analyst_example.py
DATASETS = {"titanic": "Titanic", "nltcs": "NLTCS", "adult": "Adult", "fire": "Fire", "msnbc": "MSNBC"}
STABLE, BOOTSTRAP = 0.9, 2000
GREY, ACCENT = "0.82", "#b2182b"


def set_style() -> None:
    plt.rcParams.update({
        "text.usetex": True, "font.family": "serif", "font.size": 8,
        "text.latex.preamble": r"\usepackage{mathptmx}",  # Times, as in the paper
        "axes.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "legend.frameon": False, "savefig.bbox": "tight", "savefig.pad_inches": 0.01,
    })


# -- Figure 1 ---------------------------------------------------------------------------
def intervals_data() -> pd.DataFrame:
    data = datasets.load("nltcs")
    napsu = pd.read_csv(NAPSU_RESULTS)
    napsu = napsu[napsu["seed"] == NAPSU_SEED].reset_index(drop=True)
    edges = ast.literal_eval(napsu["edges"].iloc[0])
    sigma = float(np.sqrt(3 / (2 * cdp_rho(EPSILON, DELTA)) * (len(data.cardinalities) - 1)))
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        line = napsu.iloc[index]
        if ast.literal_eval(line["scope"]) != tuple(scope) or line["truth"] != data.count(scope, cell):
            raise ValueError(f"NAPSU-MQ results do not match target {index}.")
        table = np.zeros(tuple(data.cardinalities[v] for v in scope))
        table[tuple(cell)] = 1.0
        model = CountLP(data.cardinalities, edges, scope, table)
        counts = model.clique_counts(data.records)
        id_low, id_up = model.identified_interval_at(counts)
        b = model.A @ counts
        rng = np.random.default_rng(zlib.crc32(f"figure-intervals-nltcs-{index}".encode()))
        f, g, _, sd_g = fission(b + rng.normal(0.0, sigma, b.shape), sigma, TAU, rng)
        low, high = certify(shortest_optimal_direction(model, project_to_cone(model, f)), g, sd_g, ALPHA)
        rows.append({"target": index, "ways": len(scope), "measured": bool(line["measured"]),
                     "truth": int(line["truth"]), "id_low": id_low, "id_up": id_up,
                     "napsu_low": line["low"], "napsu_high": line["high"],
                     "certificate_low": low, "certificate_high": high})
    return pd.DataFrame(rows)


def plot_intervals(frame: pd.DataFrame, out: Path) -> None:
    frame = frame.sort_values(["measured", "ways", "target"], ascending=[False, True, True])
    number = frame.groupby(["measured", "ways"]).cumcount() + 1
    labels = np.where(frame["measured"], "measured pair",
                      frame["ways"].map({2: "pair", 3: "triple"}) + " " + number.astype(str))
    labels = np.where(frame["target"] == PLANNER_TARGET, labels + " (planner)", labels)
    rel = frame[[c for c in frame if c.endswith(("_low", "_up", "_high"))]].div(frame["truth"], axis=0)
    rows = -np.arange(len(frame))

    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 2.3), layout="constrained")
    ax.hlines(rows, rel["id_low"], rel["id_up"], color=GREY, lw=6, label="identified interval")
    ax.hlines(rows + 0.22, rel["certificate_low"], rel["certificate_high"], color="black", lw=1,
              label=r"certificate (\textsc{fission}-3)")
    ax.hlines(rows - 0.22, rel["napsu_low"], rel["napsu_high"], color=ACCENT, lw=2.2,
              label=r"NAPSU-MQ 95\% interval")
    ax.vlines(1.0, rows[-1] - 0.5, 0.55, color="black", lw=0.6, linestyles=(0, (3, 2)))
    ax.text(1.0, 0.65, "true count", ha="center", va="bottom", fontsize=7)
    ax.set_yticks(rows, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.8)
    ax.set_xticks([0, 0.5, 1, 1.5], ["0", "0.5", "1", "1.5"])
    ax.set_ylim(rows[-1] - 0.5, 0.9)
    ax.set_xlabel("count divided by the true count")
    fig.legend(loc="outside right center", handlelength=1.5, labelspacing=0.9)
    fig.savefig(out)
    plt.close(fig)


# -- Figure 2 ---------------------------------------------------------------------------
def width_count_data() -> pd.DataFrame:
    """Per target, the median over releases of the FISSION-3 width divided by the true count, and
    the number of releases in which the certificate is narrower than the count."""
    rows = []
    for name in DATASETS:
        cases, _ = unmeasured_cases(Path(f"results/coverage/{name}_eps1.csv"))
        for (target, scope), group in cases.groupby(["target", "scope"]):
            ratio = (group["FISSION-3:high"] - group["FISSION-3:low"]) / group["truth"]
            if not (group["truth"].gt(0) & ratio.gt(0) & np.isfinite(ratio)).all():
                raise ValueError(f"{name}: width/count requires positive counts and finite positive widths")
            rows.append({"dataset": name, "target": target, "ways": len(ast.literal_eval(scope)),
                         "scope": scope, "truth": group["truth"].iloc[0], "releases": len(group),
                         "width_count": ratio.median(), "narrower": int((ratio < 1).sum())})
    return pd.DataFrame(rows)


def plot_width_count(frame: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(TEXT_WIDTH, 1.35), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, label) in zip(axes, DATASETS.items()):
        ax.axvline(1, color="0.3", lw=0.7, ls=(0, (3, 2)), zorder=0)
        for row, ways, color, marker in [(1, 2, "black", "o"), (0, 3, ACCENT, "^")]:
            ratios = frame.loc[(frame["dataset"] == name) & (frame["ways"] == ways), "width_count"].sort_values()
            spread = np.linspace(-0.2, 0.2, len(ratios))  # keeps targets of similar width apart
            ax.plot(ratios, row + spread, ls="", marker=marker, ms=4, color=color, mfc="white", mew=0.9)
        ax.set_title(label, fontsize=8)
        ax.set(xscale="log", xlim=(3e-4, 1e4), ylim=(-0.5, 1.5), xticks=[1e-2, 1, 1e2])
        ax.set_yticks([1, 0], ["two-way", "three-way"])
        ax.tick_params(axis="y", length=0)
        ax.minorticks_off()
    fig.supxlabel("certified width / true count", fontsize=8)
    fig.savefig(out)
    plt.close(fig)


# -- Figure 3 ---------------------------------------------------------------------------
def ratios_with_intervals(data: pd.DataFrame, rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
    """Per method, median excess over median oracle excess, with a 95% bootstrap interval that
    resamples releases (the targets of one release share its noise; the methods share the draws)."""
    values = np.stack([excess(data, m).to_numpy() for m in ("ORACLE", *EPSILON_METHODS)])
    groups = [np.flatnonzero(data["run"].to_numpy() == run) for run in data["run"].unique()]
    draws = np.empty((BOOTSTRAP, len(EPSILON_METHODS)))
    for i in range(BOOTSTRAP):
        pick = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        oracle, *methods = np.median(values[:, pick], axis=1)
        draws[i] = np.array(methods) / oracle
    oracle, *methods = np.median(values, axis=1)
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {m: (methods[k] / oracle, low[k], high[k]) for k, m in enumerate(EPSILON_METHODS)}


def epsilon_data() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for name, label in DATASETS.items():
        cases = {eps: unmeasured_cases(Path(f"results/coverage/{name}_eps{tag}.csv"))[0]
                 for eps, tag in EPSILONS.items()}
        shares = [c.groupby("target").size() / c["run"].nunique() for c in cases.values()]
        stable = sorted(set.intersection(*[set(s.index[s >= STABLE]) for s in shares]))
        for eps, c in cases.items():
            kept = c[c["target"].isin(stable)]
            for method, (ratio, low, high) in ratios_with_intervals(kept, rng).items():
                rows.append({"dataset": label, "method": method, "epsilon": eps,
                             "targets": " ".join(map(str, stable)), "releases": kept["run"].nunique(),
                             "ratio": ratio, "low": low, "high": high})
    return pd.DataFrame(rows)


def plot_epsilon(frame: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(TEXT_WIDTH, 1.75), sharey=True, layout="constrained")
    styles = {"FISSION-3": (r"\textsc{fission}-3", "black", "o", "-", 0.95),
              "SHRINK-3": (r"\textsc{shrink}-3", ACCENT, "^", "--", 1.05)}  # offsets keep the bars apart
    limit = np.sqrt(1 + TAU ** -2)
    for ax, label in zip(axes, DATASETS.values()):
        ax.axhline(limit, color="0.3", lw=0.9, ls=":", zorder=0, label=r"$\sqrt{1+\tau^{-2}}$")
        for method, (name, color, marker, line, shift) in styles.items():
            group = frame[(frame["dataset"] == label) & (frame["method"] == method)]
            ax.errorbar(group["epsilon"] * shift, group["ratio"],
                        yerr=[group["ratio"] - group["low"], group["high"] - group["ratio"]],
                        color=color, lw=0.9, ls=line, marker=marker, ms=3.5, mfc="white", mew=0.8,
                        capsize=1.5, elinewidth=0.6, label=name)
        ax.set_title(label, fontsize=8)
        ax.set_xscale("log")
        ax.set_xticks(list(EPSILONS), [f"{e:g}" for e in EPSILONS])
        ax.minorticks_off()
        ax.set_xlim(0.2, 4.5)
    axes[0].set_ylim(0.95, None)
    axes[0].set_ylabel("excess / oracle excess")
    fig.supxlabel(r"privacy parameter $\varepsilon$", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, handlelength=2.4)
    fig.savefig(out)
    plt.close(fig)


FIGURES = {"intervals": (intervals_data, plot_intervals), "width_count": (width_count_data, plot_width_count),
           "epsilon": (epsilon_data, plot_epsilon)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("names", nargs="*", help=f"figures to make (default: all of {', '.join(FIGURES)})")
    args = parser.parse_args()
    unknown = set(args.names) - set(FIGURES)
    if unknown:
        parser.error(f"unknown figure(s): {', '.join(sorted(unknown))}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_style()
    for name in args.names or FIGURES:
        compute, plot = FIGURES[name]
        frame = compute()
        frame.to_csv(args.out_dir / f"{name}.csv", index=False)
        plot(frame, args.out_dir / f"{name}.pdf")
        print(f"{name}: {args.out_dir / name}.pdf")


if __name__ == "__main__":
    main()
