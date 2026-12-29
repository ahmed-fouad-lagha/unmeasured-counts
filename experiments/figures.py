"""Figures of the paper, computed from the committed results.

For each figure, the values it plots are written to OUT_DIR/NAME.csv and the figure to
OUT_DIR/NAME.pdf, typeset with LaTeX at the size it is printed.

- two_groups  Figure 1. The example of the introduction: two groups of ten people with the
              same two tables, in which five people or nobody need help with all three tasks.
- intervals  Figure 2. One MST release of NLTCS (epsilon = 1): for each of the ten
             targets, the identified interval of the released tree, NAPSU-MQ's 95%
             interval from that release (results/napsu_mq/nltcs_eps1.csv, seed 0), and
             COMBINED from a Gaussian release of the same tree at MST's
             two-way noise scale. Values are divided by the true count.
- width_count  Figure 3. COMBINED width divided by the true count at epsilon 1: the
               median of each target over the releases that leave it unmeasured, by dataset
               and target order.
- epsilon    Figure 4. Median excess width of FISSION-3 and SHRINK-3 relative to the
             oracle's reference excess, as in the MST table, at epsilon 0.3, 1 and 3 (results/coverage), on the
             targets that are unmeasured in at least 90% of releases at every epsilon. Error
             bars: 95% bootstrap intervals, resampling releases and targets.
- designs    Figure 5. The planner's question under each design (results/analyst_example): medians
             over the releases of the identified interval, COMBINED, and the 95% binomial interval
             around the synthetic count, as in the table of the planner's question.

Usage: PYTHONPATH=src python experiments/figures.py OUT_DIR [NAME ...]
"""
from __future__ import annotations

import argparse
import ast
import zlib
from pathlib import Path

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
from table import median_intervals, relative_excess, unmeasured_cases

from unmeasured_counts import datasets
from unmeasured_counts.certificates import (
    certify,
    fission,
    frechet_interval,
    intersect,
    project_to_cone,
    shortest_optimal_direction,
)
from unmeasured_counts.junction_tree import CountLP
from unmeasured_counts.releases import cdp_rho

matplotlib.use("pdf")
import matplotlib.pyplot as plt

TEXT_WIDTH = 5.15  # inches, the text width of the Springer class
EPSILON, DELTA, ALPHA, TAU = 1.0, 1e-9, 0.05, 3.0
NAPSU_RESULTS, NAPSU_SEED = Path("results/napsu_mq/nltcs_eps1.csv"), 0
PLANNER_RESULTS = Path("results/analyst_example/nltcs.csv")
EPSILONS = {0.3: "0p3", 1.0: "1", 3.0: "3"}
EPSILON_METHODS = ("FISSION-3", "SHRINK-3")
PLANNER_TARGET = 7  # bathing, cooking and taking medicine: the question of analyst_example.py
DATASETS = {"titanic": "Titanic", "nltcs": "NLTCS", "adult": "Adult", "fire": "Fire", "msnbc": "MSNBC"}
STABLE = 0.9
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
def two_groups_data() -> pd.DataFrame:
    people = np.arange(1, 11)  # all of them need help with cooking
    groups = [pd.DataFrame({"group": group, "person": people, "cooking": True, "bathing": people <= 5,
                            "medicine": medicine})
              for group, medicine in (("A", people <= 5), ("B", people > 5))]
    frame = pd.concat(groups, ignore_index=True)
    tables = frame.groupby("group")[["cooking", "bathing", "medicine"]].sum()
    if not (tables.loc["A"] == tables.loc["B"]).all():
        raise ValueError("The two groups must have the same tables.")
    return frame


def plot_two_groups(frame: pd.DataFrame, out: Path) -> None:
    tasks = ["cooking", "bathing", "medicine"]
    fig, axes = plt.subplots(1, 2, figsize=(TEXT_WIDTH, 1.25), layout="constrained")
    for ax, (group, people) in zip(axes, frame.groupby("group")):
        every_task = people[tasks].all(axis=1)
        for row, task in enumerate(tasks):
            for person, needs, triple in zip(people["person"], people[task], every_task):
                color = (ACCENT if triple else "0.55") if needs else "white"
                ax.add_patch(plt.Rectangle((person - 0.42, -row - 0.40), 0.84, 0.80, facecolor=color,
                                           edgecolor="0.55", lw=0.5))
            ax.text(11.1, -row, str(people[task].sum()), ha="center", va="center")
        count = every_task.sum()
        ax.set_title(f"Group {group}", fontsize=8)
        ax.text(5.5, -2.95, f"all three: {f'{count} people' if count else 'nobody'}", ha="center", va="center")
        ax.text(11.1, 0.95, "total", ha="center", va="center", fontsize=7)
        ax.set_xlim(0.4, 11.8)
        ax.set_ylim(-3.3, 1.2)
        ax.set_yticks([0, -1, -2], tasks)
        ax.set_xticks([])
        ax.tick_params(axis="y", length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[1].set_yticklabels([])
    fig.savefig(out)
    plt.close(fig)


# -- Figure 2 ---------------------------------------------------------------------------
def intervals_data() -> pd.DataFrame:
    data = datasets.load("nltcs")
    napsu = pd.read_csv(NAPSU_RESULTS)
    napsu = napsu[napsu["seed"] == NAPSU_SEED].reset_index(drop=True)
    edges = ast.literal_eval(napsu["edges"].iloc[0])
    sigma = float(np.sqrt(3 / (2 * cdp_rho(EPSILON, DELTA)) * (len(data.cardinalities) - 1)))
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data, 10)):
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
        y = b + rng.normal(0.0, sigma, b.shape)
        f, g, _, sd_g = fission(y, sigma, TAU, rng)
        low, high = intersect(
            certify(shortest_optimal_direction(model, project_to_cone(model, f)), g, sd_g, ALPHA / 2),
            frechet_interval(edges, data.cardinalities, scope, cell, y, sigma, ALPHA / 2))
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
              label=r"certificate (\textsc{combined})")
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


# -- Figure 3 ---------------------------------------------------------------------------
def width_count_data() -> pd.DataFrame:
    """Per target, the median over releases of the COMBINED width divided by the true count, and
    the number of releases in which the certificate is narrower than the count. A certificate whose
    ends cross is empty and has width 0."""
    rows = []
    for name in DATASETS:
        cases, _ = unmeasured_cases(Path(f"results/coverage/{name}_eps1.csv"))
        for (target, scope), group in cases.groupby(["target", "scope"]):
            ratio = (group["COMBINED:high"] - group["COMBINED:low"]).clip(lower=0) / group["truth"]
            if not (group["truth"].gt(0) & np.isfinite(ratio)).all():
                raise ValueError(f"{name}: width/count requires positive counts and finite widths")
            rows.append({"dataset": name, "target": target, "ways": len(ast.literal_eval(scope)),
                         "scope": scope, "truth": group["truth"].iloc[0], "releases": len(group),
                         "width_count": ratio.median(), "narrower": int((ratio < 1).sum())})
    return pd.DataFrame(rows)


def plot_width_count(frame: pd.DataFrame, out: Path) -> None:
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(TEXT_WIDTH, 1.75), sharex=True, sharey=True,
                             layout="constrained")
    for ax, (name, label) in zip(axes, DATASETS.items()):
        ax.axvline(1, color="0.3", lw=0.7, ls=(0, (3, 2)), zorder=0)
        for row, ways, color, marker in [(1, 2, "black", "o"), (0, 3, ACCENT, "^")]:
            ratios = frame.loc[(frame["dataset"] == name) & (frame["ways"] == ways), "width_count"].sort_values()
            spread = np.linspace(-0.35, 0.35, len(ratios))  # keeps targets of similar width apart
            ax.plot(ratios, row + spread, ls="", marker=marker, ms=2.8, color=color, mfc="white", mew=0.6)
        ax.set_title(label, fontsize=8)
        ax.set(xscale="log", xlim=(3e-4, 1e4), ylim=(-0.5, 1.5), xticks=[1e-2, 1, 1e2])
        ax.set_yticks([1, 0], ["two-way", "three-way"])
        ax.tick_params(axis="y", length=0)
        ax.minorticks_off()
    fig.supxlabel("certified width / true count", fontsize=8)
    fig.savefig(out)
    plt.close(fig)


# -- Figure 4 ---------------------------------------------------------------------------
def ratios_with_intervals(data: pd.DataFrame, rng: np.random.Generator) -> dict[str, tuple[float, float, float]]:
    """Per method, the median ratio of the main table with its 95% interval."""
    ratios = pd.DataFrame({m: relative_excess(data, m) for m in EPSILON_METHODS})
    ends = median_intervals(ratios, data, rng)
    return {m: (ratios[m].median(), *ends[k]) for k, m in enumerate(EPSILON_METHODS)}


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
    axes[0].yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.5))
    axes[0].set_ylabel("excess / oracle excess")
    fig.supxlabel(r"privacy parameter $\varepsilon$", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, handlelength=2.4)
    fig.savefig(out)
    plt.close(fig)


# -- Figure 5 ---------------------------------------------------------------------------
def designs_data() -> pd.DataFrame:
    data = pd.read_csv(PLANNER_RESULTS)
    random = data["design"].str.startswith("tree ")
    group = data["design"].map({"mst": "MST", "star": "tree for the question", "question": "tree and three-way table"})
    group = group.mask(random & (data["question_pairs"] == 2), "tenth random tree")
    group = group.mask(random & (data["question_pairs"] < 2), "nine random trees")
    columns = ["truth", "id_low", "id_up", "COMBINED:low", "COMBINED:high", "synthetic", "synthetic:low", "synthetic:high"]
    frame = data.groupby(group)[columns].median()
    frame.insert(0, "releases", group.value_counts())
    order = ["nine random trees", "tenth random tree", "MST", "tree for the question", "tree and three-way table"]
    return frame.loc[order].rename_axis("design").reset_index()


def plot_designs(frame: pd.DataFrame, out: Path) -> None:
    rows = -np.arange(len(frame))
    fig, ax = plt.subplots(figsize=(TEXT_WIDTH, 1.6), layout="constrained")
    ax.hlines(rows, frame["id_low"], frame["id_up"], color=GREY, lw=7, label="identified interval")
    ax.hlines(rows + 0.2, frame["COMBINED:low"], frame["COMBINED:high"], color="black", lw=1.2,
              label=r"certificate (\textsc{combined})")
    ax.hlines(rows - 0.2, frame["synthetic:low"], frame["synthetic:high"], color=ACCENT, lw=2.4,
              label=r"synthetic data, 95\% interval")
    truth = frame["truth"].iloc[0]
    ax.vlines(truth, rows[-1] - 0.5, 0.55, color="black", lw=0.6, linestyles=(0, (3, 2)))
    ax.text(truth, 0.65, "true count", ha="center", va="bottom", fontsize=7)
    ax.set_yticks(rows, frame["design"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 4700)
    ax.xaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("{x:,.0f}"))
    ax.set_ylim(rows[-1] - 0.5, 0.9)
    ax.set_xlabel("records that match the question")
    fig.legend(loc="outside right center", handlelength=1.5, labelspacing=0.9)
    fig.savefig(out)
    plt.close(fig)


FIGURES = {"two_groups": (two_groups_data, plot_two_groups), "intervals": (intervals_data, plot_intervals),
           "width_count": (width_count_data, plot_width_count), "epsilon": (epsilon_data, plot_epsilon),
           "designs": (designs_data, plot_designs)}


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
