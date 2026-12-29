"""What it costs to allow questions that are chosen after the release has been seen.

An interval holds for one question fixed in advance. If every question of a family gets the level
ALPHA divided by the size of the family, all intervals of the family hold together with probability
1 - ALPHA, so the analyst may look first and ask later. The family here is every cell of every set of
at most ATTRIBUTES attributes. For the first releases of coverage.py (same seeds, so the same noisy
counts and splits) this script computes COMBINED at both levels for the fifty targets and checks the
single-question interval of the unmeasured targets against the saved one.

``summary`` prints the size of the family, the multiplier of the optimized certificate, and by release
type and kind of target the median ratio of the two widths and how often each interval is narrower
than the true count, over the targets that no table contains and those that one does.

Every worker keeps to one core, because the threads of JAX would otherwise compete for all of them. Each
finished release is saved in OUT.csv and skipped on a restart.

Usage: PYTHONPATH=src python experiments/question_family.py OUT.csv [RELEASES] [WORKERS]
       PYTHONPATH=src python experiments/question_family.py summary OUT.csv
"""
from __future__ import annotations

import multiprocessing
import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from math import prod
from pathlib import Path

import numpy as np
import pandas as pd
from coverage import ALPHA, DELTA, TAUS, TREES
from scipy.stats import norm

from unmeasured_counts import datasets
from unmeasured_counts.certificates import fission
from unmeasured_counts.interval import MAX_CELLS, TAU, combined, measured, merged_cell, split_direction
from unmeasured_counts.junction_tree import CountLP, junction_tree_cells, prune_scopes
from unmeasured_counts.releases import random_tree, run_mst, run_tree

EPSILON, ATTRIBUTES = 1.0, 3
DATASETS = ("titanic", "nltcs", "adult", "fire", "msnbc")
SAVED = {"tree": "tree_release", "mst": "coverage"}
RESULTS = Path(__file__).resolve().parent.parent / "results"


def family_size(cardinalities) -> int:
    """The number of cells of all sets of at most ATTRIBUTES attributes."""
    return sum(prod(cards) for k in range(1, ATTRIBUTES + 1) for cards in combinations(cardinalities, k))


def keep_to_one_core(cores) -> None:
    os.sched_setaffinity(0, {cores.get()})


def one_release(task: tuple[str, str, int]) -> list[dict]:
    dataset, mechanism, run = task
    warnings.filterwarnings("ignore")
    data = datasets.load(dataset)
    rng = np.random.default_rng(zlib.crc32(f"{mechanism}-coverage-{dataset}-{EPSILON}-{run}".encode()))
    if mechanism == "tree":
        tree = random_tree(len(data.cardinalities), np.random.default_rng(run % TREES))
        release = run_tree(data.records, data.cardinalities, tree, EPSILON, DELTA, rng)
    else:
        release = run_mst(data.records, data.cardinalities, EPSILON, DELTA, rng)
    split = {tau: fission(release.twoway_vector, release.twoway_stddev, tau, rng) for tau in TAUS}[TAU]
    comp, edges = release.compression, release.edges
    levels = {"one": ALPHA, "family": ALPHA / family_size(data.cardinalities)}
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        if any(comp.merged(v, value) for v, value in zip(scope, cell)):
            continue
        inside, direction = measured(release, scope), None
        if not inside:
            kept = [edges[i] for i in prune_scopes(edges, scope)]
            if junction_tree_cells(kept, scope, comp.cardinalities) > MAX_CELLS:
                continue
            table = np.zeros(tuple(comp.cardinalities[v] for v in scope))
            table[merged_cell(release, scope, cell)] = 1.0
            direction = split_direction(release, CountLP(comp.cardinalities, edges, scope, table), split)
        row = {"dataset": dataset, "mechanism": mechanism, "run": run, "target": index, "measured": inside,
               "truth": data.count(scope, cell)}
        for name, alpha in levels.items():
            row[f"{name}:low"], row[f"{name}:high"] = combined(release, scope, cell, direction, split, alpha)
        rows.append(row)
    return rows


def compare_with_saved(data: pd.DataFrame) -> None:
    for (dataset, mechanism), cases in data[~data["measured"]].groupby(["dataset", "mechanism"]):
        saved = pd.read_csv(RESULTS / SAVED[mechanism] / f"{dataset}_eps1.csv")
        both = cases.merge(saved, on=["run", "target"], how="left", suffixes=("", "_saved"))
        gap = max((both[f"one:{end}"] - both[f"COMBINED:{end}"]).abs().max(skipna=False) for end in ("low", "high"))
        print(f"{dataset} {mechanism}: {len(both)} unmeasured cases, largest difference from the saved interval {gap:.2g}")


def summary(path: Path) -> None:
    data = pd.read_csv(path)
    for dataset in DATASETS:
        size = family_size(datasets.load(dataset).cardinalities)
        print(f"{dataset}: {size:,} questions, multiplier {norm.isf(ALPHA / 4):.2f} for one question "
              f"and {norm.isf(ALPHA / size / 4):.2f} for the family")
    width = {name: data[f"{name}:high"] - data[f"{name}:low"] for name in ("one", "family")}
    data = data.assign(ratio=width["family"] / width["one"], covered=(data["family:low"] <= data["truth"])
                       & (data["truth"] <= data["family:high"]),
                       **{f"{name} below count": w < data["truth"] for name, w in width.items()})
    table = data.groupby(["mechanism", "measured", "dataset"]).agg(
        cases=("ratio", "size"), ratio=("ratio", "median"), ratio_p90=("ratio", lambda r: r.quantile(0.9)),
        covered=("covered", "mean"), one=("one below count", "mean"), family=("family below count", "mean"))
    print(table.round(3).to_string())


def main() -> None:
    if sys.argv[1] == "summary":
        summary(Path(sys.argv[2]))
        return
    out = Path(sys.argv[1])
    releases = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    keys = ["dataset", "mechanism", "run"]
    data = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=keys)
    done = set(data[keys].itertuples(index=False, name=None))
    tasks = [(name, mechanism, run) for name in reversed(DATASETS) for mechanism in SAVED for run in range(releases)]
    out.parent.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    cores = context.Queue()
    for core in sorted(os.sched_getaffinity(0))[:workers]:
        cores.put(core)
    with ProcessPoolExecutor(workers, mp_context=context, initializer=keep_to_one_core, initargs=(cores,)) as pool:
        for future in as_completed([pool.submit(one_release, task) for task in tasks if task not in done]):
            rows = pd.DataFrame(future.result())
            data = pd.concat([data, rows], ignore_index=True) if len(data) else rows
            data.sort_values([*keys, "target"]).to_csv(out, index=False)
            print("done", *data[keys].iloc[-1], flush=True)
    data = pd.read_csv(out)
    compare_with_saved(data)
    summary(out)


if __name__ == "__main__":
    main()
