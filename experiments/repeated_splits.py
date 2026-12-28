"""How much a certificate depends on its random split, and what repeating the split costs.

FISSION-3, SHRINK-3 and COMBINED split the noisy counts with fresh noise W, so two analysts of one
release can report different intervals, and an analyst who draws many splits and keeps the
narrowest interval loses the guarantee. For the releases and unmeasured targets of coverage.py
(same seeds), this script computes the optimized certificate (SHRINK-3 under MST, FISSION-3 for
a tree chosen without the data) and COMBINED for several splits of the same noisy counts. It
prints, for each method,

- first:     coverage of the identified interval by the first split;
- narrowest: coverage by the narrowest interval of all splits;
- change:    the difference between two splits, summed over the two ends and divided by the
             width of the interval of the first: median and 90th percentile over cases.

The standard errors are clustered by release.

Usage: PYTHONPATH=src python experiments/repeated_splits.py OUT.csv DATASET {mst,tree} [RELEASES] [SPLITS] [WORKERS]
"""
from __future__ import annotations

import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from coverage import ALPHA, DELTA, MAX_CELLS, TREES, frechet, split_direction
from table import clustered_se

from unmeasured_counts import datasets
from unmeasured_counts.certificates import certify, fission, intersect
from unmeasured_counts.junction_tree import CountLP, prune_scopes
from unmeasured_counts.releases import random_tree, run_mst, run_tree

EPSILON, TAU = 1.0, 3.0


def one_release(task: tuple[str, str, int, int]) -> list[dict]:
    dataset, mechanism, run, repeats = task
    warnings.filterwarnings("ignore")
    data = datasets.load(dataset)
    seed = zlib.crc32(f"{mechanism}-coverage-{dataset}-{EPSILON}-{run}".encode())
    rng = np.random.default_rng(seed)
    if mechanism == "tree":
        tree = random_tree(len(data.cardinalities), np.random.default_rng(run % TREES))
        release = run_tree(data.records, data.cardinalities, tree, EPSILON, DELTA, rng)
    else:
        release = run_mst(data.records, data.cardinalities, EPSILON, DELTA, rng)
    comp, sigma, edges = release.compression, release.twoway_stddev, list(release.edges)
    cards, records = comp.cardinalities, comp.records(data.records)
    oneway = [np.bincount(m, weights=noisy, minlength=q)
              for m, noisy, q in zip(comp.maps, release.oneway, cards)] if mechanism == "mst" else []
    fresh = np.random.default_rng([seed, repeats])  # splits that coverage.py did not use
    splits = [fission(release.twoway_vector, sigma, TAU, fresh) for _ in range(repeats)]
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        if any(set(scope) <= set(e) for e in edges) or any(comp.merged(v, value) for v, value in zip(scope, cell)):
            continue
        table = np.zeros(tuple(cards[v] for v in scope))
        table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
        subtree = CountLP(cards, [edges[i] for i in prune_scopes(edges, scope)], scope, table)
        if subtree.N > MAX_CELLS:
            continue
        id_low, id_up = subtree.identified_interval_at(subtree.clique_counts(records))
        model = CountLP(cards, edges, scope, table)
        simple = frechet(release, data.cardinalities, scope, cell, ALPHA / 2)
        for k, split in enumerate(splits):
            _, g, _, sd_g = split
            direction = split_direction(model, sigma, oneway, split)
            optimized = certify(direction, g, sd_g, ALPHA)
            combined = intersect(certify(direction, g, sd_g, ALPHA / 2), simple)
            rows.append({"run": run, "target": index, "split": k, "id_low": id_low, "id_up": id_up,
                         "OPTIMIZED:low": optimized[0], "OPTIMIZED:high": optimized[1],
                         "COMBINED:low": combined[0], "COMBINED:high": combined[1]})
    return rows


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    lines = []
    for method in ("OPTIMIZED", "COMBINED"):
        low, high = (data.pivot(index=["run", "target"], columns="split", values=f"{method}:{end}")
                     for end in ("low", "high"))
        ends = data[data["split"] == 0].set_index(["run", "target"])
        covered = low.le(ends["id_low"] + 1e-6, axis=0) & high.ge(ends["id_up"] - 1e-6, axis=0)
        width = high - low
        narrowest = pd.Series(covered.to_numpy()[np.arange(len(width)), width.to_numpy().argmin(axis=1)], covered.index)
        change = ((high[0] - high[1]).abs() + (low[0] - low[1]).abs()) / width[0]
        run = covered.index.to_frame()["run"]
        lines.append({"method": method, "cases": len(ends), "first": covered[0].mean(),
                      "first_se": clustered_se(covered[0], run), "narrowest": narrowest.mean(),
                      "narrowest_se": clustered_se(narrowest, run),
                      "change": change.median(), "change_p90": change.quantile(0.9)})
    return pd.DataFrame(lines).set_index("method")


def main() -> None:
    out, dataset, mechanism = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    releases, repeats, workers = (int(value) for value in (sys.argv[4:] + ["40", "20", "5"][len(sys.argv) - 4:]))
    with ProcessPoolExecutor(workers, max_tasks_per_child=1) as pool:
        parts = pool.map(one_release, [(dataset, mechanism, run, repeats) for run in range(releases)])
        data = pd.DataFrame([row for part in parts for row in part])
    out.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(out, index=False)
    print(summarize(data).round(3).to_string())


if __name__ == "__main__":
    main()
