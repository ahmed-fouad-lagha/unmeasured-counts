"""Which cases of Table 1 lie on the boundary of the marginal cone, and the excess ratios
on each side.

Theorems 2 and 3 assume that the true released marginals b lie in the interior of the
cone of achievable marginals. A released cell with count zero puts b on its boundary.
For every unmeasured target of every release of experiments/coverage.py (same seeds, so
the same tree and compression), this records how many of the released cells that
constrain the target are zero in the data, then reports the excess ratios of Table 1
separately for interior cases (no zero cell) and boundary cases.

Usage: PYTHONPATH=src python experiments/boundary.py OUT.csv COVERAGE.csv DATASET EPSILON [WORKERS]
The coverage file supplies the runs and the intervals; `cells` is compared with it as a
check that the releases are reproduced.
"""
from __future__ import annotations

import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification import datasets
from private_structural_identification.junction_tree import CountLP, prune_scopes
from private_structural_identification.releases import run_mst

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import METHODS, excess, unmeasured_cases  # noqa: E402

DELTA = 1e-9


def one_release(task: tuple[str, float, int]) -> list[dict]:
    dataset, epsilon, run = task
    warnings.filterwarnings("ignore")
    data = datasets.load(dataset)
    rng = np.random.default_rng(zlib.crc32(f"mst-coverage-{dataset}-{epsilon}-{run}".encode()))
    release = run_mst(data.records, data.cardinalities, epsilon, DELTA, rng)
    comp, edges = release.compression, list(release.edges)
    cards, records = comp.cardinalities, comp.records(data.records)
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        if any(set(scope) <= set(e) for e in edges) or any(comp.merged(v, value) for v, value in zip(scope, cell)):
            continue
        table = np.zeros(tuple(cards[v] for v in scope))
        table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
        model = CountLP(cards, [edges[i] for i in prune_scopes(edges, scope)], scope, table)
        b = model.A @ model.clique_counts(records)
        rows.append({"run": run, "target": index, "cells": model.N,
                     "released_cells": model.k, "cells_zero": int((b == 0).sum())})
    return rows


def ratios(data: pd.DataFrame) -> dict[str, float]:
    oracle = float(np.median(excess(data, "ORACLE")))
    return {m: float(np.median(excess(data, m))) / oracle for m in METHODS}


def main() -> None:
    out, coverage, dataset, epsilon = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    cases, _ = unmeasured_cases(coverage)
    runs = sorted(cases["run"].unique())
    # Each MST release compiles new Private-PGM programs that its process keeps (over
    # 1 GB on Adult), so every release gets a fresh process.
    rows = []
    for start in range(0, len(runs), workers):
        with ProcessPoolExecutor(workers) as pool:
            tasks = [(dataset, epsilon, int(r)) for r in runs[start:start + workers]]
            rows += [row for part in pool.map(one_release, tasks) for row in part]
        print(f"done {min(start + workers, len(runs))}/{len(runs)}", flush=True)
    flags = pd.DataFrame(rows)
    flags.to_csv(out, index=False)
    merged = cases.merge(flags, on=["run", "target"], suffixes=("", "_regenerated"), validate="one_to_one")
    mismatch = int((merged["cells"] != merged["cells_regenerated"]).sum())
    boundary = merged["cells_zero"] > 0
    print(f"{dataset}: {len(merged)} of {len(cases)} cases matched, {mismatch} with a different "
          f"release; boundary share {boundary.mean():.2f}")
    for name, part in (("interior", merged[~boundary]), ("boundary", merged[boundary])):
        if len(part):
            text = ", ".join(f"{m} {r:.2f}" for m, r in ratios(part).items())
            print(f"  {name} ({len(part)}): {text}")


if __name__ == "__main__":
    main()
