"""Where the FISSION-3 excess comes from: the gap and noise terms of Theorem 3.

The upper end of a direction w certified on data with noise sd s is w'y + z s ||w||; its
expected excess over U(b) is the gap w'b - U(b) plus the noise term z s ||w||. The oracle
direction is optimal at the true marginals b (gap 0); a fission direction is optimal at
the reference, and its gap at b is positive when the reference falls in another cell
(Theorem 3). For each unmeasured target of each release this records both terms for the
upper ends of the oracle and FISSION-3, the norm ratio, and how many released cells
around the target are zero or below 2 sigma in the data (cells near the boundary of the
cone, where the reference can fall into another cell).

Releases are those of experiments/coverage.py (same seeds), so the directions are the
ones behind Table 1.

Usage: PYTHONPATH=src python experiments/fission_gap.py OUT.csv DATASET EPSILON RUNS
"""
from __future__ import annotations

import sys
import warnings
import zlib

import numpy as np
import pandas as pd
from scipy.stats import norm

from private_structural_identification import datasets
from private_structural_identification.certificates import (
    fission,
    project_to_cone,
    shortest_optimal_direction,
)
from private_structural_identification.junction_tree import CountLP, prune_scopes
from private_structural_identification.releases import run_mst

ALPHA, DELTA, TAUS, TAU = 0.05, 1e-9, (2.0, 3.0), 3.0  # TAUS: the splits drawn in coverage.py


def one_release(dataset: str, epsilon: float, run: int) -> list[dict]:
    data = datasets.load(dataset)
    rng = np.random.default_rng(zlib.crc32(f"mst-coverage-{dataset}-{epsilon}-{run}".encode()))
    release = run_mst(data.records, data.cardinalities, epsilon, DELTA, rng)
    comp, sigma, edges = release.compression, release.twoway_stddev, list(release.edges)
    cards, records = comp.cardinalities, comp.records(data.records)
    starts = np.cumsum([0] + [cards[a] * cards[b] for a, b in edges])
    splits = {tau: fission(release.twoway_vector, sigma, tau, rng) for tau in TAUS}
    f, _, _, sd_g = splits[TAU]
    z = norm.isf(ALPHA / 2)
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        if any(set(scope) <= set(e) for e in edges) or any(comp.merged(v, value) for v, value in zip(scope, cell)):
            continue
        table = np.zeros(tuple(cards[v] for v in scope))
        table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
        kept = prune_scopes(edges, scope)
        model = CountLP(cards, [edges[i] for i in kept], scope, table)
        take = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in kept])
        counts = model.clique_counts(records)
        b = model.A @ counts
        low, up = model.identified_interval_at(counts)
        oracle = shortest_optimal_direction(model, counts, interval=(low, up)).upper
        direction = shortest_optimal_direction(model, project_to_cone(model, f[take])).upper
        rows.append({"dataset": dataset, "epsilon": epsilon, "run": run, "target": index,
                     "released_cells": model.k, "cells_zero": int((b == 0).sum()),
                     "cells_below_2sigma": int(((b > 0) & (b < 2 * sigma)).sum()),
                     "oracle_noise": z * sigma * np.linalg.norm(oracle),
                     "fission_gap": float(direction @ b - up),
                     "fission_noise": z * sd_g * np.linalg.norm(direction),
                     "norm_ratio": np.linalg.norm(direction) / np.linalg.norm(oracle)})
    return rows


def main() -> None:
    out, dataset, epsilon, runs = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    warnings.filterwarnings("ignore")
    rows = []
    for run in range(runs):
        rows += one_release(dataset, epsilon, run)
        print(f"done {run + 1}/{runs}", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out, index=False)
    excess = data["fission_gap"] + data["fission_noise"]
    print(f"{dataset}: {len(data)} target-releases; gap share of FISSION-3 upper-end excess "
          f"{data['fission_gap'].sum() / excess.sum():.2f}; median norm ratio {data['norm_ratio'].median():.3f}; "
          f"median share of released cells zero or below 2 sigma "
          f"{((data['cells_zero'] + data['cells_below_2sigma']) / data['released_cells']).median():.2f}")


if __name__ == "__main__":
    main()
