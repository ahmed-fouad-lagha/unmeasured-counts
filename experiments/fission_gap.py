"""Where the FISSION-3 excess comes from: the gap and noise terms of Theorem 3.

The upper end of a direction w certified on data with noise sd s is w'y + z s ||w||; its
expected excess over U(b) is the gap w'b - U(b) plus the noise term z s ||w||. The oracle
direction is optimal at the true marginals b (gap 0); a fission direction is optimal at
the reference, and its gap at b is positive when the reference falls in another region
(Theorem 3). For each unmeasured target of each release this records both terms for the
upper ends of the oracle and FISSION-3, the norm ratio, and how many released cells
around the target are zero or below 2 sigma in the data (cells near the boundary of the
cone, where the reference can fall into another region). ``modulus`` is the lower bound of
Theorem 2 on the median excess of any upper end valid at level alpha/2, at the release's noise
level; it equals the oracle's noise term when the noise is small enough.

Releases are those of experiments/coverage.py (same seeds), so the directions are the
ones behind Table 4.

With DRAWS, instead evaluate Theorem 3 at the true marginals of each case, relative to the
oracle's noise term: ``bound`` is its right-hand side, computed exactly from the regions of U
when one clique covers the target and at most ENUMERATED_CELLS cells (NLTCS targets two edges
apart; otherwise empty), and over DRAWS new references ``wrong`` counts the directions that
differ from the oracle's and ``mean_excess`` averages the expected excess.

Usage: PYTHONPATH=src python experiments/fission_gap.py OUT.csv DATASET EPSILON RUNS [WORKERS [DRAWS]]
"""
from __future__ import annotations

import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from coverage import MAX_CELLS
from scipy.spatial import ConvexHull
from scipy.stats import norm

from unmeasured_counts import datasets
from unmeasured_counts.certificates import (
    endpoint_modulus,
    fission,
    project_to_cone,
    shortest_optimal_direction,
)
from unmeasured_counts.junction_tree import CountLP, prune_scopes
from unmeasured_counts.releases import run_mst

ALPHA, DELTA, TAUS, TAU = 0.05, 1e-9, (2.0, 3.0), 3.0  # TAUS: the splits drawn in coverage.py

ENUMERATED_CELLS = 8  # largest junction tree for which the bound of Theorem 3 is enumerated


def theorem3_bound(model: CountLP, b: np.ndarray, up: float, sigma: float) -> float:
    """Right-hand side of Theorem 3 over z sigma kappa*, by enumeration.

    On the slice of tables with total 1, U is the concave envelope of the points
    (A x, c(x)), x a cell of the domain, so the upper facets of their convex hull are the
    vertices v of the dual polyhedron. The region of b is the cone over the A x at which its
    vertex is tight, and its facets give the distances delta_j. G and K are bounded with
    ||w|| <= max ||v||, which holds for every direction fission can select."""
    a, c = model.A.toarray().T, model.c
    left, values, _ = np.linalg.svd(a.T, full_matrices=False)
    basis = left[:, values > 1e-9]  # of the range of A
    a, b = a @ basis, basis.T @ b
    total = np.linalg.lstsq(a, np.ones(len(a)), rcond=None)[0]  # total . (A x) = 1
    origin, frame = total / (total @ total), np.linalg.svd(total[None])[2][1:].T
    points = (a - origin) @ frame

    def linear(normal, offset):  # the linear function equal to normal . y + offset on the slice
        w = frame @ normal
        return w + total * (offset - w @ origin)

    def facets(array):
        return np.unique(np.round(ConvexHull(array).equations, 7), axis=0)

    vertices = np.array([linear(-h[:-2] / h[-2], -h[-1] / h[-2])
                         for h in facets(np.c_[points, c]) if h[-2] > 1e-9])
    values = vertices @ b
    best = vertices[values.argmin()]
    if (vertices @ a.T < c - 1e-6).any() or abs(values.min() - up) > 1e-6 * max(1.0, b @ total):
        raise RuntimeError("The enumerated vertices do not reproduce U(b)")
    tight = np.abs(a @ best - c) < 1e-6
    normals = np.array([linear(-h[:-1], -h[-1]) for h in facets(points[tight])])
    delta = normals @ b / np.linalg.norm(normals, axis=1)
    if (delta <= 0).any():
        raise RuntimeError("b is not in the interior of its region")
    z, sd_f, sd_g = norm.isf(ALPHA / 2), sigma * np.sqrt(1 + TAU ** 2), sigma * np.sqrt(1 + TAU ** -2)
    kappa, largest = np.linalg.norm(best), np.linalg.norm(vertices, axis=1).max()
    penalty = largest * np.linalg.norm(b) - up + z * sd_g * (largest - kappa)
    return float((z * sd_g * kappa + norm.sf(delta / sd_f).sum() * penalty) / (z * sigma * kappa))


def theorem3_row(model: CountLP, b: np.ndarray, up: float, sigma: float, oracle: np.ndarray,
                 rng: np.random.Generator, draws: int) -> dict:
    z, sd_f, sd_g = norm.isf(ALPHA / 2), sigma * np.sqrt(1 + TAU ** 2), sigma * np.sqrt(1 + TAU ** -2)
    excess, wrong = [], 0
    for _ in range(draws):
        reference = project_to_cone(model, b + sd_f * rng.standard_normal(len(b)))
        w = shortest_optimal_direction(model, reference).upper
        wrong += bool(np.abs(w - oracle).max() > 1e-3)
        excess.append(w @ b - up + z * sd_g * np.linalg.norm(w))
    exact = len(model.cliques) == 1 and model.N <= ENUMERATED_CELLS
    return {"edges": len(model.scopes), "bound": theorem3_bound(model, b, up, sigma) if exact else np.nan,
            "draws": draws, "wrong": wrong,
            "mean_excess": np.mean(excess) / (z * sigma * np.linalg.norm(oracle))}


def one_release(task: tuple[str, float, int, int]) -> list[dict]:
    dataset, epsilon, run, draws = task
    warnings.filterwarnings("ignore")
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
        subtree = CountLP(cards, [edges[i] for i in kept], scope, table)
        if subtree.N > MAX_CELLS:
            continue
        # Theorem 3 is enumerated on the subtree that connects the target; the rest uses every pair.
        model = subtree if draws else CountLP(cards, edges, scope, table)
        near = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in kept])
        counts = model.clique_counts(records)
        b = model.A @ counts
        low, up = model.identified_interval_at(counts)
        oracle = shortest_optimal_direction(model, counts, interval=(low, up)).upper
        if draws:
            rows.append({"dataset": dataset, "epsilon": epsilon, "run": run, "target": index,
                         **theorem3_row(model, b, up, sigma, oracle, np.random.default_rng([run, index]), draws)})
            continue
        direction = shortest_optimal_direction(model, project_to_cone(model, f)).upper
        around = b[near]  # released cells that constrain the target
        rows.append({"dataset": dataset, "epsilon": epsilon, "run": run, "target": index,
                     "released_cells": len(near), "cells_zero": int((around == 0).sum()),
                     "cells_below_2sigma": int(((around > 0) & (around < 2 * sigma)).sum()),
                     "oracle_noise": z * sigma * np.linalg.norm(oracle),
                     "fission_gap": float(direction @ b - up),
                     "fission_noise": z * sd_g * np.linalg.norm(direction),
                     "modulus": endpoint_modulus(model, counts, z * sigma),
                     "norm_ratio": np.linalg.norm(direction) / np.linalg.norm(oracle)})
    return rows


def main() -> None:
    out, dataset, epsilon, runs = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 1
    draws = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    rows = []
    for start in range(0, runs, workers):  # a fresh process per release, as in boundary.py
        with ProcessPoolExecutor(workers) as pool:
            tasks = [(dataset, epsilon, run, draws) for run in range(start, min(start + workers, runs))]
            rows += [row for part in pool.map(one_release, tasks) for row in part]
        print(f"done {min(start + workers, runs)}/{runs}", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out, index=False)
    if draws:
        exact = data["bound"].dropna()
        print(f"{dataset}: {len(data)} target-releases; bound of Theorem 3 over oracle excess in {len(exact)} of "
              f"them, max {exact.max():.4f}; wrong direction in {data['wrong'].sum()} of {data['draws'].sum()} "
              f"draws; mean excess over oracle {data['mean_excess'].mean():.4f}")
        return
    excess = data["fission_gap"] + data["fission_noise"]
    print(f"{dataset}: {len(data)} target-releases; gap share of FISSION-3 upper-end excess "
          f"{data['fission_gap'].sum() / excess.sum():.2f}; median norm ratio {data['norm_ratio'].median():.3f}; "
          f"median lower bound over oracle excess {(data['modulus'] / data['oracle_noise']).median():.3f}; "
          f"median share of released cells zero or below 2 sigma "
          f"{((data['cells_zero'] + data['cells_below_2sigma']) / data['released_cells']).median():.2f}")


if __name__ == "__main__":
    main()
