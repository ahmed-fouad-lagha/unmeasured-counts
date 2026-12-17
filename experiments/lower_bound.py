"""Numerical check of the lower bound (manuscript, Theorem 1) on a small instance.

Release: one-way marginals and the 4-cycle of two-way marginals of a table with
cardinalities (2, 3, 2, 3), plus Gaussian noise sd sigma. Target: one cell of the
unreleased scope (0, 2, 3). For several interior tables x0 it checks:

1. the shortest optimal dual w* at b0 = A x0 has norm kappa*, and U grows at rate
   kappa* along the least-favourable direction v* = w* / kappa* (Lemmas 1-2);
2. the oracle certificate w*^T y + z sigma kappa* has median excess z sigma kappa*
   (it attains the bound) and coverage 1 - alpha (simulated).

Usage: PYTHONPATH=src python experiments/lower_bound.py OUT.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import norm

from private_structural_identification.certificates import shortest_optimal_direction
from private_structural_identification.junction_tree import CountLP

CARDS = (2, 3, 2, 3)
SCOPES = [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (2, 3), (0, 3)]
ALPHA, SIGMA, N, DRAWS = 0.05, 10.0, 10_000, 200_000


def main():
    target = np.zeros((2, 2, 3))
    target[1, 0, 2] = 1.0
    model = CountLP(CARDS, SCOPES, (0, 2, 3), target)
    z = norm.isf(ALPHA)
    rows = []
    for seed in range(6):
        rng = np.random.default_rng(seed)
        concentration = (0.5, 2.0)[seed % 2]
        x0 = N * rng.dirichlet(np.full(int(np.prod(CARDS)), concentration)).reshape(CARDS)
        tables = model.clique_tables_of_joint(x0)
        b0 = model.A @ tables
        u0 = model.identified_interval(b0)[1]
        w = shortest_optimal_direction(model, tables).upper
        kappa = float(np.linalg.norm(w))
        slopes = {f"slope_t{t:g}": (model.identified_interval(b0 + t * w / kappa)[1] - u0) / t
                  for t in (1e-3, 1e-2, 1e-1)}
        excess = (b0 + SIGMA * rng.normal(size=(DRAWS, model.k))) @ w + z * SIGMA * kappa - u0
        rows.append({"seed": seed, "concentration": concentration, "U": u0, "kappa": kappa, **slopes,
                     "median_excess_over_bound": float(np.median(excess) / (z * SIGMA * kappa)),
                     "coverage": float(np.mean(excess >= 0))})
    data = pd.DataFrame(rows)
    data.to_csv(sys.argv[1], index=False)
    print(data.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
