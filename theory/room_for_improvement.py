"""Excess width of each benchmark method relative to the local lower bound.

For a Gaussian condition with population p0, sample size n and noise scale s, the
lower bound of draft 1 (Theorem 1 with the sampling extension of Proposition 2;
the latter is a sketch, so this is an asymptotic benchmark) on the mean excess
width of any valid interval is

    LB = z_alpha * (kappa_up + kappa_low),
    kappa = min over optimal duals of sqrt(Var_p0(g(X)) / n + s^2 ||lambda||^2),

with g = A^T lambda evaluated on a record. The mean form follows because Theorem 1
bounds every quantile of the excess. Optimal duals are expressed in clique form
by complementary slackness with a primal optimum, as in FACE.

Usage: PYTHONPATH=src:experiments python theory/room_for_improvement.py RESULTS_DIR OUT.csv
"""
from __future__ import annotations

import glob
import importlib
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import cvxpy as cp
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import norm

from private_structural_identification.benchmarks import (
    draw_targets,
    load_population,
    workload_scopes,
)
from private_structural_identification.factored import FactoredWorkload, prune_scopes

ALPHA = 0.05
bench = importlib.import_module("20_large_benchmark")


def record_incidence(model: FactoredWorkload, records: np.ndarray) -> sp.csr_matrix:
    """Rows = records, columns = released cells of the (pruned) model."""
    cols = []
    for scope, start in zip(model.scopes, model.row_offsets):
        shape = tuple(model.cardinalities[v] for v in scope)
        cols.append(start + np.ravel_multi_index(tuple(records[:, v] for v in scope), shape))
    cols = np.stack(cols, axis=1)
    rows = np.repeat(np.arange(len(records)), cols.shape[1])
    return sp.csr_matrix((np.ones(cols.size), (rows, cols.ravel())), shape=(len(records), model.k))


def kappa(model: FactoredWorkload, G: sp.csr_matrix, b0: np.ndarray, primal: np.ndarray,
          upper: bool, n: int, s: float) -> float:
    k, r = model.k, model.num_consistency
    v, offset = cp.Variable(k), cp.Variable()
    slack = model.A_f.T @ v + offset * model.e_root - model.c_f
    if r:
        slack = slack + model.M.T @ cp.Variable(r)
    support = np.flatnonzero(primal > 1e-12)
    complement = np.flatnonzero(primal <= 1e-12)
    cons = [slack[support] == 0]
    if complement.size:
        cons.append(slack[complement] >= 0 if upper else slack[complement] <= 0)
    centred = (G @ v - b0 @ v) / np.sqrt(G.shape[0] * n)
    problem = cp.Problem(cp.Minimize(cp.norm(cp.hstack([centred, s * v]))), cons)
    problem.solve(solver="CLARABEL")
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise RuntimeError(problem.status)
    return float(problem.value)


def run(path: str) -> dict:
    warnings.filterwarnings("ignore")
    with open(path) as fh:
        summary = json.load(fh)
    with open(path.rsplit("/conditions/", 1)[0] + "/config.json") as fh:
        config = json.load(fh)
    pop = load_population(summary["dataset"])
    scopes = workload_scopes(pop, summary["workload"])
    targets = draw_targets(pop, scopes, summary["kind"], config["targets"], summary["workload"])
    target = next(t for t in targets if t.label == summary["target"])
    kept = [scopes[i] for i in prune_scopes(scopes, target.scope)]
    model = FactoredWorkload(pop.cardinalities, kept, target.scope, target.table(pop.cardinalities))
    truth = model.clique_marginals_of_records(pop.records)
    b0 = model.workload(truth)
    _, primal_low, primal_up = model.identified_interval(b0, return_solutions=True)
    n, eps = summary["n"], summary["epsilon"]
    s = bench.noise_scale("gaussian", len(scopes), n, eps)
    G = record_incidence(model, pop.records)
    k_up = kappa(model, G, b0, primal_up, True, n, s)
    k_low = kappa(model, G, b0, primal_low, False, n, s)
    lb = norm.isf(ALPHA) * (k_up + k_low)
    out = {key: summary[key] for key in ("dataset", "kind", "target", "n", "epsilon", "A_ID")}
    out.update(kappa_up=k_up, kappa_low=k_low, lower_bound=lb)
    for method in bench.METHODS:
        width = summary.get(f"{method}:mean_width")
        if width is not None and np.isfinite(width):
            out[method] = (width - summary["A_ID"]) / lb
    return out


def main():
    paths = []
    for p in sorted(glob.glob(f"{sys.argv[1]}/conditions/gaussian-*.json")):
        with open(p) as fh:
            if "skipped" not in json.load(fh):
                paths.append(p)
    with ProcessPoolExecutor(4) as pool:
        data = pd.DataFrame(list(pool.map(run, paths)))
    data.to_csv(sys.argv[2], index=False)
    cols = [m for m in bench.METHODS if m in data]
    print(data.groupby(["dataset", "epsilon"])[cols].median().round(2).to_string())


if __name__ == "__main__":
    main()
