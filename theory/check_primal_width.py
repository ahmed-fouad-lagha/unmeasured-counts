"""How often the primal width bound of theory draft 6 (Lemma 6) is usable on real MST releases.

For each release and target (the same releases and targets as check_mst_coverage.py),
with the oracle choice of everything (an upper limit on what a data-driven choice reaches):

- solve max / min of the target over count marginals reproducing the true released
  rows (A_f mu = b, M mu = 0, mu >= 0), and keep the support S of each optimal vertex;
- the primal map is mu_S = G y, with G the columns of pinv([A_f; M]_S) for the released
  rows (exact at b because b lies in the range of [A_f; M]_S);
- the check passes if every row satisfies r_i' y >= z_{gamma2/m} sigma ||r_i||;
- Delta_lo = max(0, h' y - z_{gamma1} sigma ||h||) if both checks pass, else 0.

Reported per target: pass rates, the smallest margin r_i' b / (sigma ||r_i||), Delta / sigma_bar,
Delta_lo / sigma_bar, and the multipliers of set coverage (z_{alpha/2}) and of Theorem 4.

Usage: PYTHONPATH=src python theory/check_primal_width.py OUT.csv DATASET EPSILON RUNS [VERTICES]
VERTICES (default 1): average the maps of this many optimal vertices.
"""
from __future__ import annotations

import importlib.util
import sys
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.stats import norm

from private_structural_identification.benchmarks import load_population
from private_structural_identification.count_certificates import folded, smallest_scope_rows
from private_structural_identification.factored import FactoredWorkload, _linprog, prune_scopes
from private_structural_identification.releases import run_mst

ALPHA, GAMMA1, GAMMA2, DELTA = 0.05, 0.0025, 0.0025, 1e-9
VERTICES = int(sys.argv[5]) if len(sys.argv) > 5 else 1
_spec = importlib.util.spec_from_file_location("cmc", Path(__file__).with_name("check_mst_coverage.py"))
cmc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cmc)


def critical(alpha, delta):
    """Root c >= 0 of Phi(-c) + Phi(-c - delta) = alpha (theory draft 6)."""
    return brentq(lambda c: norm.sf(c) + norm.sf(c + delta) - alpha, 0.0, 20.0)


def _vertex_map(E, rhs, k, x, scale):
    support = np.flatnonzero(x > 1e-7 * scale)
    E_S = E[:, support].toarray()
    G = np.zeros((E.shape[1], k))
    G[support] = np.linalg.pinv(E_S)[:, :k]  # exact at b: b is in the range of E_S
    return G, np.linalg.matrix_rank(E_S) == len(support)


def primal_map(model, b, sense):
    """Linear map from released rows to an optimal solution of the count LP.

    With VERTICES = 1 this is the basic solution of one optimal vertex. With more, it is
    the average of the basic-solution maps of several optimal vertices (found with random
    secondary objectives on the optimal face): still linear, still exact at b, still
    optimal (a convex combination of optimal points), and a coordinate is small only if
    it is small in every vertex.
    """
    E = sp.vstack([model.A_f, model.M], format="csr") if model.num_consistency else model.A_f.tocsr()
    rhs = np.r_[b, np.zeros(model.num_consistency)]
    res = _linprog(sense * model.c_f, A_eq=E, b_eq=rhs, bounds=(0, None))
    if not res.success:
        raise RuntimeError(res.message)
    value, scale = float(sense * res.fun), max(1.0, float(b.max()))
    maps = [_vertex_map(E, rhs, model.k, res.x, scale)]
    E_face = sp.vstack([E, sp.csr_matrix(model.c_f)], format="csr")
    rng = np.random.default_rng(0)
    for _ in range(VERTICES - 1):
        other = _linprog(rng.normal(size=model.N), A_eq=E_face, b_eq=np.r_[rhs, value], bounds=(0, None))
        if other.success:
            maps.append(_vertex_map(E, rhs, model.k, other.x, scale))
    G = np.mean([g for g, _ in maps], axis=0)
    rows = np.flatnonzero(np.abs(G).sum(axis=1) > 0)
    G = G[rows]
    exact = float(np.abs(E[:, rows] @ (G @ b) - rhs).max())
    return rows, G, value, all(full for _, full in maps), exact


def one_release(dataset, epsilon, index):
    warnings.filterwarnings("ignore")
    pop = load_population(dataset)
    rng = np.random.default_rng(zlib.crc32(f"mst-coverage-{dataset}-{epsilon}-{index}".encode()))
    release = run_mst(pop.records, pop.cardinalities, epsilon, DELTA, rng)
    comp, sigma = release.compression, release.twoway_stddev
    ccards, records = comp.cardinalities, comp.records(pop.records)
    n, edges = len(records), list(release.edges)
    offsets = np.cumsum([0] + [ccards[a] * ccards[b] for a, b in edges])
    rows = []
    for target_index, (scope, cell) in enumerate(cmc.fixed_targets(pop)):
        if any(comp.merged(v, value) for v, value in zip(scope, cell)):
            continue
        table = np.zeros(tuple(ccards[v] for v in scope))
        table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
        kept_idx = prune_scopes(edges, scope)
        model = FactoredWorkload(ccards, [edges[i] for i in kept_idx], scope, table)
        take = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in kept_idx])
        y = release.twoway_vector[take]
        truth = model.clique_marginals_of_records(records)
        b = n * model.workload(truth)
        S_u, G_u, U, rank_u, exact_u = primal_map(model, b, -1.0)
        S_l, G_l, L, rank_l, exact_l = primal_map(model, b, 1.0)
        R = np.vstack([G_u, G_l])
        m = R.shape[0]
        norms = sigma * np.linalg.norm(R, axis=1)
        z2 = norm.isf(GAMMA2 / m)
        passed = bool(np.all(R @ y >= z2 * norms))
        h = model.c_f[S_u] @ G_u - model.c_f[S_l] @ G_l
        delta_lo = max(0.0, h @ y - norm.isf(GAMMA1) * sigma * np.linalg.norm(h)) if passed else 0.0
        oracle = cmc.face(model, n, sigma, truth, smallest_scope_rows(model))
        fold = smallest_scope_rows(model)
        kappa = max(np.linalg.norm(folded(oracle.lambda_upper, oracle.nu_upper, fold)),
                    np.linalg.norm(folded(oracle.mu_lower, oracle.eta_lower, fold)))
        sbar = sigma * kappa
        rows.append({
            "dataset": dataset, "epsilon": epsilon, "run": index, "target": target_index,
            "scope": scope, "U": U, "L": L, "support": m, "full_rank": rank_u and rank_l,
            "exact_at_b": max(exact_u, exact_l), "passed": passed,
            "min_margin": float(np.min(R @ b / norms)), "z_check": z2,
            "delta_over_sbar": (U - L) / sbar, "delta_lo_over_sbar": delta_lo / sbar,
            "c_set": norm.isf(ALPHA / 2), "c_point": critical(ALPHA - GAMMA1 - GAMMA2, delta_lo / sbar),
        })
    import jax
    jax.clear_caches()
    return rows


def main():
    out, dataset, epsilon, runs = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    rows = []
    for i in range(runs):
        rows += one_release(dataset, epsilon, i)
        print(f"done {i + 1}/{runs}", flush=True)
    data = pd.DataFrame(rows)
    data.to_csv(out, index=False)
    by = data.groupby("scope").agg(passed=("passed", "mean"), min_margin=("min_margin", "median"),
                                   z_check=("z_check", "median"), support=("support", "median"),
                                   delta=("delta_over_sbar", "median"),
                                   delta_lo=("delta_lo_over_sbar", "median"), c_point=("c_point", "median"))
    pd.set_option("display.width", 200)
    print(by.round(3).to_string())
    print(f"overall pass rate {data.passed.mean():.3f}; median c_point {data.c_point.median():.3f} "
          f"vs c_set {data.c_set.iloc[0]:.3f}; max primal error at b {data.exact_at_b.max():.2e}; "
          f"all supports full rank: {bool(data.full_rank.all())}")


if __name__ == "__main__":
    main()
