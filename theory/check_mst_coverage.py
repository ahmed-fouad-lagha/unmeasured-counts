"""Coverage check of Propositions C2 and C4 (theory draft 3) under real MST releases.

Each run is a fresh MST release (new 1-way noise, compression, private tree and
2-way noise) of the same dataset. Count targets (fixed cells of fixed attribute
pairs/triples, drawn once from records) are certified from the tree's 2-way rows:

- ORACLE: FACE at the true compressed marginals (the reachable optimum);
- DATA-FREE: FACE at the uniform and 3 Dirichlet references, jointly (alpha / 2K);
- FISSION-t: f = y + t W, g = y - W / t; FACE at a Private-PGM fit to f, certified on g;
- BOX / LOCAL-BOX: Bonferroni Gaussian box on all / target-incident rows, count LP.

Usage: PYTHONPATH=src python theory/check_mst_coverage.py OUT.csv DATASET EPSILON RUNS
"""
from __future__ import annotations

import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification.benchmarks import load_population
from private_structural_identification.count_certificates import (
    box_count_interval,
    count_endpoints,
    incident_rows,
    scope_rows,
    smallest_scope_rows,
)
from private_structural_identification.factored import (
    FactoredWorkload,
    factored_noise_aware_directions,
    prune_scopes,
)
from private_structural_identification.pilot import reference_from_release
from private_structural_identification.releases import run_mst
from private_structural_identification.sampling import JointSamplingPrivacyBudget

ALPHA = 0.05
DELTA = 1e-9
TAUS = (2.0, 3.0)
PRIVACY_ONLY = JointSamplingPrivacyBudget.finite_population(ALPHA)


def fixed_targets(population, count=5, seed=0):
    """Five attribute pairs and five triples, each with the cell of a random record."""
    rng = np.random.default_rng(seed)
    d = len(population.cardinalities)
    targets = []
    for size in (2, 3):
        drawn = 0
        while drawn < count:
            scope = tuple(sorted(rng.choice(d, size=size, replace=False).tolist()))
            record = population.records[rng.integers(population.size)]
            target = (scope, tuple(int(record[v]) for v in scope))
            if target not in targets:
                targets.append(target)
                drawn += 1
    return targets


def face(model, n, sigma, reference, fold):
    return factored_noise_aware_directions(model, n, sigma / n, reference, budget=PRIVACY_ONLY,
                                           noise="gaussian", fold_rows=fold,
                                           allow_inaccurate=True).dual_pair


def run(task):
    """One MST release; an exception is recorded as a row instead of stopping the study."""
    try:
        return _run(task)
    finally:
        # Each release can have a new compressed domain, so Private-PGM compiles new
        # programs; drop them so memory does not grow across releases.
        import jax
        jax.clear_caches()


def _guarded(task):
    try:
        return run(task)
    except Exception as exc:  # noqa: BLE001
        import traceback
        return [{"dataset": task[0], "epsilon": task[1], "run": task[2],
                 "error": f"{type(exc).__name__}: {exc}",
                 "traceback": traceback.format_exc()[-1500:]}]


def _run(task):
    warnings.filterwarnings("ignore")
    dataset, epsilon, index = task
    pop = load_population(dataset)
    rng = np.random.default_rng(zlib.crc32(f"mst-coverage-{dataset}-{epsilon}-{index}".encode()))
    release = run_mst(pop.records, pop.cardinalities, epsilon, DELTA, rng)
    comp = release.compression
    ccards = comp.cardinalities
    records = comp.records(pop.records)
    n = len(records)
    sigma = release.twoway_stddev
    edges = list(release.edges)
    offsets = np.cumsum([0] + [ccards[a] * ccards[b] for a, b in edges])
    y_all = release.twoway_vector
    W = rng.normal(0.0, sigma, y_all.size)
    rows = []
    for target_index, (scope, cell) in enumerate(fixed_targets(pop)):
        base = {"dataset": dataset, "epsilon": epsilon, "run": index, "target": target_index,
                "scope": scope, "released": scope in [tuple(sorted(e)) for e in edges]}
        if any(comp.merged(v, value) for v, value in zip(scope, cell)):
            rows.append({**base, "skipped": "merged value"})
            continue
        ccell = tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))
        table = np.zeros(tuple(ccards[v] for v in scope))
        table[ccell] = 1.0
        kept_idx = prune_scopes(edges, scope)
        kept = [edges[i] for i in kept_idx]
        model = FactoredWorkload(ccards, kept, scope, table)
        take = np.concatenate([np.arange(offsets[i], offsets[i + 1]) for i in kept_idx])
        y, w = y_all[take], W[take]
        truth = model.clique_marginals_of_records(records)
        id_low, id_up = (n * v for v in model.identified_interval(model.workload(truth)))
        fold = smallest_scope_rows(model)
        row = {**base, "kept_scopes": len(kept), "cells": model.N, "id_low": id_low, "id_up": id_up}

        def record(name, low, high):
            row[f"{name}:low"], row[f"{name}:high"] = max(low, 0.0), high

        oracle = face(model, n, sigma, truth, fold)
        record("ORACLE", *count_endpoints([oracle], fold, y, sigma, ALPHA))
        row["kappa_up"] = float(np.linalg.norm(oracle.lambda_upper + oracle.nu_upper
                                               * np.isin(np.arange(model.k), fold)))
        row["kappa_low"] = float(np.linalg.norm(oracle.mu_lower + oracle.eta_lower
                                                * np.isin(np.arange(model.k), fold)))
        refs = [model.clique_marginals_of_product([np.full(c, 1.0 / c) for c in ccards])]
        ref_rng = np.random.default_rng(zlib.crc32(f"data-free-{dataset}-{scope}".encode()))
        refs += [model.clique_marginals_of_product([ref_rng.dirichlet(np.full(c, 1.0)) for c in ccards])
                 for _ in range(3)]
        data_free = [face(model, n, sigma, r, fold) for r in refs]
        record("DATA-FREE", *count_endpoints(data_free, fold, y, sigma, ALPHA))
        for tau in TAUS:
            f, g = y + tau * w, y - w / tau
            n_hat = float(np.mean([f[scope_rows(model, i)].sum() for i in range(len(kept))]))
            n_hat = max(n_hat, 1.0)
            sd_f = sigma * np.sqrt(1 + tau ** 2)
            reference = reference_from_release(model, f / n_hat, sd_f / n_hat)
            pair = face(model, n, sigma * np.sqrt(1 + tau ** -2), reference, fold)
            record(f"FISSION-{tau:g}", *count_endpoints([pair], fold, g, sigma * np.sqrt(1 + tau ** -2), ALPHA))
        low, high, failed = box_count_interval(model, y, sigma, ALPHA)
        record("BOX", low, high)
        row["BOX:failed"] = failed
        local = incident_rows(model)
        low, high, failed = box_count_interval(model, y, sigma, ALPHA, rows=local)
        record("LOCAL-BOX", low, high)
        rows.append(row)
    return rows


def main():
    out, dataset, epsilon, runs = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    tasks = [(dataset, epsilon, i) for i in range(runs)]
    # Batches of 30 releases, each with fresh workers (bounds memory), each saved to
    # disk when done; finished batches are skipped on a rerun.
    parts = []
    for start in range(0, len(tasks), 30):
        part = Path(f"{out}.part{start:05d}.csv")
        if not part.exists():
            with ProcessPoolExecutor(6) as pool:
                rows = [r for result in pool.map(_guarded, tasks[start:start + 30]) for r in result]
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"done {min(start + 30, len(tasks))}/{len(tasks)}", flush=True)
        parts.append(pd.read_csv(part))
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(out, index=False)
    if "error" in data:
        errors = data[data.error.notna()]
        print(f"{len(errors)} runs failed:")
        print(errors[["run", "error"]].to_string(index=False))
        data = data[data.error.isna()]
    ok = data[data.skipped.isna()] if "skipped" in data else data
    methods = sorted({c.split(":")[0] for c in ok.columns if c.endswith(":low")})
    summary = []
    for (target, released), g in ok.groupby(["target", "released"]):
        line = {"target": target, "released": released, "runs": len(g),
                "A_ID": float((g.id_up - g.id_low).median())}
        for m in methods:
            cover = (g[f"{m}:low"] <= g.id_low + 1e-6) & (g[f"{m}:high"] >= g.id_up - 1e-6)
            line[f"{m} cov"] = round(float(cover.mean()), 3)
            line[f"{m} w"] = round(float((g[f"{m}:high"] - g[f"{m}:low"]).median()), 1)
        summary.append(line)
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
