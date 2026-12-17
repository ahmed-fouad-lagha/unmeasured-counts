"""Coverage and width of certificates for count targets under real MST releases.

Each run is a fresh MST release of the same dataset (new one-way noise, compression,
private tree and two-way noise). The targets are fixed cells of fixed attribute pairs and
triples (datasets.targets). Every method certifies from the tree's two-way log only:

- ORACLE      shortest optimal dual at the true released marginals (attains the bound);
- FISSION-t   shortest optimal dual at the projection of f = y + t W onto the marginal
              cone, certified on g = y - W / t (valid: f and g are independent);
- DATA-FREE   shortest optimal dual at the uniform distribution;
- BOX         Bonferroni box on every released cell, then the count LP.

Per target and run it records the identified interval, the true count, each method's
interval, and kappa (norms of the oracle directions).

Usage: PYTHONPATH=src python experiments/coverage.py OUT.csv DATASET EPSILON RUNS [WORKERS]
Runs go in batches of 30 with fresh worker processes (bounds memory: each MST release
compiles new Private-PGM programs); each batch is saved, and saved batches are skipped.
Rerunning with a larger RUNS on a finished OUT.csv keeps its runs and adds the rest.
"""
from __future__ import annotations

import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification import datasets
from private_structural_identification.certificates import (
    box_interval,
    certify,
    fission,
    project_to_cone,
    shortest_optimal_direction,
)
from private_structural_identification.junction_tree import CountLP, prune_scopes
from private_structural_identification.releases import run_mst

ALPHA, DELTA, TAUS, BATCH = 0.05, 1e-9, (2.0, 3.0), 30
METHODS = ("ORACLE", *(f"FISSION-{t:g}" for t in TAUS), "DATA-FREE", "BOX")


def one_release(task):
    dataset, epsilon, run = task
    warnings.filterwarnings("ignore")
    data = datasets.load(dataset)
    rng = np.random.default_rng(zlib.crc32(f"mst-coverage-{dataset}-{epsilon}-{run}".encode()))
    started = time.perf_counter()
    release = run_mst(data.records, data.cardinalities, epsilon, DELTA, rng)
    mst_seconds = time.perf_counter() - started
    comp, sigma, edges = release.compression, release.twoway_stddev, list(release.edges)
    cards, records = comp.cardinalities, comp.records(data.records)
    starts = np.cumsum([0] + [cards[a] * cards[b] for a, b in edges])
    y_all = release.twoway_vector
    splits = {tau: fission(y_all, sigma, tau, rng) for tau in TAUS}
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        row = {"dataset": dataset, "epsilon": epsilon, "run": run, "target": index, "scope": scope,
               "measured": any(set(scope) <= set(e) for e in edges), "mst_seconds": mst_seconds}
        if any(comp.merged(v, value) for v, value in zip(scope, cell)):
            rows.append({**row, "skipped": "merged value"})  # the cell no longer exists
            continue
        table = np.zeros(tuple(cards[v] for v in scope))
        table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
        kept = prune_scopes(edges, scope)
        model = CountLP(cards, [edges[i] for i in kept], scope, table)
        take = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in kept])
        b = model.A @ model.clique_counts(records)
        id_low, id_up = model.identified_interval(b)
        row.update(cells=model.N, id_low=id_low, id_up=id_up, truth=data.count(scope, cell))
        clock = time.perf_counter()
        oracle = shortest_optimal_direction(model, b, interval=(id_low, id_up))
        row.update(kappa_up=float(np.linalg.norm(oracle.upper)),
                   kappa_low=float(np.linalg.norm(oracle.lower)))
        intervals = {"ORACLE": certify(oracle, y_all[take], sigma, ALPHA)}
        for tau, (f, g, _, sd_g) in splits.items():
            direction = shortest_optimal_direction(model, project_to_cone(model, f[take]))
            intervals[f"FISSION-{tau:g}"] = certify(direction, g[take], sd_g, ALPHA)
        uniform = shortest_optimal_direction(model, model.A @ model.uniform_tables())
        intervals["DATA-FREE"] = certify(uniform, y_all[take], sigma, ALPHA)
        intervals["BOX"] = box_interval(model, y_all[take], sigma, ALPHA)
        row["method_seconds"] = time.perf_counter() - clock
        for name, (low, high) in intervals.items():
            row[f"{name}:low"], row[f"{name}:high"] = low, high
        rows.append(row)
    import jax
    jax.clear_caches()
    return rows


def guarded(task):
    """One release; an exception becomes a row instead of stopping the study."""
    try:
        return one_release(task)
    except Exception as exc:  # noqa: BLE001
        import traceback
        return [{"dataset": task[0], "epsilon": task[1], "run": task[2],
                 "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-1500:]}]


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    ok = data[data["id_low"].notna()]
    lines = []
    for (scope, measured), g in ok.groupby(["scope", "measured"]):
        line = {"scope": scope, "measured": measured, "runs": len(g),
                "id_width": float((g.id_up - g.id_low).median())}
        id_width = g.id_up - g.id_low
        oracle_excess = float(np.median(g["ORACLE:high"] - g["ORACLE:low"] - id_width))
        for m in METHODS:
            low, high = g[f"{m}:low"], g[f"{m}:high"]
            line[f"{m} cov"] = float(((low <= g.id_low + 1e-6) & (high >= g.id_up - 1e-6)).mean())
            line[f"{m} excess/oracle"] = float(np.median(high - low - id_width)) / oracle_excess
        lines.append(line)
    return pd.DataFrame(lines)


def main():
    out, dataset, epsilon, runs = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4])
    workers = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    tasks = [(dataset, epsilon, i) for i in range(runs)]
    merged = pd.read_csv(out) if Path(out).exists() else None  # extend an earlier, shorter run
    parts = []
    for start in range(0, runs, BATCH):
        part = Path(f"{out}.part{start:05d}.csv")
        batch = set(range(start, min(start + BATCH, runs)))
        if merged is not None and batch <= set(merged["run"]):
            merged[merged["run"].isin(batch)].to_csv(part, index=False)
        if not part.exists():
            with ProcessPoolExecutor(workers) as pool:
                rows = [r for result in pool.map(guarded, tasks[start:start + BATCH]) for r in result]
            pd.DataFrame(rows).to_csv(part, index=False)
            print(f"done {min(start + BATCH, runs)}/{runs}", flush=True)
        parts.append(pd.read_csv(part))
    data = pd.concat(parts, ignore_index=True)
    data.to_csv(out, index=False)
    for p in Path(out).parent.glob(f"{Path(out).name}.part*.csv"):
        p.unlink()
    if "error" in data and data.error.notna().any():
        print(data.loc[data.error.notna(), ["run", "error"]].to_string(index=False))
    pd.set_option("display.width", 250)
    print(summarize(data).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
