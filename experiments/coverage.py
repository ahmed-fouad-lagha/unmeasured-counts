"""Coverage and width of certificates for count targets under real MST releases.

Each run is a fresh MST release of the same dataset (new one-way noise, compression,
private tree and two-way noise). The targets are fixed cells of fixed attribute pairs and
triples (datasets.targets). Every method certifies from the tree's two-way log only:

- ORACLE      shortest optimal dual at the true released marginals (the reference: it attains
              the noise lower bound when the true marginals are interior);
- FISSION-t   shortest optimal dual at the projection of f = y + t W onto the marginal
              cone, certified on g = y - W / t (valid: f and g are independent);
- DATA-FREE   shortest optimal dual at the uniform distribution;
- BOX         Bonferroni box on every released cell, then the count LP.

Per target and run it records the identified interval, the true count, each method's
interval, and kappa (norms of the oracle directions).

Usage: PYTHONPATH=src python experiments/coverage.py OUT.csv DATASET EPSILON RUNS [WORKERS]
Runs go in batches of 30 with fresh worker processes (bounds memory: each MST release
compiles new Private-PGM programs). Each finished release is saved to OUT.csv.runs/ at
once, and saved releases are skipped on a restart. A target whose LP or QP fails gets a
row with an error and no interval; the other targets of the release are kept.
Rerunning with a larger RUNS on a finished OUT.csv keeps its runs and adds the rest.
"""
from __future__ import annotations

import shutil
import sys
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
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
        base = tuple(row)
        try:
            table = np.zeros(tuple(cards[v] for v in scope))
            table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
            kept = prune_scopes(edges, scope)
            model = CountLP(cards, [edges[i] for i in kept], scope, table)
            take = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in kept])
            counts = model.clique_counts(records)
            id_low, id_up = model.identified_interval_at(counts)
            row.update(cells=model.N, id_low=id_low, id_up=id_up, truth=data.count(scope, cell))
            clock = time.perf_counter()
            oracle = shortest_optimal_direction(model, counts, interval=(id_low, id_up))
            row.update(kappa_up=float(np.linalg.norm(oracle.upper)),
                       kappa_low=float(np.linalg.norm(oracle.lower)))
            intervals = {"ORACLE": certify(oracle, y_all[take], sigma, ALPHA)}
            for tau, (f, g, _, sd_g) in splits.items():
                direction = shortest_optimal_direction(model, project_to_cone(model, f[take]))
                intervals[f"FISSION-{tau:g}"] = certify(direction, g[take], sd_g, ALPHA)
            uniform = shortest_optimal_direction(model, model.uniform_tables())
            intervals["DATA-FREE"] = certify(uniform, y_all[take], sigma, ALPHA)
            intervals["BOX"] = box_interval(model, y_all[take], sigma, ALPHA)
            row["method_seconds"] = time.perf_counter() - clock
            for name, (low, high) in intervals.items():
                row[f"{name}:low"], row[f"{name}:high"] = low, high
        except Exception as exc:  # noqa: BLE001  (a failed LP or QP loses this target only)
            row = {key: row[key] for key in base} | {"error": f"{type(exc).__name__}: {exc}"}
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
    folder = Path(f"{out}.runs")  # one file per finished release
    folder.mkdir(exist_ok=True)

    def saved(run):
        return folder / f"{run:05d}.csv"

    if Path(out).exists():  # extend an earlier, shorter run
        for run, rows in pd.read_csv(out).groupby("run"):
            if not saved(run).exists():
                rows.to_csv(saved(run), index=False)
    todo = [(dataset, epsilon, i) for i in range(runs) if not saved(i).exists()]
    for start in range(0, len(todo), BATCH):
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(guarded, task) for task in todo[start:start + BATCH]]
            for future in as_completed(futures):
                rows = future.result()
                pd.DataFrame(rows).to_csv(saved(rows[0]["run"]), index=False)
        print(f"done {runs - len(todo) + min(start + BATCH, len(todo))}/{runs}", flush=True)
    data = pd.concat([pd.read_csv(saved(i)) for i in range(runs)], ignore_index=True)
    data.to_csv(out, index=False)
    shutil.rmtree(f"{out}.runs")
    if "error" in data and data.error.notna().any():
        print(data.loc[data.error.notna(), ["run", "error"]].to_string(index=False))
    pd.set_option("display.width", 250)
    print(summarize(data).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
