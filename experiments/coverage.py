"""Coverage and width of certificates for count targets under real releases.

Each run is a fresh release of the same dataset; for MST, with new one-way noise, compression,
private tree and two-way noise. The targets are fixed cells of fixed attribute pairs and
triples (datasets.targets). The methods use the tree's two-way log. Directions are chosen over all
released pairs: the pairs outside the subtree that connects the target leave the identified interval
unchanged, but they measure its one-way marginals again and so shorten the direction. BOX and
SIMULTANEOUS pay for every released cell and use the subtree only:

- ORACLE      shortest optimal dual at the true released marginals (the reference: with
              the one-sided z_alpha it attains the noise lower bound when the true marginals
              are interior and the noise is small);
- FISSION-t   shortest optimal dual at the projection of f = y + t W onto the marginal
              cone, certified on g = y - W / t (valid: f and g are independent);
- DATA-FREE   shortest optimal dual at the uniform distribution;
- NAIVE-REUSE shortest optimal dual at the projection of y, evaluated on the same y
              (an empirical comparison without the fission coverage guarantee);
- ONE-WAY     shortest optimal dual at the product of MST's noisy one-way marginals, certified
              on the full y (valid: their noise is independent of the two-way noise);
- SHRINK-3    as FISSION-3 on the same split, with f shrunk toward the product of the noisy
              one-way marginals before the projection (valid: neither sees the noise of g);
- SIMULTANEOUS  strict bound with one chi-square radius for all directions, optimized on y;
- BOX         Bonferroni box on every released cell, then the count LP;
- FRECHET     certificates of the bounds implied by the released counts inside the target, without an
              LP: from the two-way log. MST also releases a one-way log and chooses its tree from
              it, so the two logs are not pooled: each gives an interval at ALPHA / 2, and FRECHET
              is their intersection;
- COMBINED    intersection of FRECHET and an optimized certificate, each at ALPHA / 2: SHRINK-3 under
              MST, FISSION-3 for a tree chosen without the data.

Per target and run it records the identified interval, the true count, each method's interval,
kappa (norms of the oracle directions), and the oracle's expected excess at each end, z sigma kappa,
which does not depend on the noise drawn (at the lower end at most id_low, where the certificate is
clipped at zero). The excess of every method is compared with it.

Usage: PYTHONPATH=src python experiments/coverage.py OUT.csv DATASET EPSILON RUNS [WORKERS]
       [--mechanism {mst,tree}] [--targets N] [--reuse-from ORIGINAL.csv [--add METHOD ...]]
The mechanism tree releases the pairs of a tree drawn without the data; run i uses tree
i mod 10. The release law then depends on the data only through these pairs, so the identified
interval is the range of Theorem 1. Under both mechanisms, targets whose junction-tree tables exceed
MAX_CELLS cells are skipped and recorded as such.
--targets certifies only the first N targets of the dataset (a multiple of ten; all by default).
With --reuse-from, replay releases at the same seeds and targets, compute only the methods of --add
(NAIVE-REUSE by default; also ONE-WAY, SIMULTANEOUS, SHRINK-3, COMBINED, and FRECHET to compute it
again), and append them to the original results after checking that the target records match.
ONE-WAY and SHRINK-3 need MST's one-way log.
Runs go in batches of 30 with fresh worker processes (bounds memory: each MST release
compiles new Private-PGM programs). Each finished release is checkpointed beside OUT.csv
and skipped on a restart. A target whose LP or QP fails gets a
row with an error and no interval; the other targets of the release are kept.
Rerunning with a larger RUNS on a finished OUT.csv keeps its runs and adds the rest.
"""
from __future__ import annotations

import argparse
import shutil
import time
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from unmeasured_counts import datasets
from unmeasured_counts.certificates import (
    box_interval,
    certify,
    fission,
    frechet_interval,
    intersect,
    project_to_cone,
    shortest_optimal_direction,
    shrink_reference,
    simultaneous_interval,
)
from unmeasured_counts.junction_tree import CountLP, prune_scopes
from unmeasured_counts.releases import MSTRelease, random_tree, run_mst, run_tree

ALPHA, DELTA, TAUS, BATCH, TREES = 0.05, 1e-9, (2.0, 3.0), 30, 10
MAX_CELLS = 100_000  # larger junction trees are skipped, a rule that uses only the released scopes
METHODS = ("ORACLE", *(f"FISSION-{t:g}" for t in TAUS), "DATA-FREE", "BOX", "FRECHET")
ADDED = ("NAIVE-REUSE", "ONE-WAY", "SIMULTANEOUS", "SHRINK-3", "COMBINED")  # computed by replaying the releases


def columns(methods) -> list[str]:
    return [f"{m}:{end}" for m in methods for end in ("low", "high")]


def frechet(release, cardinalities, scope, cell, alpha):
    """FRECHET from every log of the release; ``cell`` is in the original values."""
    comp = release.compression
    merged_cell = tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))
    twoway = (release.edges, comp.cardinalities, scope, merged_cell, release.twoway_vector, release.twoway_stddev)
    if not isinstance(release, MSTRelease):
        return frechet_interval(*twoway, alpha)
    oneway = ([(v,) for v in range(len(cardinalities))], cardinalities, scope, cell,
              np.concatenate(release.oneway), release.oneway_stddev)
    return intersect(frechet_interval(*oneway, alpha / 2), frechet_interval(*twoway, alpha / 2))


def split_direction(model, sigma, oneway, split):
    """Direction of SHRINK-3, or of FISSION-3 when the release has no one-way log."""
    f, _, sd_f, _ = split
    reference = shrink_reference(model, f, sd_f, sigma, oneway) if oneway else project_to_cone(model, f)
    return shortest_optimal_direction(model, reference)


def added_interval(method, model, subtree, y, y_subtree, sigma, oneway):
    if method == "SIMULTANEOUS":
        return simultaneous_interval(subtree, y_subtree, sigma, ALPHA)
    reference = project_to_cone(model, y) if method == "NAIVE-REUSE" else model.product_tables(oneway)
    return certify(shortest_optimal_direction(model, reference), y, sigma, ALPHA)


def one_release(task):
    dataset, epsilon, run, added, mechanism, count = task
    warnings.filterwarnings("ignore")
    data = datasets.load(dataset)
    rng = np.random.default_rng(zlib.crc32(f"{mechanism}-coverage-{dataset}-{epsilon}-{run}".encode()))
    started = time.perf_counter()
    if mechanism == "tree":
        tree = random_tree(len(data.cardinalities), np.random.default_rng(run % TREES))
        release = run_tree(data.records, data.cardinalities, tree, epsilon, DELTA, rng)
    else:
        release = run_mst(data.records, data.cardinalities, epsilon, DELTA, rng)
    mst_seconds = time.perf_counter() - started
    comp, sigma, edges = release.compression, release.twoway_stddev, list(release.edges)
    cards, records = comp.cardinalities, comp.records(data.records)
    starts = np.cumsum([0] + [cards[a] * cards[b] for a, b in edges])
    y = release.twoway_vector
    splits = {tau: fission(y, sigma, tau, rng) for tau in TAUS}
    oneway = [np.bincount(m, weights=noisy, minlength=q)
              for m, noisy, q in zip(comp.maps, release.oneway, cards)] if mechanism == "mst" else []
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data, count)):
        row = {"dataset": dataset, "epsilon": epsilon, "run": run, "target": index, "scope": scope,
               "measured": any(set(scope) <= set(e) for e in edges), "mst_seconds": mst_seconds}
        if mechanism == "tree":
            row["tree"] = run % TREES
        if any(comp.merged(v, value) for v, value in zip(scope, cell)):
            rows.append({**row, "skipped": "merged value"})  # the cell no longer exists
            continue
        base = tuple(row)
        try:
            table = np.zeros(tuple(cards[v] for v in scope))
            table[tuple(int(comp.maps[v][value]) for v, value in zip(scope, cell))] = 1.0
            kept = prune_scopes(edges, scope)
            subtree = CountLP(cards, [edges[i] for i in kept], scope, table)
            if subtree.N > MAX_CELLS:
                rows.append({**row, "cells": subtree.N, "skipped": "junction tree too large"})
                continue
            take = np.concatenate([np.arange(starts[i], starts[i + 1]) for i in kept])
            id_low, id_up = subtree.identified_interval_at(subtree.clique_counts(records))
            model = CountLP(cards, edges, scope, table)
            counts = model.clique_counts(records)
            row.update(cells=subtree.N, id_low=id_low, id_up=id_up, truth=data.count(scope, cell))
            if added:
                if {"SHRINK-3", "COMBINED"} & set(added):
                    _, g, _, sd_g = splits[3.0]
                    direction = split_direction(model, sigma, oneway, splits[3.0])
                for name in added:
                    if name == "SHRINK-3":
                        interval = certify(direction, g, sd_g, ALPHA)
                    elif name == "FRECHET":
                        interval = frechet(release, data.cardinalities, scope, cell, ALPHA)
                    elif name == "COMBINED":
                        interval = intersect(certify(direction, g, sd_g, ALPHA / 2),
                                             frechet(release, data.cardinalities, scope, cell, ALPHA / 2))
                    else:
                        interval = added_interval(name, model, subtree, y, y[take], sigma, oneway)
                    row[f"{name}:low"], row[f"{name}:high"] = interval
                rows.append(row)
                continue
            clock = time.perf_counter()
            oracle = shortest_optimal_direction(model, counts, interval=(id_low, id_up))
            row.update(kappa_up=float(np.linalg.norm(oracle.upper)),
                       kappa_low=float(np.linalg.norm(oracle.lower)))
            noise = norm.isf(ALPHA / 2) * sigma
            row.update(oracle_excess_low=min(id_low, noise * row["kappa_low"]),
                       oracle_excess_high=noise * row["kappa_up"])
            intervals = {"ORACLE": certify(oracle, y, sigma, ALPHA)}
            for tau, (f, g, _, sd_g) in splits.items():
                direction = shortest_optimal_direction(model, project_to_cone(model, f))
                intervals[f"FISSION-{tau:g}"] = certify(direction, g, sd_g, ALPHA)
            uniform = shortest_optimal_direction(model, model.uniform_tables())
            intervals["DATA-FREE"] = certify(uniform, y, sigma, ALPHA)
            intervals["BOX"] = box_interval(subtree, y[take], sigma, ALPHA)
            intervals["FRECHET"] = frechet(release, data.cardinalities, scope, cell, ALPHA)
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
    methods = (*METHODS, *(m for m in ADDED if f"{m}:low" in data))
    lines = []
    for (scope, measured), g in ok.groupby(["scope", "measured"]):
        line = {"scope": scope, "measured": measured, "runs": len(g),
                "id_width": float((g.id_up - g.id_low).median())}
        id_width = g.id_up - g.id_low
        oracle_excess = g["oracle_excess_low"] + g["oracle_excess_high"]
        for m in methods:
            low, high = g[f"{m}:low"], g[f"{m}:high"]
            line[f"{m} cov"] = float(((low <= g.id_low + 1e-6) & (high >= g.id_up - 1e-6)).mean())
            line[f"{m} excess/oracle"] = float(np.median((high - low - id_width) / oracle_excess))
        lines.append(line)
    return pd.DataFrame(lines)


def append_added(original: pd.DataFrame, replay: pd.DataFrame, methods) -> pd.DataFrame:
    """Keep the original results and verify that the replay covers the same cases. A case that
    failed in the original has nothing to compare with: it keeps its error and gets no interval.
    A case that fails in the replay becomes a failed case, so all methods are compared on the
    same cases."""
    keys = ["dataset", "epsilon", "run", "target"]
    checks = ["scope", "measured", "cells", "id_low", "id_up", "truth"]
    original = original.set_index(keys)
    replay = replay.set_index(keys)
    if set(original.index) != set(replay.index):
        raise ValueError("The replay does not cover the same target-releases")
    original["error"] = original["error"].astype(object) if "error" in original else None
    failed = original["error"].notna()
    if "error" in replay:
        lost = replay.index[replay["error"].notna() & ~failed.loc[replay.index]]
        original.loc[lost, "error"] = "replay: " + replay.loc[lost, "error"]
        original.loc[lost, ["id_low", "id_up"]] = np.nan
        failed = original["error"].notna()
    replay = replay.loc[original.index[~failed]]
    pd.testing.assert_frame_equal(original.loc[replay.index, checks], replay[checks],
                                  check_dtype=False, rtol=0, atol=1e-6)
    if replay.loc[replay["id_low"].notna(), columns(methods)].isna().any().any():
        raise ValueError("Added results are missing for eligible target-releases")
    return original.drop(columns=columns(methods), errors="ignore").join(
        replay[columns(methods)], validate="one_to_one").reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("dataset")
    parser.add_argument("epsilon", type=float)
    parser.add_argument("runs", type=int)
    parser.add_argument("workers", type=int, nargs="?", default=4)
    parser.add_argument("--reuse-from", type=Path)
    parser.add_argument("--mechanism", choices=("mst", "tree"), default="mst")
    parser.add_argument("--targets", type=int, default=50)
    parser.add_argument("--add", nargs="+", choices=("FRECHET", *ADDED), default=["NAIVE-REUSE"])
    args = parser.parse_args()
    out, dataset, epsilon, runs, workers = args.out, args.dataset, args.epsilon, args.runs, args.workers
    if args.mechanism == "tree" and args.reuse_from and {"ONE-WAY", "SHRINK-3"} & set(args.add):
        parser.error("ONE-WAY and SHRINK-3 need the one-way log of MST")
    original = pd.read_csv(args.reuse_from) if args.reuse_from else None
    if original is not None and (not original["dataset"].eq(dataset).all()
                                 or not original["epsilon"].eq(epsilon).all()
                                 or set(original["run"]) != set(range(runs))):
        parser.error("--reuse-from must match the dataset, epsilon, and release indices")
    count = args.targets if original is None else original["target"].nunique()
    folder = Path(f"{out}.reuse.runs" if original is not None else f"{out}.runs")
    folder.mkdir(exist_ok=True)

    def saved(run):
        return folder / f"{run:05d}.csv"

    if out.exists():  # extend an earlier, shorter run
        previous = pd.read_csv(out)
        if original is None or set(columns(args.add)) <= set(previous):
            for run, rows in previous.groupby("run"):
                if saved(run).exists():
                    continue
                rows.to_csv(saved(run), index=False)
    for path in folder.glob("[0-9]*.csv"):
        kept = pd.read_csv(path)
        if "target" in kept and kept["target"].nunique() != count:  # a failed release has no targets
            parser.error(f"{path} has {kept['target'].nunique()} targets, not {count}: use another OUT.csv")
    added = tuple(args.add) if original is not None else ()
    todo = [(dataset, epsilon, i, added, args.mechanism, count) for i in range(runs) if not saved(i).exists()]
    for start in range(0, len(todo), BATCH):
        with ProcessPoolExecutor(workers) as pool:
            futures = [pool.submit(guarded, task) for task in todo[start:start + BATCH]]
            for future in as_completed(futures):
                rows = future.result()
                pd.DataFrame(rows).to_csv(saved(rows[0]["run"]), index=False)
        print(f"done {runs - len(todo) + min(start + BATCH, len(todo))}/{runs}", flush=True)
    data = pd.concat([pd.read_csv(saved(i)) for i in range(runs)], ignore_index=True)
    if original is not None:
        data = append_added(original, data, args.add)
    combined = folder / "combined.csv"
    data.to_csv(combined, index=False)
    combined.replace(out)
    shutil.rmtree(folder)
    if "error" in data and data.error.notna().any():
        print(data.loc[data.error.notna(), ["run", "error"]].to_string(index=False))
    pd.set_option("display.width", 250)
    print(summarize(data).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
