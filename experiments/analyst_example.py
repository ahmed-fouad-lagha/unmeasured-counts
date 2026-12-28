"""One analyst question on NLTCS: what synthetic data says and what the release supports.

A home-care planner asks how many records report a need for help with bathing, cooking and
taking medicine. The question is also one of the fifty targets of coverage.py on NLTCS. The
agency publishes the noisy counts of its tables and synthetic records drawn from the
Private-PGM model fitted to them. Designs:

- tree 0..9   the ten random trees of coverage.py --mechanism tree;
- star        cooking paired with every other task, so that the two pairs (bathing, cooking)
              and (cooking, taking medicine) are measured with the same budget and noise;
- question    the star and the three-way table of the question, so that the question is measured;
- mst         MST, which spends two thirds of the budget on one-way counts and on choosing the
              tree from the data. Its one-way counts also enter the synthetic data model.

Each release records the count in the synthetic data with the 95% binomial interval of an
analyst who treats the synthetic records as real, COMBINED, the FISSION-3 certificate (and
SHRINK-3 for MST, the only design with one-way counts) on the same split, the identified
interval of the released tables, the true count, how many pairs of the question the tables
contain, and the count under the model fitted to the exact marginals (the synthetic answer
without any noise).

Usage: PYTHONPATH=src python experiments/analyst_example.py OUT.csv [RELEASES] [WORKERS]
"""
from __future__ import annotations

import json
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

from unmeasured_counts import datasets
from unmeasured_counts.certificates import (
    certify,
    fission,
    project_to_cone,
    shortest_optimal_direction,
)
from unmeasured_counts.interval import combined, split_direction
from unmeasured_counts.junction_tree import CountLP, prune_scopes
from unmeasured_counts.releases import MSTRelease, TreeRelease, random_tree, run_mst, run_tree

ALPHA, EPSILON, DELTA, TAU, TREES = 0.05, 1.0, 1e-9, 3.0, 10
QUESTION = ("bathing", "cooking", "taking medicine")
HUB = "cooking"


def attributes() -> list[str]:
    return list(json.loads((datasets.DATA_DIR / "nltcs-domain.json").read_text()))


def question_scope(names: list[str]) -> tuple[int, ...]:
    return tuple(sorted(names.index(q) for q in QUESTION))


def design_edges(design: str, names: list[str]) -> tuple[tuple[int, ...], ...]:
    if design in ("star", "question"):
        hub, scope = names.index(HUB), question_scope(names)
        pairs = tuple((min(hub, v), max(hub, v)) for v in range(len(names)) if v != hub)
        return pairs if design == "star" else (*pairs, scope)
    return random_tree(len(names), np.random.default_rng(int(design.split()[1])))


def synthetic_records(release, seed: int) -> np.ndarray:
    """Records drawn from the Private-PGM model fitted to the noisy counts of the release."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import mbi

    names = tuple(f"x{i}" for i in range(len(release.cardinalities)))
    measurements = [mbi.LinearMeasurement(y, tuple(names[v] for v in edge), stddev=release.twoway_stddev)
                    for edge, y in zip(release.edges, release.twoway)]
    if isinstance(release, MSTRelease):
        measurements += [mbi.LinearMeasurement(y, (name,), stddev=release.oneway_stddev)
                         for name, y in zip(names, release.oneway)]
    model = mbi.estimation.MirrorDescent().estimate(
        mbi.Domain(names, release.cardinalities), measurements, iters=2500)
    np.random.seed(seed)  # mbi draws from numpy's global generator
    columns = model.synthetic_data().to_dict()
    return np.stack([columns[name] for name in names], axis=1)


def noiseless_model_count(records: np.ndarray, edges, scopes: list[int], scope: tuple[int, ...]) -> float:
    """Expected count of 1s on scope under the model with the exact marginals of the released
    scopes in ``scopes``, for binary attributes. These scopes connect the target. Those inside
    another one add nothing, and two of the others share at most one attribute, as in a tree."""
    n = len(records)
    used = [edges[i] for i in scopes if not any(set(edges[i]) < set(edges[j]) for j in scopes)]
    attrs = sorted({v for e in used for v in e})
    patterns = (np.arange(2 ** len(attrs))[:, None] >> np.arange(len(attrs))) & 1
    column = {v: patterns[:, i] for i, v in enumerate(attrs)}
    probability = np.ones(len(patterns))
    for edge in used:
        weights = 2 ** np.arange(len(edge))
        table = np.bincount(records[:, list(edge)] @ weights, minlength=2 ** len(edge)) / n
        probability *= table[sum(w * column[v] for w, v in zip(weights, edge))]
    for v in attrs:
        share = np.bincount(records[:, v], minlength=2) / n
        probability /= share[column[v]] ** (sum(v in e for e in used) - 1)
    return float(n * probability[np.all([column[v] == 1 for v in scope], axis=0)].sum())


def binomial_interval(count: int, n: int) -> tuple[float, float]:
    """The 95% interval of an analyst who treats n synthetic records as real."""
    half = norm.isf(ALPHA / 2) * np.sqrt(count * (1 - count / n))
    return count - half, count + half


def make_release(design: str, run: int, data: datasets.Dataset) -> tuple[TreeRelease, int, np.random.Generator]:
    """The release of a design, its seed, which also draws the synthetic records, and the generator
    after the release."""
    seed = zlib.crc32(f"analyst-example-{design}-{run}".encode())
    rng = np.random.default_rng(seed)
    if design == "mst":
        release = run_mst(data.records, data.cardinalities, EPSILON, DELTA, rng)
        if release.compression.cardinalities != data.cardinalities:
            raise ValueError("MST merged a value; the binary NLTCS answers should all be kept")
    else:
        release = run_tree(data.records, data.cardinalities, design_edges(design, attributes()), EPSILON, DELTA, rng)
    return release, seed, rng


def one_release(task: tuple[str, int]) -> dict:
    design, run = task
    warnings.filterwarnings("ignore")
    data = datasets.load("nltcs")
    scope = question_scope(attributes())
    release, seed, rng = make_release(design, run, data)
    edges = release.edges

    table = np.zeros((2,) * len(scope))
    table[(1,) * len(scope)] = 1.0  # 1 = needs help
    kept = prune_scopes(edges, scope)
    model = CountLP(data.cardinalities, edges, scope, table)
    sigma = release.twoway_stddev
    split = fission(release.twoway_vector, sigma, TAU, rng)
    f, g, _, sd_g = split
    low, high = certify(shortest_optimal_direction(model, project_to_cone(model, f)), g, sd_g, ALPHA)
    direction = split_direction(release, model, split)  # SHRINK-3 under MST, FISSION-3 otherwise
    shrink = {}
    if isinstance(release, MSTRelease):
        shrink = dict(zip(("SHRINK-3:low", "SHRINK-3:high"), certify(direction, g, sd_g, ALPHA)))
    combined_low, combined_high = combined(release, scope, (1,) * len(scope), direction, split, ALPHA)
    id_low, id_up = model.identified_interval_at(model.clique_counts(data.records))

    synthetic = synthetic_records(release, seed)
    count, n = int(np.all(synthetic[:, list(scope)] == 1, axis=1).sum()), len(synthetic)
    synthetic_low, synthetic_high = binomial_interval(count, n)
    pairs = sum(any(set(pair) <= set(e) for e in edges) for pair in combinations(scope, 2))
    return {"design": design, "run": run, "truth": data.count(scope, (1,) * len(scope)),
            "synthetic": count, "synthetic:low": synthetic_low, "synthetic:high": synthetic_high,
            "FISSION-3:low": low, "FISSION-3:high": high, **shrink,
            "COMBINED:low": combined_low, "COMBINED:high": combined_high, "id_low": id_low, "id_up": id_up,
            "noiseless": noiseless_model_count(data.records, edges, kept, scope), "question_pairs": pairs,
            "tree": " ".join("-".join(map(str, edge)) for edge in edges)}


def main() -> None:
    out = Path(sys.argv[1])
    releases = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 5
    designs = [f"tree {i}" for i in range(TREES)] + ["star", "mst", "question"]
    with ProcessPoolExecutor(workers) as pool:
        frame = pd.DataFrame(pool.map(one_release, [(d, r) for d in designs for r in range(releases)]))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    def covers(method: str) -> pd.Series:
        return (frame[f"{method}:low"] <= frame.truth) & (frame.truth <= frame[f"{method}:high"])

    summary = frame.assign(synthetic_covers=covers("synthetic"), certificate_covers=covers("COMBINED"))
    print(summary.drop(columns=["run", "tree"]).groupby("design", sort=False).agg(
        {**{c: "median" for c in frame.select_dtypes("number").columns.drop("run")}, "synthetic_covers": "mean",
         "certificate_covers": "mean"}).round(2).to_string())


if __name__ == "__main__":
    main()
