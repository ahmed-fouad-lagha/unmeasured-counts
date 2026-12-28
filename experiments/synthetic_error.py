"""How far synthetic counts are from the true ones, for all fifty NLTCS targets.

The releases and the synthetic records are those of analyst_example.py for the ten random trees and
MST, so the planner's question can be compared with the other targets. A target is measured when a
released table contains it. Each row is one target in one release: its true count, its count in the
synthetic records and the 95% binomial interval of an analyst who treats them as real.

``summary`` reports, over the unmeasured cases, the median over releases of the relative error
|synthetic - true| / true for every target, where the planner's question ranks among the three-way
targets, and how often the binomial interval contains the true count.

Usage: PYTHONPATH=src python experiments/synthetic_error.py OUT.csv [RELEASES] [WORKERS]
       PYTHONPATH=src python experiments/synthetic_error.py summary OUT.csv
"""
from __future__ import annotations

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from analyst_example import (
    TREES,
    attributes,
    binomial_interval,
    make_release,
    question_scope,
    synthetic_records,
)

from unmeasured_counts import datasets


def one_release(task: tuple[str, int]) -> list[dict]:
    design, run = task
    warnings.filterwarnings("ignore")
    data = datasets.load("nltcs")
    release, seed, _ = make_release(design, run, data)
    synthetic = synthetic_records(release, seed)
    rows = []
    for index, (scope, cell) in enumerate(datasets.targets(data)):
        count = int(np.all(synthetic[:, list(scope)] == cell, axis=1).sum())
        low, high = binomial_interval(count, len(synthetic))
        rows.append({"design": design, "run": run, "target": index, "scope": scope, "cell": cell,
                     "measured": any(set(scope) <= set(edge) for edge in release.edges),
                     "truth": data.count(scope, cell), "synthetic": count,
                     "synthetic:low": low, "synthetic:high": high})
    return rows


def summary(path: Path) -> None:
    data = pd.read_csv(path)
    data = data[~data["measured"]]
    data = data.assign(design=np.where(data["design"] == "mst", "MST", "random trees"),
                       attributes=data["scope"].str.count(",") + 1,
                       error=(data["synthetic"] - data["truth"]).abs() / data["truth"],
                       covered=(data["synthetic:low"] <= data["truth"]) & (data["truth"] <= data["synthetic:high"]))
    question = str(question_scope(attributes()))
    for (design, k), cases in data.groupby(["design", "attributes"]):
        targets = cases.groupby("target").agg(error=("error", "median"), scope=("scope", "first"),
                                              covered=("covered", "mean"))
        quartiles = targets["error"].quantile([0, 0.25, 0.5, 0.75, 1]).round(3).tolist()
        print(f"{design}, {k} attributes: {len(targets)} targets, {len(cases)} cases, "
              f"binomial interval contains the count in {cases['covered'].mean():.1%} of the cases, "
              f"in no release for {(targets['covered'] == 0).sum()} targets; "
              f"relative error by target (min, quartiles, max) {quartiles}")
        planner = targets[targets["scope"] == question]
        if len(planner):
            error = planner["error"].iloc[0]
            print(f"  planner's question: error {error:.3f}, rank {int((targets['error'] > error).sum()) + 1} "
                  f"of {len(targets)}")


def main() -> None:
    if sys.argv[1] == "summary":
        summary(Path(sys.argv[2]))
        return
    out = Path(sys.argv[1])
    releases = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    designs = ["mst", *(f"tree {i}" for i in range(TREES))]
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 5) as pool:
        rows = [row for part in pool.map(one_release, [(d, r) for d in designs for r in range(releases)])
                for row in part]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    summary(out)


if __name__ == "__main__":
    main()
