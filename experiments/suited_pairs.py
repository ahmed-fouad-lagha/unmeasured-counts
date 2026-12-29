"""Tables suited to the question, for the 25 three-way targets of every dataset.

Every design measures all its tables with the same total budget, epsilon = 1. The first five are made
for one target; the last serves all of them with one release:

- pairs 0, 1, 2   a tree through two of the three pairs of the target. The attribute that the two
                  pairs share is also paired with every other attribute.
- three pairs     tree 0 and the third pair of the target. The three pairs form a loop, so this
                  design is no tree.
- own table       tree 0 and the three-way table of the target, which then is measured.
- every pair      all pairs of attributes. The certificates use the three pairs of the target.

Each row is one release: the identified interval of the target, its true count and COMBINED.

``summary`` compares the designs with the random trees and MST in the saved releases of
coverage.py. For every target it takes the share of releases in which an interval is narrower than
the true count, and the median ratio of its width to the true count, and reports the mean share and
the median ratio over the targets. The relative width is the width divided by the width of the
identified interval, median over the cases in which the latter is positive. "best two pairs" takes for every target the pairs with the
narrowest identified interval. They are found with the true data, so they show what is possible;
"any two pairs" averages over the three choices, which needs no data. The saved MST releases
skip some targets every time, because a value is merged or the junction tree is too large; with
``common``, all rows use only the targets that the MST row contains.

Usage: PYTHONPATH=src python experiments/suited_pairs.py OUT.csv RELEASES [WORKERS]
       PYTHONPATH=src python experiments/suited_pairs.py summary OUT.csv [common]
"""
from __future__ import annotations

import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from table import clustered_se, unmeasured_cases

from unmeasured_counts import datasets
from unmeasured_counts.interval import count_interval, tables_inside
from unmeasured_counts.junction_tree import CountLP, Scope
from unmeasured_counts.releases import run_tree

ALPHA, EPSILON, DELTA = 0.05, 1.0, 1e-9
DATASETS = ("titanic", "nltcs", "adult", "fire", "msnbc")
RESULTS = Path(__file__).resolve().parent.parent / "results"


def designs(scope: Scope, attributes: int) -> dict[str, tuple[Scope, ...]]:
    """The released scopes of every design for a three-way target."""
    trees = [tuple((min(hub, v), max(hub, v)) for v in range(attributes) if v != hub) for hub in scope]
    third = next(pair for pair in combinations(sorted(scope), 2) if pair not in trees[0])
    return {**{f"pairs {i}": tree for i, tree in enumerate(trees)},
            "three pairs": (*trees[0], third), "own table": (*trees[0], tuple(scope)),
            "every pair": tuple(combinations(range(attributes), 2))}


def one_design(task: tuple[str, int, str, int]) -> list[dict]:
    name, index, design, releases = task
    warnings.filterwarnings("ignore")
    data = datasets.load(name)
    scope, cell = datasets.targets(data)[index]
    scopes = designs(scope, len(data.cardinalities))[design]
    table = np.zeros(tuple(data.cardinalities[v] for v in scope))
    table[tuple(cell)] = 1.0
    inside = [s for s in scopes if set(s) <= set(scope)]  # the others do not narrow the range
    model = CountLP(data.cardinalities, inside, scope, table)
    id_low, id_up = model.identified_interval_at(model.clique_counts(data.records))
    rows = []
    for run in range(releases):
        made_for = "all" if design == "every pair" else index  # targets that share the release
        seed, split_seed = (zlib.crc32(f"suited-pairs-{name}-{made_for}-{design}-{run}{part}".encode())
                            for part in ("", "-split"))
        release = run_tree(data.records, data.cardinalities, scopes, EPSILON, DELTA, np.random.default_rng(seed))
        if design == "every pair":
            release = tables_inside(release, scope)
        low, high = count_interval(release, scope, cell, split_seed, ALPHA)
        rows.append({"dataset": name, "target": index, "design": design, "run": run,
                     "truth": data.count(scope, cell), "id_low": id_low, "id_up": id_up,
                     "COMBINED:low": low, "COMBINED:high": high})
    return rows


def summary(path: Path, common: bool = False) -> pd.DataFrame:
    """Table 7; with ``common``, every row uses only the targets of the MST row."""
    suited = pd.read_csv(path)
    rows = []
    for name in DATASETS:
        own = suited[suited["dataset"] == name]
        two = own[own["design"].str.startswith("pairs")]
        width = (two["id_up"] - two["id_low"]).groupby([two["target"], two["design"]]).first()
        best = set(width.groupby("target").idxmin())
        cases = {}
        for design, folder in (("random trees", "tree_release"), ("MST", "coverage")):
            saved, _ = unmeasured_cases(RESULTS / folder / f"{name}_eps1.csv")
            cases[design] = saved[saved["target"].isin(own["target"])]
        cases["any two pairs"] = two
        cases["best two pairs"] = two[[key in best for key in zip(two["target"], two["design"])]]
        cases |= {design: own[own["design"] == design] for design in ("three pairs", "own table", "every pair")}
        for design, d in cases.items():
            if common:
                d = d[d["target"].isin(cases["MST"]["target"])]
            low, high = d["COMBINED:low"], d["COMBINED:high"]
            covered = (low <= d["id_low"] + 1e-6) & (d["id_up"] - 1e-6 <= high)
            identified = d["id_up"] - d["id_low"]
            open_cases = identified > 1e-6
            by_target = pd.DataFrame({"target": d["target"], "identified": identified / d["truth"],
                                      "certified": (high - low) / d["truth"]}).groupby("target")
            rows.append({"dataset": name, "design": design, "targets": by_target.ngroups, "cases": len(d),
                         "coverage": covered.mean(), "se": clustered_se(covered, d["target"]),
                         "relative width": ((high - low) / identified)[open_cases].median(),
                         **{f"{kind} below count": by_target[kind].apply(lambda r: (r < 1).mean()).mean()
                            for kind in ("identified", "certified")},
                         **{f"{kind} width / count": by_target[kind].median().median()
                            for kind in ("identified", "certified")}})
    return pd.DataFrame(rows)


def main() -> None:
    if sys.argv[1] == "summary":
        table = summary(Path(sys.argv[2]), common="common" in sys.argv[3:])
        for value in table.columns[2:]:
            wide = table.pivot(index="design", columns="dataset", values=value)
            print(f"\n{value}\n{wide.loc[table['design'].unique(), list(DATASETS)].round(3).to_string()}")
        return
    out, releases = Path(sys.argv[1]), int(sys.argv[2])
    tasks = []
    for name in DATASETS:
        data = datasets.load(name)
        for index, (scope, _) in enumerate(datasets.targets(data)):
            if len(scope) == 3:
                size = int(np.prod([data.cardinalities[v] for v in scope]))
                tasks += [(size, design in ("three pairs", "every pair"), (name, index, design, releases))
                          for design in designs(scope, len(data.cardinalities))]
    tasks.sort(key=lambda task: task[:2], reverse=True)  # the slowest first
    rows = []
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 5) as pool:
        for done in as_completed([pool.submit(one_design, task) for _, _, task in tasks]):
            rows += done.result()
            pd.DataFrame(rows).sort_values(["dataset", "target", "design", "run"]).to_csv(out, index=False)


if __name__ == "__main__":
    main()
