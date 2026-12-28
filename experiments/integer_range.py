"""Is the identified interval of a tree release attained by datasets of whole records?

The certificates cover the range of the target over nonnegative real histograms with the
released marginals (an LP). Theorem 1 concerns datasets, whose counts are integers. This
script computes the integer range for every tree and unmeasured target in the results of
coverage.py --mechanism tree and compares it with the LP range. Given the results of
analyst_example.py instead, it does the same for the planner's question on every distinct
tree of each design that leaves it unmeasured, including the trees that MST selected.

The paths from the target's attributes to the vertex h where they meet (for a pair, one of
its ends) are the only part of the tree that matters. Along each path, follow the records
that hold the target value: integer flows bounded by the released pair counts that reach
value u of h with a_u records. The other records keep consistent counts, so every such flow
extends to a dataset, and the k groups of sizes a_u among the n_u records with h = u can
overlap in any number from max(0, sum a_u - (k - 1) n_u) to min a_u. The range is the
optimum of a small integer program over the flows. Its solution is rounded and then checked
in integer arithmetic, so a reported end is attained by a dataset.

Usage: PYTHONPATH=src python experiments/integer_range.py OUT.csv WORKERS results/tree_release/*_eps1.csv
       PYTHONPATH=src python experiments/integer_range.py OUT.csv WORKERS results/analyst_example/nltcs.csv
"""
from __future__ import annotations

import sys
from ast import literal_eval
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from analyst_example import attributes, question_scope
from scipy.optimize import Bounds, LinearConstraint, milp

from unmeasured_counts import datasets
from unmeasured_counts.releases import random_tree

TIME_LIMIT = 60.0


def tree_path(edges, start: int, end: int) -> list[int]:
    previous, queue = {start: start}, [start]
    for v in queue:
        for a, b in edges:
            for x, y in ((a, b), (b, a)):
                if x == v and y not in previous:
                    previous[y] = v
                    queue.append(y)
    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return path[::-1]


def meeting_vertex(edges, scope) -> int:
    if len(scope) == 2:
        return scope[1]
    a, b, c = (set(tree_path(edges, scope[i], scope[j])) for i, j in ((0, 1), (0, 2), (1, 2)))
    return (a & b & c).pop()


def integer_end(records, cards, edges, scope, cell, upper: bool) -> tuple[int | None, str]:
    """The largest (or smallest) count over datasets with these pair counts, or None."""
    hub = meeting_vertex(edges, scope)
    q, k = cards[hub], len(scope)
    size = np.bincount(records[:, hub], minlength=q)
    capacity, legs, used = [], [], q  # variables: overlaps t_u, then the flow on each edge
    for v, value in zip(scope, cell):
        path, steps = tree_path(edges, v, hub), []
        for a, b in pairwise(path):
            table = np.bincount(records[:, a] * cards[b] + records[:, b], minlength=cards[a] * cards[b])
            steps.append((used, table.reshape(cards[a], cards[b])))
            capacity.append(table)
            used += table.size
        legs.append((value, steps))

    def arrivals(value, steps):
        """a_u = coefficients @ variables + constant."""
        if not steps:
            return sp.csr_matrix((q, used)), size * (np.arange(q) == value)
        offset, table = steps[-1]
        r, c = np.indices(table.shape)
        return sp.csr_matrix((np.ones(r.size), (c.ravel(), offset + (r * table.shape[1] + c).ravel())),
                             shape=(q, used)), np.zeros(q, dtype=np.int64)

    low, high = np.zeros(used), np.concatenate([size, *capacity]).astype(float)
    balance = []
    for value, steps in legs:
        for i, (offset, table) in enumerate(steps):
            rows, cols = table.shape
            if i == 0:  # every record with the target value starts here, and no other
                start = np.zeros_like(table)
                start[value] = table[value]
                low[offset:offset + table.size] = high[offset:offset + table.size] = start.ravel()
                continue
            before, earlier = steps[i - 1]
            for u in range(rows):  # what enters value u leaves it
                line = sp.lil_matrix((1, used))
                line[0, [before + r * rows + u for r in range(earlier.shape[0])]] = 1
                line[0, [offset + u * cols + c for c in range(cols)]] = -1
                balance.append(line)
    arrive = [arrivals(*leg) for leg in legs]
    overlap = sp.csr_matrix((np.ones(q), (np.arange(q), np.arange(q))), shape=(q, used))
    if upper:
        constraints = [LinearConstraint(overlap - m, -np.inf, c) for m, c in arrive]
    else:
        total = sum(m for m, _ in arrive)
        constraints = [LinearConstraint(overlap - total, sum(c for _, c in arrive) - (k - 1) * size, np.inf)]
    equalities = sp.vstack(balance).tocsr() if balance else None
    if equalities is not None:
        constraints.append(LinearConstraint(equalities, 0, 0))
    objective = np.zeros(used)
    objective[:q] = -1 if upper else 1
    solution = milp(objective, constraints=constraints, integrality=np.ones(used),
                    bounds=Bounds(low, high), options={"time_limit": TIME_LIMIT, "mip_rel_gap": 0.0})
    if solution.status != 0:
        return None, solution.message
    x = np.rint(solution.x).astype(np.int64)
    if np.any(x < low) or np.any(x > high) or (equalities is not None and np.any(equalities @ x != 0)):
        return None, "rounded flow is not feasible"
    a = np.array([np.rint(m @ x).astype(np.int64) + c for m, c in arrive])
    return int((a.min(axis=0) if upper else np.maximum(a.sum(axis=0) - (k - 1) * size, 0)).sum()), ""


def released_target(case: dict, data) -> tuple:
    """The tree, target scope and target cell of a case."""
    if "design" in case:
        edges = tuple(tuple(map(int, edge.split("-"))) for edge in case["tree"].split())
        scope = question_scope(attributes())
        return edges, scope, (1,) * len(scope)
    scope, cell = datasets.targets(data)[case["target"]]
    if scope != literal_eval(case["scope"]):
        raise ValueError("The target does not match the results file")
    return random_tree(len(data.cardinalities), np.random.default_rng(case["tree"])), scope, cell


def check(case: dict) -> dict:
    data = datasets.load(case["dataset"])
    edges, scope, cell = released_target(case, data)
    for upper, end in ((False, "low"), (True, "up")):
        case[f"integer_{end}"], message = integer_end(data.records, data.cardinalities, edges, scope, cell, upper)
        if message:
            case["error"] = message
    return case


def distinct_cases(results: pd.DataFrame) -> pd.DataFrame:
    """One row per tree and unmeasured target; per design and tree for analyst_example.py."""
    if "design" in results:
        results = results[results["id_up"] - results["id_low"] > 0.5]  # the ends are integers up to solver error
        return results.assign(dataset="nltcs").groupby(["dataset", "design", "tree"], sort=False).agg(
            releases=("run", "size"), id_low=("id_low", "first"), id_up=("id_up", "first")).reset_index()
    solved = results[results["id_low"].notna() & ~results["measured"].astype(bool)]
    return solved.drop_duplicates(["dataset", "tree", "target"])[
        ["dataset", "tree", "target", "scope", "id_low", "id_up"]]


def main() -> None:
    out, workers, paths = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3:]
    cases = distinct_cases(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)).to_dict("records")
    with ProcessPoolExecutor(workers) as pool:
        frame = pd.DataFrame(pool.map(check, cases))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    gap = np.maximum((frame.integer_low - frame.id_low).abs(), (frame.integer_up - frame.id_up).abs())
    print(frame.assign(solved=gap.notna(), equal=gap < 1e-3, gap=gap).groupby(
        "design" if "design" in frame else "dataset", sort=False).agg(
        cases=("tree", "size"), solved=("solved", "sum"), equal=("equal", "sum"), largest_gap=("gap", "max")).to_string())


if __name__ == "__main__":
    main()
