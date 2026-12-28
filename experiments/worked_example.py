"""The worked example of the paper (Section 5.7): the planner's question with two released tables.

NLTCS restricted to bathing, cooking and taking medicine, with the noisy pair tables (bathing,
cooking) and (cooking, taking medicine) at epsilon = 1. Prints the exact and noisy counts, the two
halves of the split, the weights of the two certificates, and the intervals FISSION-3, FRECHET and
COMBINED. The privacy noise has seed 0 and the split seed 1. The same intervals follow for a second
question, bathing and taking medicine, which no released pair contains.

Usage: PYTHONPATH=src python experiments/worked_example.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from analyst_example import QUESTION, attributes, question_scope

from unmeasured_counts import datasets
from unmeasured_counts.certificates import certify, fission
from unmeasured_counts.interval import TAU, combined, count_interval, frechet, split_direction
from unmeasured_counts.junction_tree import CountLP
from unmeasured_counts.releases import run_tree

ALPHA, EPSILON, DELTA, SPLIT_SEED = 0.05, 1.0, 1e-9, 1
EDGES, SCOPE, CELL = ((0, 1), (1, 2)), (0, 1, 2), (1, 1, 1)


def main() -> None:
    names = attributes()
    records = datasets.load("nltcs").records[:, list(question_scope(names))]
    if tuple(names[v] for v in question_scope(names)) != QUESTION:
        raise ValueError("The attributes are not in the order of the question")
    release = run_tree(records, (2, 2, 2), EDGES, EPSILON, DELTA, np.random.default_rng(0))
    y, sigma = release.twoway_vector, release.twoway_stddev
    table = np.zeros((2, 2, 2))
    table[CELL] = 1.0
    model = CountLP((2, 2, 2), EDGES, SCOPE, table)
    counts = model.clique_counts(records)
    split = fission(y, sigma, TAU, np.random.default_rng(SPLIT_SEED))
    f, g, sd_f, sd_g = split
    direction = split_direction(release, model, split)
    rows = [f"{QUESTION[a]} {i}, {QUESTION[b]} {j}" for a, b in EDGES for i in range(2) for j in range(2)]
    print(pd.DataFrame({"exact": model.A @ counts, "y": y, "f": f, "g": g, "lower": direction.lower,
                        "upper": direction.upper}, index=rows).round(3).to_string())
    print(f"\nsigma {sigma:.2f}, sd of f {sd_f:.2f}, sd of g {sd_g:.2f}")
    print("norms of the weights", np.linalg.norm(direction.lower).round(3), np.linalg.norm(direction.upper).round(3))
    print("weighted sums of g", (direction.lower @ g).round(1), (direction.upper @ g).round(1))
    print("true count", int(np.all(records == CELL, axis=1).sum()))
    intervals = {"identified": model.identified_interval_at(counts), "FISSION-3": certify(direction, g, sd_g, ALPHA),
                 "FISSION-3 at half": certify(direction, g, sd_g, ALPHA / 2),
                 "FRECHET at half": frechet(release, SCOPE, CELL, ALPHA / 2),
                 "COMBINED": combined(release, SCOPE, CELL, direction, split, ALPHA)}
    if intervals["COMBINED"] != count_interval(release, SCOPE, CELL, SPLIT_SEED, ALPHA):
        raise RuntimeError("count_interval gives another result")
    for name, (low, high) in intervals.items():
        print(f"{name:18s} {low:9.2f} {high:9.2f}")

    scope, cell = (0, 2), (1, 1)
    table = np.zeros((2, 2))
    table[cell] = 1.0
    model = CountLP((2, 2, 2), EDGES, scope, table)
    ones = records[:, list(scope)].sum(axis=0)
    intervals = {"one-way counts": (max(0, ones.sum() - len(records)), ones.min()),
                 "identified": model.identified_interval_at(model.clique_counts(records)),
                 "FISSION-3 at half": certify(split_direction(release, model, split), g, sd_g, ALPHA / 2),
                 "FRECHET at half": frechet(release, scope, cell, ALPHA / 2),
                 "COMBINED": count_interval(release, scope, cell, SPLIT_SEED, ALPHA)}
    print(f"\n{QUESTION[0]} and {QUESTION[2]}: true count", int(np.all(records[:, list(scope)] == cell, axis=1).sum()))
    for name, (low, high) in intervals.items():
        print(f"{name:18s} {low:9.2f} {high:9.2f}")


if __name__ == "__main__":
    main()
