"""Upper-end efficiency by target, endpoint misses by identified lower bound, and naive reuse
on the interior and boundary cases of results/boundary (experiments/boundary.py).

With --two-way, instead compare, for each unmeasured target of one dataset, the width
left by the selected trees with the width left by all two-way marginals. MST's selection
reads all of them, so the second is an upper bound on Delta_T of Theorem 1 (it is the
linear relaxation over the full domain, so the domain must be small: NLTCS).

Usage: python experiments/target_diagnostics.py OUT_DIR results/coverage/*_eps1.csv
       PYTHONPATH=src python experiments/target_diagnostics.py OUT_DIR results/coverage/nltcs_eps1.csv --two-way
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from table import METHODS, clustered_se, excess, unmeasured_cases

BOOTSTRAP = 2000
TOLERANCE = 1e-6


def target_efficiency(data: pd.DataFrame, rng: np.random.Generator) -> list[dict]:
    rows = []
    for (dataset, target), group in data.groupby(["dataset", "target"]):
        # Within a fixed target, each row belongs to a different release.
        if not group["run"].is_unique:
            raise ValueError(f"{dataset} target {target}: duplicate releases")
        excess = group[["FISSION-3:high", "ORACLE:high"]].sub(group["id_up"], axis=0).to_numpy()
        fission, oracle = np.median(excess, axis=0)
        if oracle <= 0:
            raise ValueError(f"{dataset} target {target}: nonpositive median oracle excess")
        low = high = np.nan
        if len(group) > 1:
            pick = rng.integers(len(group), size=(BOOTSTRAP, len(group)))
            draws = np.median(excess[pick], axis=1)
            if (draws[:, 1] <= 0).any():
                raise ValueError(f"{dataset} target {target}: nonpositive bootstrap denominator")
            low, high = np.quantile(draws[:, 0] / draws[:, 1], [.025, .975])
        rows.append({"dataset": dataset, "target": target, "scope": group["scope"].iloc[0],
                     "releases": len(group), "fission_median": fission, "oracle_median": oracle,
                     "ratio": fission / oracle, "ci_low": low, "ci_high": high})
    return rows


def endpoint_misses(data: pd.DataFrame) -> list[dict]:
    zero = data["id_low"].abs() <= TOLERANCE
    rows = []
    for (dataset, lower_zero), group in data.groupby(["dataset", zero]):
        for method in METHODS:
            lower = group[f"{method}:low"] > group["id_low"] + TOLERANCE
            upper = group[f"{method}:high"] < group["id_up"] - TOLERANCE
            rows.append({"dataset": dataset, "lower_zero": lower_zero, "method": method,
                         "releases": group["run"].nunique(), "cases": len(group),
                         "lower_misses": lower.sum(), "upper_misses": upper.sum(),
                         "lower_rate": lower.mean(), "upper_rate": upper.mean()})
    return rows


def naive_reuse(data: pd.DataFrame, flags: pd.DataFrame) -> list[dict]:
    """Coverage and excess width of naive reuse and fission-3, by whether a released cell
    that constrains the target is zero (boundary) or not (interior)."""
    merged = data.merge(flags[["dataset", "run", "target", "cells_zero"]],
                        on=["dataset", "run", "target"], validate="one_to_one")
    if len(merged) != len(data):
        raise ValueError("results/boundary does not match the coverage results")
    rows = []
    for dataset, cases in merged.groupby("dataset"):
        zero = cases["cells_zero"] > 0
        for name, part in (("all", cases), ("interior", cases[~zero]), ("boundary", cases[zero])):
            if part.empty:
                continue
            row = {"dataset": dataset, "cases_in": name, "releases": part["run"].nunique(), "cases": len(part)}
            for method in ("NAIVE-REUSE", "FISSION-3"):
                covered = ((part[f"{method}:low"] <= part["id_low"] + TOLERANCE)
                           & (part[f"{method}:high"] >= part["id_up"] - TOLERANCE))
                by_target = covered.groupby(part["target"]).mean()
                row |= {f"{method}:coverage": covered.mean(),
                        f"{method}:se": clustered_se(covered, part["run"]),
                        f"{method}:worst_target": by_target.min(),
                        f"{method}:excess": excess(part, method).median() / excess(part, "ORACLE").median()}
            rows.append(row)
    return rows


def two_way_interval(task: tuple[str, int]) -> tuple[float, float]:
    """Range of a target over nonnegative tables with the dataset's two-way marginals."""
    import scipy.sparse as sp
    from scipy.optimize import linprog

    from private_structural_identification import datasets

    name, target = task
    data = datasets.load(name)
    scope, cell = datasets.targets(data)[target]
    if len(scope) <= 2:  # the target is itself a cell of a two-way marginal
        return (float(data.count(scope, cell)),) * 2
    cards = data.cardinalities
    cells = np.indices(cards).reshape(len(cards), -1)
    counts = np.bincount(np.ravel_multi_index(tuple(data.records.T), cards), minlength=cells.shape[1])
    # The total and the one- and two-way cells without each attribute's last value: the
    # other cells follow from these, so the equations have no redundant rows.
    values = [[cells[a] == v for v in range(q - 1)] for a, q in enumerate(cards)]
    rows = [np.ones(cells.shape[1], dtype=bool), *(row for attribute in values for row in attribute)]
    rows += [u & v for a, b in combinations(values, 2) for u in a for v in b]
    A = sp.csr_matrix(np.array(rows, dtype=np.float64))
    c = np.all(cells[list(scope)] == np.asarray(cell)[:, None], axis=0).astype(np.float64)
    low, up = (linprog(sign * c, A_eq=A, b_eq=A @ counts, bounds=(0, None), method="highs-ds")
               for sign in (1, -1))
    if not (low.success and up.success):
        raise RuntimeError(f"{name} target {target}: {low.message} / {up.message}")
    return float(low.fun), float(-up.fun)


def two_way_widths(data: pd.DataFrame, workers: int = 3) -> pd.DataFrame:
    dataset = data["dataset"].iloc[0]
    data = data.assign(width=data["id_up"] - data["id_low"],
                       fission=data["FISSION-3:high"] - data["FISSION-3:low"])
    table = data.groupby("target").agg(scope=("scope", "first"), truth=("truth", "first"),
                                       releases=("run", "nunique"), tree_width=("width", "median"),
                                       fission_width=("fission", "median")).reset_index()
    with ProcessPoolExecutor(workers) as pool:
        ends = list(pool.map(two_way_interval, [(dataset, int(t)) for t in table["target"]]))
    table["two_way_low"], table["two_way_up"] = np.round(ends, 6).T
    table["two_way_width"] = table["two_way_up"] - table["two_way_low"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--two-way", action="store_true")
    args = parser.parse_args()
    if args.two_way and len(args.inputs) != 1:
        parser.error("--two-way takes the coverage results of one dataset")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.two_way:
        widths = two_way_widths(unmeasured_cases(args.inputs[0])[0])
        widths.to_csv(args.out_dir / "two_way_widths.csv", index=False)
        print(widths.round(1).to_string(index=False))
        return
    data = pd.concat([unmeasured_cases(path)[0] for path in sorted(args.inputs)], ignore_index=True)
    efficiency = pd.DataFrame(target_efficiency(data, np.random.default_rng(0)))
    misses = pd.DataFrame(endpoint_misses(data))
    flags = pd.concat([pd.read_csv(path.parents[1] / "boundary" / path.name)
                       .assign(dataset=path.stem.split("_")[0]) for path in args.inputs])
    reuse = pd.DataFrame(naive_reuse(data, flags))
    efficiency.to_csv(args.out_dir / "target_efficiency.csv", index=False)
    misses.to_csv(args.out_dir / "endpoint_misses.csv", index=False)
    reuse.to_csv(args.out_dir / "naive_reuse.csv", index=False)
    print(reuse.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
