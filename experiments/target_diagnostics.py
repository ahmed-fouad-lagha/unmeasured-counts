"""Upper-end efficiency by target and endpoint misses by identified lower bound.

Usage: python experiments/target_diagnostics.py OUT_DIR results/coverage/*_eps1.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from table import METHODS, unmeasured_cases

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    data = pd.concat([unmeasured_cases(path)[0] for path in sorted(args.inputs)], ignore_index=True)
    efficiency = pd.DataFrame(target_efficiency(data, np.random.default_rng(0)))
    misses = pd.DataFrame(endpoint_misses(data))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    efficiency.to_csv(args.out_dir / "target_efficiency.csv", index=False)
    misses.to_csv(args.out_dir / "endpoint_misses.csv", index=False)


if __name__ == "__main__":
    main()
