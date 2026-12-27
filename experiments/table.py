"""Main table of the paper from the coverage results: unmeasured targets, coverage of
the identified interval with its Monte Carlo standard error, clustered by release (the
targets of one release share its noise), median excess width relative to the oracle, and
the 95th percentile over cases of the excess divided by the oracle's in the same case,
per dataset. Also the interval's width divided by the identified width (median and 90th
percentile over cases with a positive identified width): under coverage.py --mechanism tree
the identified interval is the range of Theorem 1.

Usage: python experiments/table.py results/coverage/*_eps1.csv
       python experiments/table.py results/tree_release/*_eps1.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("ORACLE", "FISSION-3", "FISSION-2", "BOX", "FRECHET", "DATA-FREE")
ADDED = ("NAIVE-REUSE", "ONE-WAY", "SIMULTANEOUS", "SHRINK-3")  # present after coverage.py --reuse-from


def clustered_se(covered: pd.Series, run: pd.Series) -> float:
    """Standard error of a pooled proportion when cases are grouped into independent
    releases: the ratio-estimator formula over per-release sums."""
    per_run = covered.groupby(run).agg(["sum", "size"])
    p, r = covered.mean(), len(per_run)
    resid = per_run["sum"] - p * per_run["size"]
    return float(np.sqrt(r / (r - 1) * (resid ** 2).sum()) / per_run["size"].sum())


def unmeasured_cases(path: Path) -> tuple[pd.DataFrame, int]:
    """Target-releases of an unmeasured target with an identified interval, and the
    number of unmeasured target-releases whose LP or QP failed."""
    data = pd.read_csv(path)
    if "skipped" in data:  # target cell merged away by MST's compression
        data = data[data["skipped"].isna()]
    data = data[~data["measured"].fillna(False).astype(bool)]  # a failed release has no scope
    return data[data["id_low"].notna()], int(data["id_low"].isna().sum())


def excess(data: pd.DataFrame, method: str) -> pd.Series:
    """Width of a method's interval beyond the identified interval."""
    return data[f"{method}:high"] - data[f"{method}:low"] - (data["id_up"] - data["id_low"])


def summarize(path: Path) -> pd.DataFrame:
    data, failed = unmeasured_cases(path)
    width = data["id_up"] - data["id_low"]
    oracle = float(np.median(excess(data, "ORACLE")))
    rows = []
    methods = (*METHODS, *(m for m in ADDED if f"{m}:low" in data))
    for m in methods:
        low, high = data[f"{m}:low"], data[f"{m}:high"]
        relative = ((high - low) / width)[width > 0.5]  # identified ends are integers up to solver error
        covered = (low <= data["id_low"] + 1e-6) & (high >= data["id_up"] - 1e-6)
        rows.append({"method": m,
                     "cov": covered.mean(),
                     "cov_se": clustered_se(covered, data["run"]),
                     "cov_truth": ((low <= data["truth"]) & (data["truth"] <= high)).mean(),
                     "excess": float(np.median(excess(data, m))) / oracle,
                     "excess_p95": float(np.percentile(excess(data, m) / excess(data, "ORACLE"), 95)),
                     "width": float(relative.median()), "width_p90": float(relative.quantile(0.9))})
    out = pd.DataFrame(rows).set_index("method")
    out.attrs.update(runs=data["run"].nunique(), cases=len(data), failed=failed,
                     id_width=float(np.median(width)),
                     # wall-clock seconds per release (MST) and per target (all methods of coverage.METHODS)
                     mst_seconds=float(data.groupby("run")["mst_seconds"].first().median()),
                     method_seconds=float(data["method_seconds"].median()),
                     method_seconds_max=float(data["method_seconds"].max()),
                     cells=float(data["cells"].median()))
    return out


def main():
    for name in sys.argv[1:]:
        table = summarize(Path(name))
        print(f"{Path(name).stem}: {table.attrs['runs']} releases, {table.attrs['cases']} unmeasured "
              f"target-releases ({table.attrs['failed']} failed), "
              f"median identified width {table.attrs['id_width']:.0f}")
        print(f"time: MST release {table.attrs['mst_seconds']:.1f} s (median); all methods per target "
              f"{table.attrs['method_seconds']:.2f} s (median), {table.attrs['method_seconds_max']:.1f} s (max); "
              f"junction-tree cells {table.attrs['cells']:.0f} (median)")
        print(table.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
