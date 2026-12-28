"""Main table of the paper from the coverage results, per dataset, on unmeasured targets.

- cov, cov_se: coverage of the identified interval and its Monte Carlo standard error, clustered
  by release (the targets of one release share its noise); cov_truth: coverage of the true count.
- excess: the excess width of the interval divided by the oracle's reference excess in the same
  case (its expected excess, with the lower end at most the identified lower bound), median and 90th percentile over cases. The divisor has no noise, so every case has its own
  ratio, and that of the ORACLE itself varies around 1.
- width: the interval's width divided by the identified width, median and 90th percentile over cases
  with a positive identified width. Under coverage.py --mechanism tree the identified interval is the
  range of Theorem 1.
The _lo and _hi columns are 95% intervals of the medians that resample releases and targets.

Usage: python experiments/table.py results/coverage/*_eps1.csv
       python experiments/table.py results/tree_release/*_eps1.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("ORACLE", "FISSION-3", "FISSION-2", "BOX", "FRECHET", "DATA-FREE")
BOOTSTRAP = 1000
ADDED = ("NAIVE-REUSE", "ONE-WAY", "SIMULTANEOUS", "SHRINK-3", "COMBINED")  # present after coverage.py --reuse-from


def clustered_se(covered: pd.Series, run: pd.Series) -> float:
    """Standard error of a pooled proportion when cases are grouped into independent
    releases: the ratio-estimator formula over per-release sums."""
    per_run = covered.groupby(run).agg(["sum", "size"])
    p, r = covered.mean(), len(per_run)
    resid = per_run["sum"] - p * per_run["size"]
    return float(np.sqrt(r / (r - 1) * (resid ** 2).sum()) / per_run["size"].sum())


def too_large(path: Path) -> float:
    """Share of the target-releases with an unmeasured target that still exists after the
    compression that coverage.py skipped for the size of their junction tree."""
    data = pd.read_csv(path)
    data = data[~data["measured"].fillna(False).astype(bool)]
    if "skipped" not in data:
        return 0.0
    return float((data["skipped"] == "junction tree too large").sum() / (data["skipped"] != "merged value").sum())


def unmeasured_cases(path: Path) -> tuple[pd.DataFrame, int]:
    """Target-releases of an unmeasured target with an identified interval, and the
    number of unmeasured target-releases whose LP or QP failed."""
    data = pd.read_csv(path)
    if "skipped" in data:  # cell merged away by MST's compression, or junction tree too large
        data = data[data["skipped"].isna()]
    data = data[~data["measured"].fillna(False).astype(bool)]  # a failed release has no scope
    return data[data["id_low"].notna()], int(data["id_low"].isna().sum())


def excess(data: pd.DataFrame, method: str) -> pd.Series:
    """Width of a method's interval beyond the identified interval."""
    return data[f"{method}:high"] - data[f"{method}:low"] - (data["id_up"] - data["id_low"])


def relative_excess(data: pd.DataFrame, method: str) -> pd.Series:
    """Excess width divided by the oracle's reference excess in the same case."""
    return excess(data, method) / (data["oracle_excess_low"] + data["oracle_excess_high"])


def median_intervals(values: pd.DataFrame, data: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """95% intervals [low, high] of the medians of the columns of ``values``, one row per case of
    ``data``. Releases and targets are resampled independently, and a case counts as often as its
    release times its target is drawn (Owen's pigeonhole bootstrap): the targets of a release
    share its noise, and the cases of a target share its difficulty."""
    run, target = (pd.factorize(data.loc[values.index, key])[0] for key in ("run", "target"))
    array, draws = values.to_numpy(), np.full((BOOTSTRAP, values.shape[1]), np.nan)
    for i in range(BOOTSTRAP):
        weight = np.ones(len(array), dtype=np.int64)
        for group in (run, target):
            size = group.max() + 1
            weight *= np.bincount(rng.integers(size, size=size), minlength=size)[group]
        if weight.any():
            draws[i] = np.median(np.repeat(array, weight, axis=0), axis=0)
    return np.nanpercentile(draws, [2.5, 97.5], axis=0).T


def summarize(path: Path) -> pd.DataFrame:
    data, failed = unmeasured_cases(path)
    width = data["id_up"] - data["id_low"]
    rows = []
    methods = [*METHODS, *(m for m in ADDED if f"{m}:low" in data)]
    ratios = pd.DataFrame({m: relative_excess(data, m) for m in methods})
    wide = width > 0.5  # identified ends are integers up to solver error
    widths = pd.DataFrame({m: (data[f"{m}:high"] - data[f"{m}:low"]) / width for m in methods})[wide]
    rng = np.random.default_rng(0)
    ratio_ends, width_ends = median_intervals(ratios, data, rng), median_intervals(widths, data, rng)
    for k, m in enumerate(methods):
        low, high = data[f"{m}:low"], data[f"{m}:high"]
        covered = (low <= data["id_low"] + 1e-6) & (high >= data["id_up"] - 1e-6)
        rows.append({"method": m,
                     "cov": covered.mean(),
                     "cov_se": clustered_se(covered, data["run"]),
                     "cov_truth": ((low <= data["truth"]) & (data["truth"] <= high)).mean(),
                     "excess": ratios[m].median(), "excess_lo": ratio_ends[k, 0],
                     "excess_hi": ratio_ends[k, 1], "excess_p90": ratios[m].quantile(0.9),
                     "width": widths[m].median(), "width_lo": width_ends[k, 0],
                     "width_hi": width_ends[k, 1], "width_p90": widths[m].quantile(0.9)})
    out = pd.DataFrame(rows).set_index("method")
    out.attrs.update(runs=data["run"].nunique(), cases=len(data), failed=failed, too_large=too_large(path),
                     id_width=float(np.median(width)),
                     # wall-clock seconds per release (MST) and per target (all methods of coverage.METHODS)
                     mst_seconds=float(data.groupby("run")["mst_seconds"].first().median()),
                     method_seconds=float(data["method_seconds"].median()),
                     method_seconds_max=float(data["method_seconds"].max()),
                     cells=float(data["cells"].median()))
    return out


def main():
    pd.set_option("display.width", 200)
    for name in sys.argv[1:]:
        table = summarize(Path(name))
        print(f"{Path(name).stem}: {table.attrs['runs']} releases, {table.attrs['cases']} unmeasured "
              f"target-releases ({table.attrs['failed']} failed, {table.attrs['too_large']:.1%} skipped for size), "
              f"median identified width {table.attrs['id_width']:.0f}")
        print(f"time: MST release {table.attrs['mst_seconds']:.1f} s (median); all methods per target "
              f"{table.attrs['method_seconds']:.2f} s (median), {table.attrs['method_seconds_max']:.1f} s (max); "
              f"junction-tree cells {table.attrs['cells']:.0f} (median)")
        print(table.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
