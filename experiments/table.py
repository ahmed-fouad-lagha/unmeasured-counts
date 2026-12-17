"""Main table of the paper from the coverage results: unmeasured targets, coverage of
the identified interval and median excess width relative to the oracle, per dataset.

Usage: python experiments/table.py results/coverage/*_eps1.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

METHODS = ("ORACLE", "FISSION-3", "FISSION-2", "BOX", "DATA-FREE")


def summarize(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    data = data[data["id_low"].notna() & ~data["measured"].astype(bool)]
    width = data["id_up"] - data["id_low"]
    oracle = float(np.median(data["ORACLE:high"] - data["ORACLE:low"] - width))
    rows = []
    for m in METHODS:
        low, high = data[f"{m}:low"], data[f"{m}:high"]
        rows.append({"method": m,
                     "cov": ((low <= data["id_low"] + 1e-6) & (high >= data["id_up"] - 1e-6)).mean(),
                     "cov_truth": ((low <= data["truth"]) & (data["truth"] <= high)).mean(),
                     "excess": float(np.median(high - low - width)) / oracle})
    out = pd.DataFrame(rows).set_index("method")
    out.attrs.update(runs=data["run"].nunique(), cases=len(data), id_width=float(np.median(width)))
    return out


def main():
    for name in sys.argv[1:]:
        table = summarize(Path(name))
        print(f"{Path(name).stem}: {table.attrs['runs']} releases, {table.attrs['cases']} unmeasured "
              f"target-releases, median identified width {table.attrs['id_width']:.0f}")
        print(table.round(3).to_string(), "\n")


if __name__ == "__main__":
    main()
