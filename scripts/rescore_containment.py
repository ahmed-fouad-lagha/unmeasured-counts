"""Re-score containment in every committed study at the shared containment tolerance.

The studies scored an interval as containing the identified interval when its
endpoints were within 1e-9 of the identified bounds. Endpoints come from solvers
run to gaps of 1e-8, so a lower endpoint of 1.3e-9 for a bound that is exactly 0
counted as a miss. This script recomputes the coverage columns of each study's
``summary.csv`` from its committed trial files at ``CONTAINMENT_TOLERANCE``
(``experiments/study_tools.py``), which the experiment scripts now also use.

Nothing is simulated or refitted: only endpoints already on disk are compared
with the identified bounds. Before writing anything the script recomputes every
coverage column at the old tolerance and stops unless it reproduces the stored
value exactly, so the rescoring changes nothing but the tolerance. Every changed
entry is recorded, with its old and new value, in
``results/containment_rescoring.json``.

Usage: ``PYTHONPATH=src:experiments python scripts/rescore_containment.py [--check]``
(``--check`` verifies and reports without writing).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from study_tools import CONTAINMENT_TOLERANCE, source_commit

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OLD_TOLERANCE = 1e-9


def identified_bounds() -> dict[tuple[str, str], tuple[float, float, float]]:
    """Truth and identified bounds of each (dataset, target), from the trial files.

    They are population quantities, so every condition of a target must agree.
    """
    bounds: dict[tuple[str, str], tuple[float, float, float]] = {}
    for folder in ("noise_aware_certification/trials", "gaussian_releases/trials"):
        for path in sorted((RESULTS / folder).glob("*.csv.gz")):
            dataset, target = path.name.split("-")[0], "-".join(path.name.split("-")[1:3])
            frame = pd.read_csv(path, usecols=["truth", "identified_lower", "identified_upper"])
            values = frame.iloc[0].to_numpy(dtype=float)
            if not np.all(frame.to_numpy() == values):
                raise RuntimeError(f"{path}: identified bounds vary across releases.")
            known = bounds.setdefault((dataset, target), tuple(values))
            if not np.allclose(known, values, rtol=0, atol=1e-12):
                raise RuntimeError(f"{path}: identified bounds differ from another condition.")
    return bounds


def coverage(lower, upper, failed, truth, id_low, id_up, tolerance):
    point = (lower <= truth + tolerance) & (upper >= truth - tolerance) & ~failed
    whole = (lower <= id_low + tolerance) & (upper >= id_up - tolerance) & ~failed
    return float(point.mean()), float(whole.mean())


def stem(row: pd.Series, epsilon_column: str = "epsilon") -> str:
    return f"{row.dataset}-{row.target}-{row.n}-{row[epsilon_column]:g}"


# study -> (summary file, trial path of a summary row, epsilon column, coverage columns)
STUDIES = {
    "noise_aware_certification": (
        lambda r: f"noise_aware_certification/trials/{stem(r)}.csv.gz", "epsilon"),
    "shared_release_extensions": (
        lambda r: f"shared_release_extensions/trials/{stem(r)}.csv.gz", "epsilon"),
    "gaussian_releases": (
        lambda r: f"gaussian_releases/trials/{stem(r, 'epsilon_equivalent')}.csv.gz",
        "epsilon_equivalent"),
    "reference_adaptation": (
        lambda r: f"reference_adaptation/{r.mechanism}/trials/{stem(r)}.csv.gz", "epsilon"),
    "reference_adaptation_ref": (
        lambda r: f"reference_adaptation_ref/{r.mechanism}/trials/{stem(r)}.csv.gz", "epsilon"),
    "ellipsoid_baseline": (
        lambda r: f"ellipsoid_baseline/{r.mechanism}/trials/{stem(r)}.csv.gz", "epsilon"),
    "parametric_bootstrap": (
        lambda r: f"parametric_bootstrap/{r.mechanism}/trials/{stem(r)}.csv.gz", "epsilon"),
    "finite_population": (
        lambda r: (f"finite_population/trials/{r.mechanism}-{r.dataset}-{r.target}"
                   f"-{r.epsilon:g}.csv.gz"), "epsilon"),
    "scaling": (
        lambda r: f"scaling/trials/{r.extra_attributes}-{r.target}.csv.gz", "epsilon"),
}


def rescore_study(name: str, bounds: dict) -> tuple[pd.DataFrame, list[dict]]:
    trial_path, _ = STUDIES[name]
    summary = pd.read_csv(RESULTS / name / "summary.csv")
    changes: list[dict] = []
    if name == "scaling":
        return rescore_scaling(summary, bounds, changes), changes
    has_point = "point_coverage" in summary
    cache: dict[str, pd.DataFrame] = {}
    for index, row in summary.iterrows():
        path = trial_path(row)
        if path not in cache:
            cache[path] = pd.read_csv(RESULTS / path)
        trials = cache[path]
        method = row.method
        lower = trials[f"{method}:lower"].to_numpy()
        upper = trials[f"{method}:upper"].to_numpy()
        failed = (trials[f"{method}:failed"].to_numpy(dtype=bool)
                  if f"{method}:failed" in trials else np.zeros(len(trials), dtype=bool))
        truth, id_low, id_up = bounds[(row.dataset, row.target)]
        old = coverage(lower, upper, failed, truth, id_low, id_up, OLD_TOLERANCE)
        new = coverage(lower, upper, failed, truth, id_low, id_up, CONTAINMENT_TOLERANCE)
        columns = (["point_coverage"] if has_point else []) + ["identified_set_coverage"]
        values_old = ([old[0]] if has_point else []) + [old[1]]
        values_new = ([new[0]] if has_point else []) + [new[1]]
        for column, before, after in zip(columns, values_old, values_new, strict=True):
            if before != row[column]:
                raise RuntimeError(f"{name} row {index} ({path}, {method}) {column}: stored "
                                   f"{row[column]} but old tolerance gives {before}.")
            if after != before:
                changes.append({"study": name, "file": path, "method": method, "column": column,
                                "old": before, "new": after})
            summary.loc[index, column] = after
    return summary, changes


def rescore_scaling(summary: pd.DataFrame, bounds: dict, changes: list[dict]) -> pd.DataFrame:
    """The scaling study stores one wide row per (size, target) and its own bounds."""
    for index, row in summary.iterrows():
        path = f"scaling/trials/{row.extra_attributes}-{row.target}.csv.gz"
        if not (RESULTS / path).exists():
            raise RuntimeError(f"missing trial file {path}")
        trials = pd.read_csv(RESULTS / path)
        for column in [c for c in summary.columns if c.endswith(":containment")]:
            method = column.split(":")[0]
            if pd.isna(row[column]):
                continue
            lower = trials[f"{method}:lower"].to_numpy()
            upper = trials[f"{method}:upper"].to_numpy()
            failed = trials[f"{method}:failed"].to_numpy(dtype=bool)
            id_low, id_up = row.identified_lower, row.identified_upper
            before = coverage(lower, upper, failed, id_low, id_low, id_up, OLD_TOLERANCE)[1]
            after = coverage(lower, upper, failed, id_low, id_low, id_up, CONTAINMENT_TOLERANCE)[1]
            if before != row[column]:
                raise RuntimeError(f"scaling {path} {column}: stored {row[column]}, "
                                   f"old tolerance gives {before}.")
            if after != before:
                changes.append({"study": "scaling", "file": path, "method": method,
                                "column": "containment", "old": before, "new": after})
            summary.loc[index, column] = after
    return summary


def rescore_private_pgm(bounds: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Private-PGM's point inside the interval, and the FACE-JOINT-KL coverage it quotes."""
    summary = pd.read_csv(RESULTS / "private_pgm_baseline/summary.csv")
    changes: list[dict] = []
    for index, row in summary.iterrows():
        tail = f"{row.dataset}-{row.target}-{row.n}-{row.epsilon:g}.csv.gz"
        estimates = pd.read_csv(RESULTS / f"private_pgm_baseline/{row.mechanism}/trials/{tail}")[
            "PRIVATE-PGM:estimate"].to_numpy()
        _, id_low, id_up = bounds[(row.dataset, row.target)]
        partially_identified = id_up - id_low > OLD_TOLERANCE
        joint = pd.read_csv(RESULTS / f"reference_adaptation/{row.mechanism}/trials/{tail}")
        lower, upper = joint["FACE-UNION-KL:lower"].to_numpy(), joint["FACE-UNION-KL:upper"].to_numpy()
        failed = joint["FACE-UNION-KL:failed"].to_numpy(dtype=bool)
        for column, compute in (
            ("inside_identified_interval", lambda tol: (
                float(np.mean((estimates >= id_low - tol) & (estimates <= id_up + tol)))
                if partially_identified else np.nan)),
            ("face_union_kl_identified_coverage", lambda tol: float(np.mean(
                (lower <= id_low + tol) & (upper >= id_up - tol) & ~failed))),
        ):
            before, after = compute(OLD_TOLERANCE), compute(CONTAINMENT_TOLERANCE)
            stored = row[column]
            if not (before == stored or (np.isnan(before) and pd.isna(stored))):
                raise RuntimeError(f"private_pgm row {index} {column}: stored {stored}, "
                                   f"old tolerance gives {before}.")
            if not (after == before or (np.isnan(after) and np.isnan(before))):
                changes.append({"study": "private_pgm_baseline", "file": tail,
                                "method": "PRIVATE-PGM", "column": column,
                                "old": before, "new": after})
            summary.loc[index, column] = after
    return summary, changes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="verify and report; write nothing")
    args = parser.parse_args()
    bounds = identified_bounds()
    rescored: dict[str, pd.DataFrame] = {}
    changes: list[dict] = []
    for name in STUDIES:
        if not (RESULTS / name / "summary.csv").exists():
            print(f"skip {name}: no summary.csv")
            continue
        rescored[name], study_changes = rescore_study(name, bounds)
        changes += study_changes
    rescored["private_pgm_baseline"], pgm_changes = rescore_private_pgm(bounds)
    changes += pgm_changes

    table = pd.DataFrame(changes)
    if len(table):
        print(table.assign(delta=table.new - table.old).to_string(index=False))
    print(f"{len(table)} coverage entries change; old tolerance reproduced every stored value.")
    if args.check:
        return
    for name, frame in rescored.items():
        frame.to_csv(RESULTS / name / "summary.csv", index=False)
    record = {"old_tolerance": OLD_TOLERANCE, "new_tolerance": CONTAINMENT_TOLERANCE,
              "source_commit": source_commit(), "studies": sorted(rescored),
              "changes": changes}
    (RESULTS / "containment_rescoring.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
