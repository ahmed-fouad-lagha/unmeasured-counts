"""Scaling study: certification on nested Adult domains from 216 to 124,416 states.

The five-variable Adult benchmark is extended one attribute at a time with sex,
race, age, work class, native country, capital gain, and capital loss, coded from
the same raw file. Each added attribute enters the workload through its one-way
marginal and its two-way marginal with income, so the number of scopes grows
with the domain and the noise scale grows with it, as the privacy accounting
requires. The targets are the benchmark's Adult-T1 and Adult-T2 events, embedded
in every domain, so their true values are unchanged across sizes.

For each domain size one condition is run (Laplace, n = 2000, epsilon = 1):

- offline, before any certification data: FACE-JOINT-KL candidates for T2 from
  the uniform reference and 300 Dirichlet(1) product references; for T1, which is
  globally point-identified, the single exact representation (K = 1);
- online, on 200 seeded releases: BOX-CP, FACE-KL (uniform reference), and
  FACE-JOINT-KL, with wall-clock time per release.

Direction selection is run with ``allow_inaccurate=True``: reduced-accuracy
conic solves are accepted because every returned pair is repaired to exact dual
feasibility and checked against the reference LPs, so coverage is unaffected.
Selection failures are recorded, and BOX-CP is still evaluated at that size.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
from cvxpy.error import SolverError

from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.domains import Domain
from private_structural_identification.noise_aware import (
    candidate_dual_directions,
    find_noise_aware_dual_directions,
)
from private_structural_identification.real_data import load_adult_benchmark
from private_structural_identification.sampling import (
    box_confidence_region,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import intersected_endpoints
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.workloads import marginal_operator

from study_tools import CONTAINMENT_TOLERANCE, clip, source_commit

ROOT = Path(__file__).resolve().parents[1]
RAW_COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
BASE_CATEGORIES = {
    "education": ["LessThanHS", "HSgrad", "SomeCollege", "BachelorsPlus"],
    "marital_status": ["Married", "NeverMarried", "SeparatedDivorced"],
    "occupation": ["WhiteCollar", "BlueCollar", "ServiceOther"],
    "hours_per_week": ["PartTime", "FullTime", "OverTime"],
    "income": ["<=50K", ">50K"],
}
INCOME = 4
EXTRA_ATTRIBUTES = 7
SAMPLE_SIZE = 2000
EPSILON = 1.0
REPLICATES = 200
NUM_REFERENCES = 300
CONCENTRATION = 1.0
SOURCE_PATHS = (
    "experiments/18_scaling.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/noise_aware.py",
    "src/private_structural_identification/target_aware.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/bounds.py",
    "src/private_structural_identification/workloads.py",
    "src/private_structural_identification/real_data.py",
    "src/private_structural_identification/seeding.py",
)


def extra_attributes(raw: pd.DataFrame) -> list[tuple[str, np.ndarray, int]]:
    """Codes of the added attributes, in the order they enter the domain."""
    workclass = raw.workclass.astype(str)
    return [
        ("sex", (raw.sex == "Female").astype(int).values, 2),
        ("race", raw.race.map(lambda r: 0 if r == "White" else 1 if r == "Black" else 2).values, 3),
        ("age", pd.cut(raw.age, [0, 29, 44, 59, 200], labels=False).astype(int).values, 4),
        ("workclass", np.where(workclass == "Private", 0,
                               np.where(workclass.str.startswith("Self-emp"), 1, 2)), 3),
        ("native_country", (raw.native_country != "United-States").astype(int).values, 2),
        ("capital_gain", (raw.capital_gain > 0).astype(int).values, 2),
        ("capital_loss", (raw.capital_loss > 0).astype(int).values, 2),
    ]


def build_instance(num_extra: int) -> dict:
    """Domain, population, workload, and embedded targets with num_extra added attributes."""
    base = load_adult_benchmark()
    raw = pd.read_csv(ROOT / "data/raw/adult/adult.data", names=RAW_COLUMNS,
                      sep=r",\s*", engine="python")
    if len(raw) != len(base.df_preprocessed):
        raise RuntimeError("Raw and preprocessed Adult rows do not align.")
    codes = [base.df_preprocessed[name].astype(str).map(
        {value: i for i, value in enumerate(categories)}).values
        for name, categories in BASE_CATEGORIES.items()]
    extras = extra_attributes(raw)[:num_extra]
    cardinalities = [len(c) for c in BASE_CATEGORIES.values()] + [q for _, _, q in extras]
    names = list(BASE_CATEGORIES) + [name for name, _, _ in extras]
    domain = Domain(cardinalities=cardinalities, variable_names=names)
    records = np.column_stack(codes + [values for _, values, _ in extras])
    counts = np.bincount(np.ravel_multi_index(records.T, cardinalities),
                         minlength=domain.num_states)
    p = counts / counts.sum()
    scopes = list(base.scopes) + [scope for j in range(num_extra)
                                  for scope in ((5 + j,), (5 + j, INCOME))]
    A = marginal_operator(domain, scopes)
    states = domain.states
    targets = {
        "Adult-T1": ((states[:, INCOME] == 1) & (states[:, 1] == 0)).astype(float),
        "Adult-T2": ((states[:, INCOME] == 1) & (states[:, 2] == 0)
                     & (states[:, 3] == 2)).astype(float),
    }
    for name, c in targets.items():
        if not np.isclose(c @ p, base.true_target_values[name], rtol=0, atol=1e-12):
            raise RuntimeError(f"{name} is not embedded consistently at {num_extra} extras.")
    return {"domain": domain, "p": p, "A": A, "scopes": scopes, "targets": targets,
            "names": names}


def run_size(num_extra: int, output_dir: Path) -> list[dict]:
    """All targets at one domain size; writes per-release trials and returns summaries."""
    started = perf_counter()
    inst = build_instance(num_extra)
    A, p, domain = inst["A"], inst["p"], inst["domain"]
    k, m = A.shape
    num_scopes = len(inst["scopes"])
    scale = 2 * num_scopes / (SAMPLE_SIZE * EPSILON)
    b_star = A @ p
    rows = []
    for target, c in inst["targets"].items():
        c_min, c_max = float(c.min()), float(c.max())
        row = {"extra_attributes": num_extra, "states": m, "cells": k,
               "rank": int(np.linalg.matrix_rank(A)), "scopes": num_scopes,
               "target": target, "n": SAMPLE_SIZE, "epsilon": EPSILON,
               "laplace_scale": scale, "replicates": REPLICATES}
        t0 = perf_counter()
        identified = interval_structural_bounds(
            IntervalWorkload(A=A, lower=b_star, upper=b_star, domain=domain), c)
        row["identification_seconds"] = perf_counter() - t0
        id_low, id_up = identified.lower, identified.upper
        row.update(identified_lower=id_low, identified_upper=id_up, A_ID=id_up - id_low)

        # Offline selection, before any certification data is drawn.
        candidates, selection_error = None, ""
        t0 = perf_counter()
        try:
            uniform = find_noise_aware_dual_directions(
                A, c, SAMPLE_SIZE, scale, np.full(m, 1 / m),
                selection="reference_optimal", allow_inaccurate=True)
            row["uniform_selection_seconds"] = perf_counter() - t0
            if uniform.dual_pair.is_exact_identification:
                candidates = [uniform.dual_pair]
            else:
                candidates = candidate_dual_directions(
                    A, c, SAMPLE_SIZE, scale, domain,
                    np.random.default_rng(stable_seed("scaling-candidates-v1", num_extra, target)),
                    num_references=NUM_REFERENCES, concentration=CONCENTRATION,
                    allow_inaccurate=True)
        except (RuntimeError, SolverError) as exc:  # recorded, not hidden: BOX-CP still runs
            selection_error = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        row["selection_seconds"] = perf_counter() - t0
        row["selection_error"] = selection_error
        row["candidates"] = len(candidates) if candidates else 0

        trial = {"replicate": np.arange(REPLICATES)}
        methods = ["BOX-CP"] + (["FACE-KL", "FACE-JOINT-KL"] if candidates else [])
        for method in methods:
            trial[f"{method}:lower"] = np.full(REPLICATES, np.nan)
            trial[f"{method}:upper"] = np.full(REPLICATES, np.nan)
            trial[f"{method}:failed"] = np.zeros(REPLICATES, dtype=bool)
            trial[f"{method}:seconds"] = np.zeros(REPLICATES)
        for rep in range(REPLICATES):
            rng = np.random.default_rng(stable_seed("scaling-release-v1", num_extra, target, rep))
            sample = sample_empirical_distribution(p, SAMPLE_SIZE, rng=rng)
            release = A @ sample + rng.laplace(0, scale, size=k)
            for method in methods:
                t0 = perf_counter()
                if method == "BOX-CP":
                    box = interval_structural_bounds(box_confidence_region(
                        A, release, SAMPLE_SIZE, scale, sampling_bound="clopper_pearson",
                        domain=domain), c)
                    lower, upper, failed = ((box.lower, box.upper, False) if box.success
                                            else (c_min, c_max, True))
                else:
                    pairs = candidates[:1] if method == "FACE-KL" else candidates
                    lower, upper, failed = clip(*intersected_endpoints(
                        A, pairs, release, SAMPLE_SIZE, scale, bound="one_sided_kl"),
                        c_min, c_max)
                trial[f"{method}:seconds"][rep] = perf_counter() - t0
                trial[f"{method}:lower"][rep] = lower
                trial[f"{method}:upper"][rep] = upper
                trial[f"{method}:failed"][rep] = failed
        trials = pd.DataFrame(trial)
        trials_dir = output_dir / "trials"
        trials_dir.mkdir(exist_ok=True)
        trials.to_csv(trials_dir / f"{num_extra}-{target}.csv.gz", index=False,
                      compression={"method": "gzip", "mtime": 0})
        for method in methods:
            lower, upper = trials[f"{method}:lower"].values, trials[f"{method}:upper"].values
            failed = trials[f"{method}:failed"].values
            contained = (lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE) & ~failed
            row[f"{method}:mean_width"] = float((upper - lower).mean())
            row[f"{method}:containment"] = float(contained.mean())
            row[f"{method}:failures"] = int(failed.sum())
            row[f"{method}:median_seconds_per_release"] = float(
                np.median(trials[f"{method}:seconds"]))
        rows.append(row)
        print(f"states={m} {target}: K={row['candidates']} "
              f"selection={row['selection_seconds']:.1f}s "
              + " ".join(f"{mt}={row[f'{mt}:mean_width']:.4f}" for mt in methods)
              + (f" ERROR {selection_error}" if selection_error else ""), flush=True)
    for row in rows:
        row["size_seconds"] = perf_counter() - started
    return rows


def main(output_dir: Path, sizes: list[int], workers: int) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = {
        "design": "nested Adult domains; each added attribute adds its one-way marginal "
                  "and its two-way marginal with income",
        "extra_attribute_order": ["sex", "race", "age", "workclass", "native_country",
                                  "capital_gain", "capital_loss"],
        "sizes": sizes, "mechanism": "laplace", "n": SAMPLE_SIZE, "epsilon": EPSILON,
        "replicates": REPLICATES, "alpha_samp": .025, "alpha_priv": .025,
        "num_references": NUM_REFERENCES, "concentration": CONCENTRATION,
        "allow_inaccurate": True, "workers": workers,
        "seed_namespaces": ["scaling-candidates-v1", "scaling-release-v1"],
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "processor": platform.processor() or platform.machine(),
        "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_size, sizes, [output_dir] * len(sizes)))
    summary = pd.DataFrame([row for rows in results for row in rows])
    summary = summary.sort_values(["states", "target"]).reset_index(drop=True)
    summary.to_csv(output_dir / "summary.csv", index=False)
    manifest = {
        "completed": True, "sizes": len(sizes), "elapsed_seconds": perf_counter() - started,
        "largest_states_with_selection": int(summary.loc[summary.candidates > 0, "states"].max()),
        "selection_failures": summary.loc[summary.selection_error != "",
                                          ["states", "target"]].to_dict("records"),
        "source_commit": config["source_commit"], "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "scaling")
    parser.add_argument("--sizes", type=int, nargs="+", default=list(range(EXTRA_ATTRIBUTES + 1)),
                        help="numbers of added attributes to run (0 is the original benchmark)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.output_dir, args.sizes, args.workers)
