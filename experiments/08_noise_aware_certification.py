"""Shared-release evaluation of fixed, offline noise-aware dual certificates.

This adds missing controls without rerunning the adaptive reference experiments.
See reports/noise_aware_protocol.md for the pre-specified analysis protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import platform
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import clarabel
import cvxpy
import numpy as np
import pandas as pd
import scipy

from private_structural_identification.bounds import WorkloadPolytope, interval_structural_bounds
from private_structural_identification.laplace import laplace_simultaneous_radius
from private_structural_identification.noise_aware import find_noise_aware_dual_directions
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.sampling import (
    hoeffding_simultaneous_radius,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import (
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
)
from private_structural_identification.uncertainty import IntervalWorkload

METHODS = ("BOX", "TA-UNIFORM", "FACE-UNIFORM", "REF-UNIFORM",
           "TA-ORACLE", "FACE-ORACLE", "REF-ORACLE")
ROOT = Path(__file__).resolve().parents[1]
COMPARISON_TOLERANCE = 1e-7


def paired_summary(differences, bootstrap_indices):
    means = differences[bootstrap_indices].mean(axis=1)
    return (float(differences.mean()), float(np.quantile(means, .025)),
            float(np.quantile(means, .975)),
            float(np.mean(differences < -COMPARISON_TOLERANCE)),
            float(np.mean(np.abs(differences) <= COMPARISON_TOLERANCE)))


def run(output_dir: Path, grid: str, replicates: int) -> None:
    if replicates < 2:
        raise ValueError("At least two replicates are required.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trials"
    trials_dir.mkdir()
    started = perf_counter()
    source_paths = ["experiments/08_noise_aware_certification.py",
                    "src/private_structural_identification/noise_aware.py",
                    "src/private_structural_identification/target_aware.py",
                    "src/private_structural_identification/real_data.py",
                    "src/private_structural_identification/seeding.py",
                    "src/private_structural_identification/bounds.py"]
    config = {
        "grid": grid, "replicates": replicates,
        "sample_sizes": [2000] if grid == "representative" else [500, 2000, 10000],
        "epsilons": [1.0] if grid == "representative" else [.25, 1., 4.],
        "alpha_samp": .025, "alpha_priv": .025, "bootstrap_resamples": 1000,
        "comparison_tolerance": COMPARISON_TOLERANCE,
        "reference_face_tolerance": 1e-8,
        "solver_tolerances": {"absolute_gap": 1e-8, "relative_gap": 1e-8,
                              "feasibility": 1e-8},
        "seed_namespace": "noise-aware-v1", "common_release": True,
        "oracle_is_diagnostic": True, "methods": list(METHODS),
        "coverage_failure_convention": "flagged numerical/crossing failures count as noncoverage",
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "cvxpy": cvxpy.__version__,
        "clarabel": clarabel.__version__,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in source_paths},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summaries, comparisons, diagnostic_rows = [], [], []
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        A, p = benchmark.A_workload, benchmark.P_pop
        b_pop, k = A @ p, A.shape[0]
        for target, c in benchmark.target_vectors.items():
            polytope = WorkloadPolytope(A, b_pop)
            lower_result, upper_result = polytope.minimize(c), polytope.maximize(c)
            if not lower_result.success or not upper_result.success:
                raise RuntimeError("Population identified-interval LP failed.")
            id_low, id_up = float(lower_result.fun), float(upper_result.fun)
            truth, c_min, c_max = float(c @ p), float(c.min()), float(c.max())
            for n in config["sample_sizes"]:
                for epsilon in config["epsilons"]:
                    condition = {"dataset": benchmark.name, "target": target, "n": n, "epsilon": epsilon}
                    scale = 2 * benchmark.num_scopes / (n * epsilon)
                    r_box = (hoeffding_simultaneous_radius(k, n, .025)
                             + laplace_simultaneous_radius(scale, k, .025))
                    directions = {}

                    def radius(v):
                        return (directional_sampling_radius(A, v, n, .0125)
                                + directional_laplace_radius(v, scale, .0125))

                    # All selection is completed before drawing any certification data.
                    for reference, pref in (("UNIFORM", np.full(len(p), 1 / len(p))),
                                             ("ORACLE", p)):
                        legacy = find_canonical_dual_directions(A, c, p_ref=pref)
                        directions[f"TA-{reference}"] = (
                            legacy, radius(legacy.lambda_upper), radius(legacy.mu_lower))
                        for label, mode in (("FACE", "reference_optimal"),
                                            ("REF", "reference_radius")):
                            result = find_noise_aware_dual_directions(
                                A, c, n, scale, pref, selection=mode)
                            method = f"{label}-{reference}"
                            directions[method] = (result.dual_pair, result.radius_upper,
                                                  result.radius_lower)
                            diagnostics = asdict(result)
                            diagnostics["dual_pair"] = {
                                key: value.tolist() if isinstance(value, np.ndarray) else value
                                for key, value in diagnostics["dual_pair"].items()}
                            diagnostic_rows.append({**condition, "method": method, **diagnostics})
                        # At the reference, the offline optimization guarantees nesting
                        # up to the documented numerical tolerance, not on every release.
                        reference_intervals = []
                        for label in ("TA", "FACE", "REF"):
                            pair, r_up, r_low = directions[f"{label}-{reference}"]
                            reference_intervals.append((
                                pair.mu_lower @ (A @ pref) + pair.eta_lower - r_low,
                                pair.lambda_upper @ (A @ pref) + pair.nu_upper + r_up))
                        for old, new in itertools.pairwise(reference_intervals):
                            if new[0] < old[0] - 1e-6 or new[1] > old[1] + 1e-6:
                                raise RuntimeError("Reference-center nesting check failed.")

                    endpoints = {method: np.zeros((replicates, 4)) for method in METHODS}
                    failures = {method: np.zeros(replicates, dtype=bool) for method in METHODS}
                    for rep in range(replicates):
                        rng = np.random.default_rng(stable_seed(
                            "noise-aware-v1", benchmark.name, target, n, epsilon, rep))
                        sample = sample_empirical_distribution(p, n, rng=rng)
                        release = A @ sample + rng.laplace(0, scale, size=k)
                        box = interval_structural_bounds(IntervalWorkload(
                            A, release - r_box, release + r_box, benchmark.domain), c)
                        if box.success:
                            endpoints["BOX"][rep] = box.lower, box.upper, box.lower, box.upper
                        else:
                            failures["BOX"][rep] = True
                            endpoints["BOX"][rep] = c_min, c_max, np.nan, np.nan
                        for method, (pair, r_up, r_low) in directions.items():
                            raw_low = float(pair.mu_lower @ release + pair.eta_lower - r_low)
                            raw_up = float(pair.lambda_upper @ release + pair.nu_upper + r_up)
                            low, up = max(c_min, raw_low), min(c_max, raw_up)
                            if low > up:
                                failures[method][rep] = True
                                low, up = c_min, c_max
                            endpoints[method][rep] = low, up, raw_low, raw_up

                    frame = pd.DataFrame({"replicate": np.arange(replicates),
                                          "truth": truth, "identified_lower": id_low,
                                          "identified_upper": id_up})
                    widths = {}
                    for method, values in endpoints.items():
                        low, up, raw_low, raw_up = values.T
                        widths[method] = up - low
                        covered = (low <= truth + 1e-9) & (up >= truth - 1e-9) & ~failures[method]
                        set_covered = (low <= id_low + 1e-9) & (up >= id_up - 1e-9) & ~failures[method]
                        summaries.append({
                            **condition, "method": method, "replicates": replicates,
                            "A_ID": id_up - id_low, "mean_width": float(np.mean(up - low)),
                            "median_width": float(np.median(up - low)),
                            "mean_raw_width": float(np.nanmean(raw_up - raw_low)),
                            "point_coverage": float(np.mean(covered)),
                            "identified_set_coverage": float(np.mean(set_covered)),
                            "failures": int(failures[method].sum()),
                        })
                        for name, vector in zip(("lower", "upper", "raw_lower", "raw_upper"), values.T):
                            frame[f"{method}:{name}"] = vector
                        frame[f"{method}:failed"] = failures[method]
                    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
                    frame.to_csv(trials_dir / f"{stem}.csv.gz", index=False,
                                 compression={"method": "gzip", "mtime": 0})
                    bootstrap_rng = np.random.default_rng(stable_seed("noise-aware-bootstrap", stem))
                    indices = bootstrap_rng.integers(0, replicates, size=(1000, replicates))
                    for method in METHODS[1:]:
                        reference = method.split("-", 1)[1]
                        for comparator in dict.fromkeys(("BOX", f"TA-{reference}", f"FACE-{reference}")):
                            if comparator == method:
                                continue
                            difference, low, up, wins, ties = paired_summary(
                                widths[method] - widths[comparator], indices)
                            comparisons.append({**condition, "method": method, "comparator": comparator,
                                                "mean_difference": difference, "ci_lower": low,
                                                "ci_upper": up, "win_rate": wins, "tie_rate": ties})
                    # Preserve completed conditions if a later numerical check fails.
                    pd.DataFrame(summaries).to_csv(output_dir / "summary.csv", index=False)
                    pd.DataFrame(comparisons).to_csv(output_dir / "paired_comparison.csv", index=False)
                    (output_dir / "directions.json").write_text(json.dumps(diagnostic_rows, indent=2) + "\n")
                    print(f"{stem}: BOX={widths['BOX'].mean():.4f}, "
                          f"TA-U={widths['TA-UNIFORM'].mean():.4f}, "
                          f"FACE-U={widths['FACE-UNIFORM'].mean():.4f}, "
                          f"REF-U={widths['REF-UNIFORM'].mean():.4f}, "
                          f"REF-O={widths['REF-ORACLE'].mean():.4f}", flush=True)

    result = pd.DataFrame(summaries)
    manifest = {
        "completed": True, "conditions": len(result) // len(METHODS),
        "shared_releases": len(result) // len(METHODS) * replicates,
        "elapsed_seconds": perf_counter() - started,
        "minimum_point_coverage": float(result.point_coverage.min()),
        "minimum_identified_set_coverage": float(result.identified_set_coverage.min()),
        "total_flagged_failures": int(result.failures.sum()),
        "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grid", choices=("full", "representative"), default="full")
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/noise_aware_certification")
    args = parser.parse_args()
    run(args.output_dir, args.grid, args.replicates)
