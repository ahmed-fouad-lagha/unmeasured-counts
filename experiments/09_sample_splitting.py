"""Sample-split reference experiment.

The pilot sample is treated as independent auxiliary information (for example,
a public sample or a separately released pilot).  Directions are selected from
the pilot only, and certification uses a disjoint sample.  This restores the
independence condition of the fixed-direction coverage theorem; if the pilot
were private, its privacy cost would have to be composed with the certification
release.

The experiment asks whether pilot-based reference adaptation changes width
relative to a uniform reference on the same certification sample, and whether
the resulting intervals still contain the full population identified interval.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import clarabel
import cvxpy
import numpy as np
import pandas as pd
import scipy

from private_structural_identification.bounds import (
    WorkloadPolytope,
    interval_structural_bounds,
)
from private_structural_identification.laplace import laplace_simultaneous_radius
from private_structural_identification.noise_aware import find_noise_aware_dual_directions
from private_structural_identification.private_reference import construct_product_reference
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
from private_structural_identification.workloads import marginal_operator

METHODS = ("BOX", "FACE-UNIFORM", "FACE-SPLIT", "TA-SPLIT")
ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-7


def product_reference(empirical: np.ndarray, domain) -> np.ndarray:
    marginals = [marginal_operator(domain, [(v,)]) @ empirical
                 for v in range(domain.num_variables)]
    return construct_product_reference(marginals)


def select_directions(A, c, domain, n_cert, scale, p_ref):
    result = find_noise_aware_dual_directions(
        A, c, n_cert, scale, p_ref, selection="reference_optimal")
    return result.dual_pair, result.radius_upper, result.radius_lower


def run(output_dir: Path, replicates: int, sample_sizes: tuple[int, ...]) -> None:
    if replicates < 2:
        raise ValueError("At least two replicates are required.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trials"
    trials_dir.mkdir()
    started = perf_counter()
    source_paths = [
        "experiments/09_sample_splitting.py",
        "src/private_structural_identification/noise_aware.py",
        "src/private_structural_identification/target_aware.py",
        "src/private_structural_identification/private_reference.py",
        "src/private_structural_identification/real_data.py",
        "src/private_structural_identification/seeding.py",
        "src/private_structural_identification/bounds.py",
    ]
    config = {
        "design": "independent pilot split; pilot treated as public auxiliary information",
        "replicates": replicates, "certification_sample_sizes": list(sample_sizes),
        "pilot_sample_sizes": list(sample_sizes), "epsilons": [1.0],
        "alpha_samp": .025, "alpha_priv": .025, "bootstrap_resamples": 1000,
        "comparison_tolerance": TOL, "seed_namespace": "sample-split-v1",
        "methods": list(METHODS),
        "coverage_failure_convention": "flagged numerical/crossing failures count as noncoverage",
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "cvxpy": cvxpy.__version__,
        "clarabel": clarabel.__version__,
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in source_paths},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    summaries, comparisons = [], []
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
        b_pop, k = A @ p, A.shape[0]
        for target, c in benchmark.target_vectors.items():
            polytope = WorkloadPolytope(A, b_pop)
            lower, upper = polytope.minimize(c), polytope.maximize(c)
            if not lower.success or not upper.success:
                raise RuntimeError("Population identified-interval LP failed.")
            id_low, id_up = float(lower.fun), float(upper.fun)
            truth, c_min, c_max = float(c @ p), float(c.min()), float(c.max())
            for n_cert in sample_sizes:
                epsilon = 1.0
                scale = 2 * benchmark.num_scopes / (n_cert * epsilon)
                r_box = (hoeffding_simultaneous_radius(k, n_cert, .025)
                         + laplace_simultaneous_radius(scale, k, .025))
                uniform = np.full(len(p), 1 / len(p))
                fixed = {}
                for label, selection in (("FACE-UNIFORM", "face"),):
                    if selection == "face":
                        pair, r_up, r_low = select_directions(
                            A, c, domain, n_cert, scale, uniform)
                        fixed[label] = (pair, r_up, r_low)
                # A point-identified target has a reference-independent exact
                # affine representation, so the FACE direction can be reused.
                point_identified = bool(np.max(np.abs(
                    np.column_stack((A.T, np.ones(len(p))))
                    @ np.linalg.lstsq(np.column_stack((A.T, np.ones(len(p)))), c, rcond=None)[0]
                    - c)) <= 1e-10 * max(1.0, float(np.max(np.abs(c)))))
                if point_identified:
                    fixed["FACE-SPLIT"] = fixed["FACE-UNIFORM"]
                endpoints = {m: np.zeros((replicates, 4)) for m in METHODS}
                failures = {m: np.zeros(replicates, dtype=bool) for m in METHODS}
                for rep in range(replicates):
                    if rep and rep % 25 == 0:
                        gc.collect()
                    rng = np.random.default_rng(stable_seed(
                        "sample-split-v1", benchmark.name, target, n_cert, epsilon, rep))
                    pilot = sample_empirical_distribution(p, n_cert, rng=rng)
                    cert = sample_empirical_distribution(p, n_cert, rng=rng)
                    release = A @ cert + rng.laplace(0, scale, size=k)
                    pref = product_reference(pilot, domain)
                    split = fixed.get("FACE-SPLIT")
                    if split is None:
                        split = select_directions(A, c, domain, n_cert, scale, pref)
                    ta_ref = find_canonical_dual_directions(A, c, domain=domain, p_ref=pref)
                    ta_up = (directional_sampling_radius(A, ta_ref.lambda_upper, n_cert, .0125)
                             + directional_laplace_radius(ta_ref.lambda_upper, scale, .0125))
                    ta_low = (directional_sampling_radius(A, ta_ref.mu_lower, n_cert, .0125)
                              + directional_laplace_radius(ta_ref.mu_lower, scale, .0125))
                    directions = {"FACE-UNIFORM": fixed["FACE-UNIFORM"],
                                  "FACE-SPLIT": split,
                                  "TA-SPLIT": (ta_ref, ta_up, ta_low)}
                    box = interval_structural_bounds(IntervalWorkload(
                        A, release - r_box, release + r_box, domain), c)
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
                    set_covered = ((low <= id_low + 1e-9) & (up >= id_up - 1e-9)
                                   & ~failures[method])
                    summaries.append({
                        "dataset": benchmark.name, "target": target, "n": n_cert,
                               "epsilon": epsilon, "method": method, "replicates": replicates,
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
                stem = f"{benchmark.name}-{target}-{n_cert}-{epsilon:g}"
                frame.to_csv(trials_dir / f"{stem}.csv.gz", index=False,
                             compression={"method": "gzip", "mtime": 0})
                bootstrap_rng = np.random.default_rng(stable_seed("sample-split-bootstrap", stem))
                indices = bootstrap_rng.integers(0, replicates, size=(1000, replicates))
                for method in ("FACE-SPLIT", "TA-SPLIT", "FACE-UNIFORM"):
                    for comparator in ("FACE-UNIFORM", "TA-SPLIT", "BOX"):
                        if method == comparator:
                            continue
                        difference = widths[method] - widths[comparator]
                        means = difference[indices].mean(axis=1)
                        comparisons.append({
                            "dataset": benchmark.name, "target": target, "n": n_cert,
                                   "epsilon": epsilon, "method": method,
                            "comparator": comparator,
                            "mean_difference": float(difference.mean()),
                            "ci_lower": float(np.quantile(means, .025)),
                            "ci_upper": float(np.quantile(means, .975)),
                            "win_rate": float(np.mean(difference < -TOL)),
                            "tie_rate": float(np.mean(np.abs(difference) <= TOL)),
                        })
                pd.DataFrame(summaries).to_csv(output_dir / "summary.csv", index=False)
                pd.DataFrame(comparisons).to_csv(output_dir / "paired_comparison.csv", index=False)
                print(f"{stem}: BOX={widths['BOX'].mean():.4f}, "
                      f"FACE-U={widths['FACE-UNIFORM'].mean():.4f}, "
                      f"FACE-S={widths['FACE-SPLIT'].mean():.4f}, "
                      f"TA-S={widths['TA-SPLIT'].mean():.4f}", flush=True)

    result = pd.DataFrame(summaries)
    manifest = {
        "completed": True, "conditions": len(result) // len(METHODS),
        "replicates": replicates,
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
    parser.add_argument("--replicates", type=int, default=500)
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/sample_splitting")
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=[1000, 2000])
    args = parser.parse_args()
    run(args.output_dir, args.replicates, tuple(args.sample_sizes))
