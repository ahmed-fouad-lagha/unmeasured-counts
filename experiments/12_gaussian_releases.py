"""Shared-release benchmark under the Gaussian mechanism (zCDP).

Workload releases add i.i.d. N(0, sigma^2) noise calibrated to rho-zCDP under
replacement adjacency, sigma = sqrt(M / rho) / n. The grid uses
rho = epsilon^2 / 2 for epsilon in {0.25, 1, 4}, the zCDP level implied by the
Laplace study's pure epsilon-DP; rho-zCDP is a weaker guarantee than pure
epsilon-DP, so results are not a like-for-like comparison with the Laplace study.

Within a replicate every method receives the same sample and Gaussian noise, and
all directions are selected for Gaussian noise before any certification data is
drawn. Methods:

- BOX and BOX-CP: Hoeffding or Clopper-Pearson simultaneous boxes with the exact
  Gaussian simultaneous radius, followed by LP projection;
- FACE-UNIFORM and REF-UNIFORM: uniform-reference directions certified with
  two-sided radii;
- FACE-UNIFORM-KL and REF-UNIFORM-KL: the same directions certified with the
  one-sided KL endpoints and the exact Gaussian directional tail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from private_structural_identification.bounds import (
    WorkloadPolytope,
    interval_structural_bounds,
)
from private_structural_identification.gaussian import GaussianPrivacyAccounting
from private_structural_identification.noise_aware import find_noise_aware_dual_directions
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.sampling import (
    box_confidence_region,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import directional_endpoints

from study_tools import (
    COMPARISON_TOLERANCE,
    CONTAINMENT_TOLERANCE,
    bootstrap_p_value,
    clip,
    holm_adjust,
    paired_summary,
    source_commit,
)

ROOT = Path(__file__).resolve().parents[1]
SEED_NAMESPACE = "gaussian-release-v1"
SAMPLE_SIZES = (500, 2000, 10000)
EPSILON_EQUIVALENTS = (0.25, 1.0, 4.0)
REPLICATES = 500
DIRECTIONAL = {"FACE": "reference_optimal", "REF": "reference_radius"}
METHODS = ("BOX", "BOX-CP", "FACE-UNIFORM", "REF-UNIFORM", "FACE-UNIFORM-KL", "REF-UNIFORM-KL")
COMPARATORS = {
    "BOX-CP": ("BOX",),
    "FACE-UNIFORM": ("BOX", "BOX-CP"),
    "REF-UNIFORM": ("BOX", "BOX-CP"),
    "FACE-UNIFORM-KL": ("BOX", "BOX-CP", "FACE-UNIFORM"),
    "REF-UNIFORM-KL": ("BOX", "BOX-CP", "REF-UNIFORM"),
}
BOOTSTRAP_RESAMPLES = 1000
MULTIPLICITY_RESAMPLES = 2000
SOURCE_PATHS = (
    "experiments/12_gaussian_releases.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/gaussian.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/target_aware.py",
    "src/private_structural_identification/noise_aware.py",
    "src/private_structural_identification/bounds.py",
    "src/private_structural_identification/real_data.py",
    "src/private_structural_identification/seeding.py",
)


def run(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trials"
    trials_dir.mkdir()
    started = perf_counter()
    config = {
        "mechanism": "Gaussian, i.i.d. coordinates, rho-zCDP, replacement adjacency",
        "noise_scale": "sigma = sqrt(num_scopes / rho) / n",
        "rho_grid": "rho = epsilon^2 / 2",
        "epsilon_equivalents": list(EPSILON_EQUIVALENTS),
        "rhos": [eps ** 2 / 2 for eps in EPSILON_EQUIVALENTS],
        "sample_sizes": list(SAMPLE_SIZES), "replicates": REPLICATES,
        "alpha_samp": .025, "alpha_priv": .025, "seed_namespace": SEED_NAMESPACE,
        "common_release": True, "methods": list(METHODS),
        "comparators": {method: list(names) for method, names in COMPARATORS.items()},
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "multiplicity_resamples": MULTIPLICITY_RESAMPLES,
        "comparison_tolerance": COMPARISON_TOLERANCE,
        "coverage_failure_convention": ("LP failures and crossed endpoints count as "
                                        "noncoverage with full-support width"),
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    summaries, comparisons = [], []
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
        k, uniform = A.shape[0], np.full(len(p), 1 / len(p))
        for target, c in benchmark.target_vectors.items():
            polytope = WorkloadPolytope(A, A @ p)
            id_lower, id_upper = polytope.minimize(c), polytope.maximize(c)
            if not id_lower.success or not id_upper.success:
                raise RuntimeError("Population identified-interval LP failed.")
            id_low, id_up = float(id_lower.fun), float(id_upper.fun)
            truth, c_min, c_max = float(c @ p), float(c.min()), float(c.max())
            for n in SAMPLE_SIZES:
                for epsilon in EPSILON_EQUIVALENTS:
                    rho = epsilon ** 2 / 2
                    sigma = GaussianPrivacyAccounting(rho, n, benchmark.num_scopes).scale
                    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
                    # All selection is completed before drawing any certification data.
                    selected = {label: find_noise_aware_dual_directions(
                        A, c, n, sigma, uniform, selection=mode, noise="gaussian")
                        for label, mode in DIRECTIONAL.items()}

                    bounds = {method: np.empty((REPLICATES, 2)) for method in METHODS}
                    failed = {method: np.zeros(REPLICATES, dtype=bool) for method in METHODS}
                    for rep in range(REPLICATES):
                        rng = np.random.default_rng(stable_seed(
                            SEED_NAMESPACE, benchmark.name, target, n, epsilon, rep))
                        sample = sample_empirical_distribution(p, n, rng=rng)
                        release = A @ sample + rng.normal(0.0, sigma, size=k)

                        for method, sampling_bound in (("BOX", "hoeffding"),
                                                       ("BOX-CP", "clopper_pearson")):
                            result = interval_structural_bounds(box_confidence_region(
                                A, release, n, sigma, sampling_bound=sampling_bound,
                                domain=domain, noise="gaussian"), c)
                            if result.success:
                                bounds[method][rep] = result.lower, result.upper
                            else:
                                failed[method][rep] = True
                                bounds[method][rep] = c_min, c_max

                        for label, selection in selected.items():
                            for suffix, bound in (("", "two_sided_radius"), ("-KL", "one_sided_kl")):
                                method = f"{label}-UNIFORM{suffix}"
                                *interval, crossed = clip(*directional_endpoints(
                                    A, selection.dual_pair, release, n, sigma,
                                    bound=bound, noise="gaussian"), c_min, c_max)
                                bounds[method][rep] = interval
                                failed[method][rep] = crossed

                    condition = {"dataset": benchmark.name, "target": target, "n": n,
                                 "epsilon_equivalent": epsilon, "rho": rho, "sigma": sigma}
                    widths, trial_columns = {}, {"replicate": np.arange(REPLICATES),
                                                 "truth": truth, "identified_lower": id_low,
                                                 "identified_upper": id_up}
                    for method in METHODS:
                        lower, upper = bounds[method].T
                        widths[method] = upper - lower
                        covered = (lower <= truth + CONTAINMENT_TOLERANCE) & (upper >= truth - CONTAINMENT_TOLERANCE) & ~failed[method]
                        set_covered = ((lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE)
                                       & ~failed[method])
                        summaries.append({
                            **condition, "method": method, "replicates": REPLICATES,
                            "A_ID": id_up - id_low, "mean_width": float(widths[method].mean()),
                            "median_width": float(np.median(widths[method])),
                            "point_coverage": float(covered.mean()),
                            "identified_set_coverage": float(set_covered.mean()),
                            "failures": int(failed[method].sum()),
                        })
                        trial_columns.update({f"{method}:lower": lower, f"{method}:upper": upper,
                                              f"{method}:failed": failed[method]})
                    pd.DataFrame(trial_columns).to_csv(
                        trials_dir / f"{stem}.csv.gz", index=False,
                        compression={"method": "gzip", "mtime": 0})

                    for method, names in COMPARATORS.items():
                        for comparator in names:
                            differences = widths[method] - widths[comparator]
                            rng = np.random.default_rng(stable_seed(
                                "gaussian-release-bootstrap-v1", stem, method, comparator))
                            indices = rng.integers(0, REPLICATES,
                                                   size=(BOOTSTRAP_RESAMPLES, REPLICATES))
                            rng = np.random.default_rng(stable_seed(
                                "gaussian-release-multiplicity-v1", stem, method, comparator))
                            p_indices = rng.integers(0, REPLICATES,
                                                     size=(MULTIPLICITY_RESAMPLES, REPLICATES))
                            comparisons.append({
                                **condition, "method": method, "comparator": comparator,
                                **paired_summary(differences, indices),
                                "p_value": bootstrap_p_value(differences, p_indices),
                            })
                    print(f"{stem}: " + ", ".join(
                        f"{method}={widths[method].mean():.4f}" for method in METHODS), flush=True)

    summary = pd.DataFrame(summaries)
    paired = holm_adjust(pd.DataFrame(comparisons))
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_comparison.csv", index=False)
    manifest = {
        "completed": True, "conditions": len(summary) // len(METHODS),
        "releases": len(summary) // len(METHODS) * REPLICATES,
        "elapsed_seconds": perf_counter() - started,
        "minimum_point_coverage": summary.groupby("method").point_coverage.min().to_dict(),
        "minimum_identified_set_coverage": (
            summary.groupby("method").identified_set_coverage.min().to_dict()),
        "total_failures": summary.groupby("method").failures.sum().to_dict(),
        "source_commit": config["source_commit"],
        "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/gaussian_releases")
    run(parser.parse_args().output_dir)
