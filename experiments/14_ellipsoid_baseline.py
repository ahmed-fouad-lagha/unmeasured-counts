"""Asymptotic Gaussian-ellipsoid strict bounds on both release studies.

ELLIPSOID approximates the release error by N(0, Sigma) with a plug-in covariance
(least-squares simplex projection of the release, plus the noise variance) and
projects the chi-square ellipsoid onto the target (``ellipsoid_confidence_region``
and ``ellipsoid_structural_bounds``), following the simultaneous strict bounds of
Stanley, Patil and Kuusela (2022). Its coverage is asymptotic, not finite-sample.

It is evaluated on the regenerated Laplace releases of
``results/noise_aware_certification`` and Gaussian releases of
``results/gaussian_releases``; each release must reproduce the saved BOX interval
exactly. Comparators are read from the saved trial files. Conditions run in
parallel worker processes; every replicate has its own seed, so the results do not
depend on the number of workers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from private_structural_identification.bounds import (
    ellipsoid_structural_bounds,
    interval_structural_bounds,
)
from private_structural_identification.gaussian import GaussianPrivacyAccounting
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.sampling import (
    box_confidence_region,
    ellipsoid_confidence_region,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed

from study_tools import (
    COMPARISON_TOLERANCE,
    CONTAINMENT_TOLERANCE,
    bootstrap_p_value,
    holm_adjust,
    paired_summary,
    source_commit,
)

ROOT = Path(__file__).resolve().parents[1]
METHOD = "ELLIPSOID"
LOADERS = {"adult": load_adult_benchmark, "bank": load_bank_benchmark,
           "credit": load_credit_benchmark}
SAMPLE_SIZES = (500, 2000, 10000)
EPSILONS = (0.25, 1.0, 4.0)
REPLICATES = 500
MECHANISMS = {
    "laplace": {
        "seed_namespace": "noise-aware-v1",
        "box_trials": ROOT / "results/noise_aware_certification/trials",
        "comparator_trials": ROOT / "results/shared_release_extensions/trials",
        "union_trials": ROOT / "results/reference_adaptation/laplace/trials",
    },
    "gaussian": {
        "seed_namespace": "gaussian-release-v1",
        "box_trials": ROOT / "results/gaussian_releases/trials",
        "comparator_trials": ROOT / "results/gaussian_releases/trials",
        "union_trials": ROOT / "results/reference_adaptation/gaussian/trials",
    },
}
COMPARATORS = ("BOX", "BOX-CP", "FACE-UNIFORM-KL", "FACE-UNION-KL")
BOOTSTRAP_RESAMPLES = 1000
MULTIPLICITY_RESAMPLES = 2000
SOURCE_PATHS = (
    "experiments/14_ellipsoid_baseline.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/bounds.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/uncertainty.py",
    "src/private_structural_identification/gaussian.py",
    "src/private_structural_identification/real_data.py",
    "src/private_structural_identification/seeding.py",
)


def noise_scale(mechanism: str, num_scopes: int, n: int, epsilon: float) -> float:
    """Noise scale of the saved study: Laplace at epsilon, Gaussian at rho = epsilon^2 / 2."""
    if mechanism == "laplace":
        return 2 * num_scopes / (n * epsilon)
    return GaussianPrivacyAccounting(epsilon ** 2 / 2, n, num_scopes).scale


def draw_noise(mechanism: str, rng: np.random.Generator, scale: float, k: int) -> np.ndarray:
    """Noise draw in the order used by the saved study."""
    if mechanism == "laplace":
        return rng.laplace(0, scale, size=k)
    return rng.normal(0.0, scale, size=k)


def evaluate_condition(task: tuple[str, str, str, int, float]) -> dict:
    """Evaluate ELLIPSOID on one condition's 500 releases and its paired comparisons."""
    mechanism, dataset, target, n, epsilon = task
    spec = MECHANISMS[mechanism]
    benchmark = LOADERS[dataset]()
    A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
    c, k = benchmark.target_vectors[target], A.shape[0]
    c_min, c_max = float(c.min()), float(c.max())
    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
    saved_box, saved, saved_union = (
        pd.read_csv(spec[key] / f"{stem}.csv.gz")
        for key in ("box_trials", "comparator_trials", "union_trials"))
    if min(len(saved_box), len(saved), len(saved_union)) < REPLICATES:
        raise RuntimeError(f"{mechanism} {stem}: fewer than {REPLICATES} saved replicates.")
    saved_box, saved, saved_union = (frame.iloc[:REPLICATES]
                                     for frame in (saved_box, saved, saved_union))
    scale = noise_scale(mechanism, benchmark.num_scopes, n, epsilon)

    bounds = np.empty((REPLICATES, 2))
    failed = np.zeros(REPLICATES, dtype=bool)
    for rep in range(REPLICATES):
        rng = np.random.default_rng(stable_seed(
            spec["seed_namespace"], benchmark.name, target, n, epsilon, rep))
        sample = sample_empirical_distribution(p, n, rng=rng)
        release = A @ sample + draw_noise(mechanism, rng, scale, k)

        box = interval_structural_bounds(box_confidence_region(
            A, release, n, scale, domain=domain, noise=mechanism), c)
        row = saved_box.iloc[rep]
        if (not box.success) != bool(row["BOX:failed"]) or (
                box.success and (box.lower != row["BOX:lower"] or box.upper != row["BOX:upper"])):
            raise RuntimeError(f"{mechanism} {stem} replicate {rep}: regenerated release "
                               "does not reproduce the saved BOX interval.")

        result = ellipsoid_structural_bounds(ellipsoid_confidence_region(
            A, release, n, scale, noise=mechanism, domain=domain), c)
        if result.success:
            bounds[rep] = max(c_min, result.lower), min(c_max, result.upper)
        else:
            failed[rep] = True
            bounds[rep] = c_min, c_max

    truth = saved_box.truth.values
    id_low, id_up = saved_box.identified_lower.values, saved_box.identified_upper.values
    lower, upper = bounds.T
    width = upper - lower
    covered = (lower <= truth + CONTAINMENT_TOLERANCE) & (upper >= truth - CONTAINMENT_TOLERANCE) & ~failed
    set_covered = (lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE) & ~failed
    condition = {"mechanism": mechanism, "dataset": benchmark.name, "target": target,
                 "n": n, "epsilon": epsilon}
    summary = {
        **condition, "method": METHOD, "replicates": REPLICATES,
        "A_ID": float(id_up[0] - id_low[0]), "mean_width": float(width.mean()),
        "median_width": float(np.median(width)), "point_coverage": float(covered.mean()),
        "identified_set_coverage": float(set_covered.mean()), "failures": int(failed.sum()),
    }
    comparisons = []
    for comparator in COMPARATORS:
        source = {"BOX": saved_box, "FACE-UNION-KL": saved_union}.get(comparator, saved)
        differences = width - (source[f"{comparator}:upper"] - source[f"{comparator}:lower"]).values
        rng = np.random.default_rng(stable_seed(
            "ellipsoid-baseline-bootstrap-v1", mechanism, stem, comparator))
        indices = rng.integers(0, REPLICATES, size=(BOOTSTRAP_RESAMPLES, REPLICATES))
        rng = np.random.default_rng(stable_seed(
            "ellipsoid-baseline-multiplicity-v1", mechanism, stem, comparator))
        p_indices = rng.integers(0, REPLICATES, size=(MULTIPLICITY_RESAMPLES, REPLICATES))
        comparisons.append({
            **condition, "method": f"{METHOD} ({mechanism})", "comparator": comparator,
            **paired_summary(differences, indices),
            "p_value": bootstrap_p_value(differences, p_indices),
        })
    trials = pd.DataFrame({"replicate": np.arange(REPLICATES), f"{METHOD}:lower": lower,
                           f"{METHOD}:upper": upper, f"{METHOD}:failed": failed})
    return {"mechanism": mechanism, "stem": stem, "summary": summary,
            "comparisons": comparisons, "trials": trials}


def run(output_dir: Path, workers: int) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = {
        "method": METHOD,
        "region": ("chi-square ellipsoid with plug-in covariance (least-squares simplex "
                   "projection of the release plus noise variance); asymptotic"),
        "reference": "Stanley, Patil and Kuusela (2022), simultaneous strict bounds",
        "mechanisms": {name: {key: (str(value.relative_to(ROOT)) if isinstance(value, Path)
                                    else value) for key, value in spec.items()}
                       for name, spec in MECHANISMS.items()},
        "sample_sizes": list(SAMPLE_SIZES), "epsilons": list(EPSILONS),
        "replicates": REPLICATES, "alpha": .05, "comparators": list(COMPARATORS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "multiplicity_resamples": MULTIPLICITY_RESAMPLES,
        "comparison_tolerance": COMPARISON_TOLERANCE,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    tasks = [(mechanism, dataset, target, n, epsilon)
             for mechanism in MECHANISMS for dataset, loader in LOADERS.items()
             for target in loader().target_vectors
             for n in SAMPLE_SIZES for epsilon in EPSILONS]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(evaluate_condition, tasks))

    for result in results:
        trials_dir = output_dir / result["mechanism"] / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        result["trials"].to_csv(trials_dir / f"{result['stem']}.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
    summary = pd.DataFrame([result["summary"] for result in results])
    paired = holm_adjust(pd.DataFrame([row for result in results for row in result["comparisons"]]))
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_comparison.csv", index=False)
    manifest = {
        "completed": True, "conditions_per_mechanism": len(summary) // len(MECHANISMS),
        "releases": len(summary) * REPLICATES,
        "saved_box_reproduced_on_every_release": True,
        "elapsed_seconds": perf_counter() - started,
        "minimum_point_coverage": summary.groupby("mechanism").point_coverage.min().to_dict(),
        "minimum_identified_set_coverage": (
            summary.groupby("mechanism").identified_set_coverage.min().to_dict()),
        "total_failures": summary.groupby("mechanism").failures.sum().to_dict(),
        "source_commit": config["source_commit"],
        "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/ellipsoid_baseline")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.output_dir, args.workers)
