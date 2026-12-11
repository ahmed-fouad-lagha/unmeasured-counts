"""Parametric-bootstrap baseline for the identified interval.

Following the parametric bootstrap for private releases (Ferrando, Wang and
Sheldon, 2022), applied to the identified interval: the plug-in estimate
``plugin_identified_interval`` of the release gives endpoints (L_hat, U_hat) and a
fitted distribution p_hat; B synthetic releases A p_hat*_n + Z* are drawn from
p_hat with the known sample size and noise law; and the reported interval is
[q_{alpha/2}(L*), q_{1-alpha/2}(U*)]. The procedure targets the right object but
carries no finite-sample guarantee: identified-interval endpoints are only
directionally differentiable in the workload, a known failure mode of the bootstrap.

It runs on the first ``--releases`` seeded releases (default 500, all of them) of
each condition of both release studies, with ``--draws`` bootstrap releases (default
1000, as in Ferrando et al.) per interval
(Laplace: ``results/noise_aware_certification``; Gaussian:
``results/gaussian_releases``). Each release is checked against the saved BOX interval, and is
compared with the saved BOX-CP and FACE-JOINT-KL intervals on the same releases.
Conditions run in parallel worker processes; per-replicate seeds keep results
independent of the worker count.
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
    interval_structural_bounds,
    plugin_identified_interval,
)
from private_structural_identification.gaussian import GaussianPrivacyAccounting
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

from study_tools import (
    COMPARISON_TOLERANCE,
    CONTAINMENT_TOLERANCE,
    bootstrap_p_value,
    holm_adjust,
    paired_summary,
    source_commit,
)

ROOT = Path(__file__).resolve().parents[1]
METHOD = "PARAM-BOOT"
LOADERS = {"adult": load_adult_benchmark, "bank": load_bank_benchmark,
           "credit": load_credit_benchmark}
SAMPLE_SIZES = (500, 2000, 10000)
EPSILONS = (0.25, 1.0, 4.0)
RELEASES = 500
DRAWS = 1000
ALPHA = 0.05
MECHANISMS = {
    "laplace": {
        "seed_namespace": "noise-aware-v1",
        "box_trials": ROOT / "results/noise_aware_certification/trials",
        "comparator_trials": ROOT / "results/shared_release_extensions/trials",
        "joint_trials": ROOT / "results/reference_adaptation/laplace/trials",
    },
    "gaussian": {
        "seed_namespace": "gaussian-release-v1",
        "box_trials": ROOT / "results/gaussian_releases/trials",
        "comparator_trials": ROOT / "results/gaussian_releases/trials",
        "joint_trials": ROOT / "results/reference_adaptation/gaussian/trials",
    },
}
COMPARATORS = ("BOX-CP", "FACE-UNION-KL")
BOOTSTRAP_RESAMPLES = 1000
MULTIPLICITY_RESAMPLES = 2000
SOURCE_PATHS = (
    "experiments/17_parametric_bootstrap.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/bounds.py",
    "src/private_structural_identification/sampling.py",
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


def bootstrap_interval(A, c, release, n, scale, mechanism, rng,
                       draws: int) -> tuple[float, float]:
    """Percentile parametric-bootstrap interval for the identified interval."""
    _, _, fitted = plugin_identified_interval(A, release, c)
    lowers, uppers = np.empty(draws), np.empty(draws)
    for draw in range(draws):
        synthetic = (A @ sample_empirical_distribution(fitted, n, rng=rng)
                     + draw_noise(mechanism, rng, scale, A.shape[0]))
        lowers[draw], uppers[draw], _ = plugin_identified_interval(A, synthetic, c)
    return float(np.quantile(lowers, ALPHA / 2)), float(np.quantile(uppers, 1 - ALPHA / 2))


def evaluate_condition(task: tuple[str, str, str, int, float, int, int]) -> dict:
    mechanism, dataset, target, n, epsilon, releases, draws = task
    spec = MECHANISMS[mechanism]
    benchmark = LOADERS[dataset]()
    A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
    c, k = benchmark.target_vectors[target], A.shape[0]
    c_min, c_max = float(c.min()), float(c.max())
    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
    saved_box, saved, saved_joint = (
        pd.read_csv(spec[key] / f"{stem}.csv.gz").iloc[:releases]
        for key in ("box_trials", "comparator_trials", "joint_trials"))
    scale = noise_scale(mechanism, benchmark.num_scopes, n, epsilon)

    if min(len(saved_box), len(saved), len(saved_joint)) < releases:
        raise ValueError(f"{stem}: fewer than {releases} saved releases.")
    bounds = np.empty((releases, 2))
    for rep in range(releases):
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
        boot_rng = np.random.default_rng(stable_seed(
            "parametric-bootstrap-v1", mechanism, stem, rep))
        lower, upper = bootstrap_interval(A, c, release, n, scale, mechanism, boot_rng,
                                          draws)
        bounds[rep] = max(c_min, lower), min(c_max, upper)

    truth = saved_box.truth.values
    id_low, id_up = saved_box.identified_lower.values, saved_box.identified_upper.values
    lower, upper = bounds.T
    width = upper - lower
    covered = (lower <= truth + CONTAINMENT_TOLERANCE) & (upper >= truth - CONTAINMENT_TOLERANCE)
    set_covered = (lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE)
    condition = {"mechanism": mechanism, "dataset": benchmark.name, "target": target,
                 "n": n, "epsilon": epsilon}
    summary = {**condition, "method": METHOD, "replicates": releases, "draws": draws,
               "A_ID": float(id_up[0] - id_low[0]), "mean_width": float(width.mean()),
               "point_coverage": float(covered.mean()),
               "identified_set_coverage": float(set_covered.mean())}
    comparisons = []
    for comparator in COMPARATORS:
        source = saved_joint if comparator == "FACE-UNION-KL" else saved
        differences = width - (source[f"{comparator}:upper"] - source[f"{comparator}:lower"]).values
        rng = np.random.default_rng(stable_seed(
            "parametric-bootstrap-comparison-v1", mechanism, stem, comparator))
        indices = rng.integers(0, releases, size=(BOOTSTRAP_RESAMPLES, releases))
        rng = np.random.default_rng(stable_seed(
            "parametric-bootstrap-multiplicity-v1", mechanism, stem, comparator))
        p_indices = rng.integers(0, releases, size=(MULTIPLICITY_RESAMPLES, releases))
        comparisons.append({**condition, "method": f"{METHOD} ({mechanism})",
                            "comparator": comparator, **paired_summary(differences, indices),
                            "p_value": bootstrap_p_value(differences, p_indices)})
    trials = pd.DataFrame({"replicate": np.arange(releases), f"{METHOD}:lower": lower,
                           f"{METHOD}:upper": upper})
    return {"mechanism": mechanism, "stem": stem, "summary": summary,
            "comparisons": comparisons, "trials": trials}


def run(output_dir: Path, workers: int, releases: int = RELEASES,
        draws: int = DRAWS) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = {
        "method": METHOD,
        "procedure": ("percentile parametric bootstrap of the plug-in identified interval; "
                      "fitted distribution from the minimum l-infinity distance LP"),
        "reference": "Ferrando, Wang and Sheldon (2022)",
        "releases_per_condition": releases, "draws": draws, "alpha": ALPHA,
        "mechanisms": {name: {key: (str(value.relative_to(ROOT)) if isinstance(value, Path)
                                    else value) for key, value in spec.items()}
                       for name, spec in MECHANISMS.items()},
        "sample_sizes": list(SAMPLE_SIZES), "epsilons": list(EPSILONS),
        "comparators": list(COMPARATORS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "multiplicity_resamples": MULTIPLICITY_RESAMPLES,
        "comparison_tolerance": COMPARISON_TOLERANCE,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    tasks = [(mechanism, dataset, target, n, epsilon, releases, draws)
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
        "releases": len(summary) * releases, "draws_per_release": draws,
        "saved_box_reproduced_on_every_release": True,
        "elapsed_seconds": perf_counter() - started,
        "minimum_identified_set_coverage": (
            summary.groupby("mechanism").identified_set_coverage.min().to_dict()),
        "source_commit": config["source_commit"], "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/parametric_bootstrap")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--releases", type=int, default=RELEASES,
                        help="seeded releases per condition (default: %(default)s)")
    parser.add_argument("--draws", type=int, default=DRAWS,
                        help="bootstrap releases per interval (default: %(default)s)")
    args = parser.parse_args()
    run(args.output_dir, args.workers, args.releases, args.draws)
