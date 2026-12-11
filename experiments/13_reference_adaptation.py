"""Valid reference adaptation by jointly certified candidate directions.

For each condition, before any certification data is drawn, the distinct FACE
direction pairs are collected over the uniform reference and 300 product
references with Dirichlet(1) one-way marginals (``candidate_dual_directions``).
FACE-UNION-KL certifies all K candidates at alpha / K each with one-sided KL
endpoints and reports their intersection (``intersected_endpoints``), which stays
valid by a union bound while adapting to the release. With ``--include-ref``, the
REF pair selected at the uniform reference joins the candidates
(FACE-REF-JOINT-KL), combining REF's smaller radius with reference adaptation.

The method is evaluated on the releases of both shared-release studies,
regenerated from their seeds: the Laplace releases of
``results/noise_aware_certification`` and the Gaussian releases of
``results/gaussian_releases``. Each regenerated release must reproduce the saved
BOX interval exactly. Comparators are read from the saved trial files.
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

from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.gaussian import GaussianPrivacyAccounting
from private_structural_identification.noise_aware import (
    candidate_dual_directions,
    find_noise_aware_dual_directions,
)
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
from private_structural_identification.target_aware import intersected_endpoints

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
METHOD = "FACE-UNION-KL"
REF_METHOD = "FACE-REF-JOINT-KL"
NUM_REFERENCES = 300
CONCENTRATION = 1.0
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
COMPARATORS = ("BOX", "BOX-CP", "FACE-UNIFORM-KL")
REF_COMPARATORS = COMPARATORS + ("REF-UNIFORM-KL", "FACE-UNION-KL")
BOOTSTRAP_RESAMPLES = 1000
MULTIPLICITY_RESAMPLES = 2000
SOURCE_PATHS = (
    "experiments/13_reference_adaptation.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/noise_aware.py",
    "src/private_structural_identification/target_aware.py",
    "src/private_structural_identification/gaussian.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/bounds.py",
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


def same_pair(first, second) -> bool:
    """True when two dual pairs coincide up to solver tolerance."""
    return (np.allclose(first.lambda_upper, second.lambda_upper, rtol=0, atol=1e-9)
            and np.allclose(first.mu_lower, second.mu_lower, rtol=0, atol=1e-9)
            and abs(first.nu_upper - second.nu_upper) <= 1e-9
            and abs(first.eta_lower - second.eta_lower) <= 1e-9)


def run(output_dir: Path, include_ref: bool = False) -> None:
    method = REF_METHOD if include_ref else METHOD
    comparators = REF_COMPARATORS if include_ref else COMPARATORS
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = {
        "method": method, "include_ref": include_ref,
        "candidates": "uniform reference plus product references with Dirichlet one-way marginals",
        "num_references": NUM_REFERENCES, "concentration": CONCENTRATION,
        "candidate_seed_namespace": "reference-candidates-v1",
        "certificate": "one-sided KL endpoints at alpha / K per candidate, intersected",
        "mechanisms": {name: {"seed_namespace": spec["seed_namespace"],
                              "box_trials": str(spec["box_trials"].relative_to(ROOT)),
                              "comparator_trials": str(spec["comparator_trials"].relative_to(ROOT))}
                       for name, spec in MECHANISMS.items()},
        "sample_sizes": list(SAMPLE_SIZES), "epsilons": list(EPSILONS),
        "replicates": REPLICATES, "alpha_samp": .025, "alpha_priv": .025,
        "comparators": list(comparators),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "multiplicity_resamples": MULTIPLICITY_RESAMPLES,
        "comparison_tolerance": COMPARISON_TOLERANCE,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    summaries, comparisons = [], []
    for mechanism, spec in MECHANISMS.items():
        trials_dir = output_dir / mechanism / "trials"
        trials_dir.mkdir(parents=True)
        for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
            benchmark = loader()
            A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
            k = A.shape[0]
            for target, c in benchmark.target_vectors.items():
                c_min, c_max = float(c.min()), float(c.max())
                for n in SAMPLE_SIZES:
                    for epsilon in EPSILONS:
                        stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
                        saved_box = pd.read_csv(spec["box_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
                        saved = pd.read_csv(spec["comparator_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
                        scale = noise_scale(mechanism, benchmark.num_scopes, n, epsilon)
                        # Candidates are fixed before any certification data is drawn.
                        candidates = candidate_dual_directions(
                            A, c, n, scale, domain,
                            np.random.default_rng(stable_seed(
                                "reference-candidates-v1", mechanism, benchmark.name,
                                target, n, epsilon)),
                            num_references=NUM_REFERENCES, concentration=CONCENTRATION,
                            noise=mechanism)
                        if include_ref:
                            ref_pair = find_noise_aware_dual_directions(
                                A, c, n, scale, np.full(len(p), 1 / len(p)),
                                selection="reference_radius", noise=mechanism).dual_pair
                            if not any(same_pair(ref_pair, pair) for pair in candidates):
                                candidates.append(ref_pair)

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
                                    box.success and (box.lower != row["BOX:lower"]
                                                     or box.upper != row["BOX:upper"])):
                                raise RuntimeError(f"{mechanism} {stem} replicate {rep}: "
                                                   "regenerated release does not reproduce "
                                                   "the saved BOX interval.")

                            *interval, crossed = clip(*intersected_endpoints(
                                A, candidates, release, n, scale, bound="one_sided_kl",
                                noise=mechanism), c_min, c_max)
                            bounds[rep], failed[rep] = interval, crossed

                        truth = saved_box.truth.values
                        id_low = saved_box.identified_lower.values
                        id_up = saved_box.identified_upper.values
                        lower, upper = bounds.T
                        width = upper - lower
                        covered = (lower <= truth + CONTAINMENT_TOLERANCE) & (upper >= truth - CONTAINMENT_TOLERANCE) & ~failed
                        set_covered = (lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE) & ~failed
                        condition = {"mechanism": mechanism, "dataset": benchmark.name,
                                     "target": target, "n": n, "epsilon": epsilon}
                        summaries.append({
                            **condition, "method": method, "candidates": len(candidates),
                            "replicates": REPLICATES, "A_ID": float(id_up[0] - id_low[0]),
                            "mean_width": float(width.mean()),
                            "median_width": float(np.median(width)),
                            "point_coverage": float(covered.mean()),
                            "identified_set_coverage": float(set_covered.mean()),
                            "failures": int(failed.sum()),
                        })
                        pd.DataFrame({
                            "replicate": np.arange(REPLICATES), f"{method}:lower": lower,
                            f"{method}:upper": upper, f"{method}:failed": failed,
                        }).to_csv(trials_dir / f"{stem}.csv.gz", index=False,
                                  compression={"method": "gzip", "mtime": 0})

                        for comparator in comparators:
                            source = (saved_box if comparator == "BOX" else
                                      pd.read_csv(spec["union_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
                                      if comparator == "FACE-UNION-KL" else saved)
                            differences = width - (source[f"{comparator}:upper"]
                                                   - source[f"{comparator}:lower"]).values
                            rng = np.random.default_rng(stable_seed(
                                "reference-adaptation-bootstrap-v1", mechanism, stem, comparator))
                            indices = rng.integers(0, REPLICATES,
                                                   size=(BOOTSTRAP_RESAMPLES, REPLICATES))
                            rng = np.random.default_rng(stable_seed(
                                "reference-adaptation-multiplicity-v1", mechanism, stem,
                                comparator))
                            p_indices = rng.integers(0, REPLICATES,
                                                     size=(MULTIPLICITY_RESAMPLES, REPLICATES))
                            comparisons.append({
                                **condition, "method": f"{method} ({mechanism})",
                                "comparator": comparator,
                                **paired_summary(differences, indices),
                                "p_value": bootstrap_p_value(differences, p_indices),
                            })
                        print(f"{mechanism} {stem}: K={len(candidates)} "
                              f"{method}={width.mean():.4f} set_coverage={set_covered.mean():.3f}",
                              flush=True)

    summary = pd.DataFrame(summaries)
    paired = holm_adjust(pd.DataFrame(comparisons))
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_comparison.csv", index=False)
    manifest = {
        "completed": True, "conditions_per_mechanism": len(summary) // len(MECHANISMS),
        "releases": len(summary) * REPLICATES,
        "saved_box_reproduced_on_every_release": True,
        "elapsed_seconds": perf_counter() - started,
        "candidates_range": [int(summary.candidates.min()), int(summary.candidates.max())],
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
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--include-ref", action="store_true",
                        help="add the uniform-reference REF pair to the candidates")
    args = parser.parse_args()
    default = "reference_adaptation_ref" if args.include_ref else "reference_adaptation"
    run(args.output_dir or ROOT / "results" / default, args.include_ref)
