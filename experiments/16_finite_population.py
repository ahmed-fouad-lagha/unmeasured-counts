"""Finite-population (census) releases: no sampling term.

Each benchmark dataset is treated as the whole population of N records, so the
released workload is b_tilde = b_star + Z with b_star the exact population
marginals and noise calibrated to N: Laplace s = 2 M / (N epsilon) or Gaussian
sigma = sqrt(M / rho) / N with rho = epsilon^2 / 2. All of alpha goes to privacy
noise (JointSamplingPrivacyBudget.finite_population). Methods:

- BOX: b_tilde +/- r_priv projected onto the target (sampling_bound="none");
- FACE-KL: FACE directions from the uniform reference, finite-population endpoints;
- FACE-JOINT-KL: the jointly certified candidates of experiment 13, finite-population
  endpoints (labelled FACE-UNION-KL in result files, as in experiment 13).

With the finite-population budget, direction selection and certification both use the
privacy term alone. Containment is measured against the exact identified interval of
the population marginals.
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
    JointSamplingPrivacyBudget,
    box_confidence_region,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import (
    directional_endpoints,
    intersected_endpoints,
)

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
RECORDS = ROOT / "results/real_data_benchmark/dataset_summary.csv"
EPSILONS = (0.25, 1.0, 4.0)
REPLICATES = 500
NUM_REFERENCES = 300
METHODS = ("BOX", "FACE-UNIFORM-KL", "FACE-UNION-KL")
COMPARATORS = {"FACE-UNIFORM-KL": ("BOX",), "FACE-UNION-KL": ("BOX", "FACE-UNIFORM-KL")}
BOOTSTRAP_RESAMPLES = 1000
MULTIPLICITY_RESAMPLES = 2000
SOURCE_PATHS = (
    "experiments/16_finite_population.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/target_aware.py",
    "src/private_structural_identification/noise_aware.py",
    "src/private_structural_identification/gaussian.py",
    "src/private_structural_identification/bounds.py",
    "src/private_structural_identification/real_data.py",
    "src/private_structural_identification/seeding.py",
)


def population_size(benchmark, records: dict[str, int]) -> int:
    """Record count N of the benchmark, checked against the population vector."""
    size = records[benchmark.name]
    counts = benchmark.P_pop * size
    if not np.allclose(counts, np.round(counts), atol=1e-6):
        raise RuntimeError(f"{benchmark.name}: N = {size} does not make N * P_pop integral.")
    return size


def noise_scale(mechanism: str, num_scopes: int, size: int, epsilon: float) -> float:
    if mechanism == "laplace":
        return 2 * num_scopes / (size * epsilon)
    return GaussianPrivacyAccounting(epsilon ** 2 / 2, size, num_scopes).scale


def run(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trials"
    trials_dir.mkdir()
    records = dict(pd.read_csv(RECORDS)[["dataset", "raw_records"]].itertuples(index=False))
    budget = JointSamplingPrivacyBudget.finite_population(0.05)
    started = perf_counter()
    config = {
        "setting": "finite population: release of all N records, b_hat = b_star",
        "records": {k: int(v) for k, v in records.items()},
        "epsilons": list(EPSILONS), "gaussian_rho": "epsilon^2 / 2",
        "replicates": REPLICATES, "alpha_priv": budget.alpha_priv, "alpha_samp": 0.0,
        "methods": list(METHODS),
        "comparators": {m: list(c) for m, c in COMPARATORS.items()},
        "num_references": NUM_REFERENCES, "seed_namespace": "finite-population-v1",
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
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
        k, b_star, size = A.shape[0], A @ p, population_size(benchmark, records)
        uniform = np.full(len(p), 1 / len(p))
        for target, c in benchmark.target_vectors.items():
            polytope = WorkloadPolytope(A, b_star)
            id_low, id_up = float(polytope.minimize(c).fun), float(polytope.maximize(c).fun)
            c_min, c_max = float(c.min()), float(c.max())
            for mechanism in ("laplace", "gaussian"):
                for epsilon in EPSILONS:
                    scale = noise_scale(mechanism, benchmark.num_scopes, size, epsilon)
                    stem = f"{mechanism}-{benchmark.name}-{target}-{epsilon:g}"
                    face = find_noise_aware_dual_directions(
                        A, c, size, scale, uniform, budget=budget, noise=mechanism).dual_pair
                    candidates = candidate_dual_directions(
                        A, c, size, scale, domain,
                        np.random.default_rng(stable_seed("finite-population-candidates-v1",
                                                          mechanism, benchmark.name, target,
                                                          epsilon)),
                        num_references=NUM_REFERENCES, budget=budget, noise=mechanism)

                    bounds = {m: np.empty((REPLICATES, 2)) for m in METHODS}
                    failed = {m: np.zeros(REPLICATES, dtype=bool) for m in METHODS}
                    for rep in range(REPLICATES):
                        rng = np.random.default_rng(stable_seed(
                            "finite-population-v1", mechanism, benchmark.name, target,
                            epsilon, rep))
                        noise = (rng.laplace(0, scale, size=k) if mechanism == "laplace"
                                 else rng.normal(0.0, scale, size=k))
                        release = b_star + noise
                        box = interval_structural_bounds(box_confidence_region(
                            A, release, size, scale, budget=budget, sampling_bound="none",
                            domain=domain, noise=mechanism), c)
                        if box.success:
                            bounds["BOX"][rep] = box.lower, box.upper
                        else:
                            failed["BOX"][rep] = True
                            bounds["BOX"][rep] = c_min, c_max
                        for method, endpoints in (
                                ("FACE-UNIFORM-KL", directional_endpoints(
                                    A, face, release, size, scale, budget=budget,
                                    bound="one_sided_kl", noise=mechanism,
                                    finite_population=True)),
                                ("FACE-UNION-KL", intersected_endpoints(
                                    A, candidates, release, size, scale, budget=budget,
                                    noise=mechanism, finite_population=True))):
                            *interval, crossed = clip(*endpoints, c_min, c_max)
                            bounds[method][rep], failed[method][rep] = interval, crossed

                    condition = {"mechanism": mechanism, "dataset": benchmark.name,
                                 "target": target, "N": size, "epsilon": epsilon}
                    widths, columns = {}, {"replicate": np.arange(REPLICATES)}
                    for method in METHODS:
                        lower, upper = bounds[method].T
                        widths[method] = upper - lower
                        contained = ((lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE)
                                     & ~failed[method])
                        summaries.append({
                            **condition, "method": method, "A_ID": id_up - id_low,
                            "candidates": len(candidates) if method == "FACE-UNION-KL" else 1,
                            "mean_width": float(widths[method].mean()),
                            "identified_set_coverage": float(contained.mean()),
                            "failures": int(failed[method].sum()),
                        })
                        columns.update({f"{method}:lower": lower, f"{method}:upper": upper,
                                        f"{method}:failed": failed[method]})
                    pd.DataFrame(columns).to_csv(trials_dir / f"{stem}.csv.gz", index=False,
                                                 compression={"method": "gzip", "mtime": 0})
                    for method, names in COMPARATORS.items():
                        for comparator in names:
                            differences = widths[method] - widths[comparator]
                            rng = np.random.default_rng(stable_seed(
                                "finite-population-bootstrap-v1", stem, method, comparator))
                            indices = rng.integers(0, REPLICATES,
                                                   size=(BOOTSTRAP_RESAMPLES, REPLICATES))
                            rng = np.random.default_rng(stable_seed(
                                "finite-population-multiplicity-v1", stem, method, comparator))
                            p_indices = rng.integers(0, REPLICATES,
                                                     size=(MULTIPLICITY_RESAMPLES, REPLICATES))
                            comparisons.append({
                                **condition, "method": method, "comparator": comparator,
                                **paired_summary(differences, indices),
                                "p_value": bootstrap_p_value(differences, p_indices),
                            })
                    print(f"{stem}: K={len(candidates)} " + ", ".join(
                        f"{m}={widths[m].mean():.4f}" for m in METHODS), flush=True)

    summary = pd.DataFrame(summaries)
    paired = holm_adjust(pd.DataFrame(comparisons))
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_comparison.csv", index=False)
    manifest = {
        "completed": True, "conditions": len(summary) // len(METHODS),
        "elapsed_seconds": perf_counter() - started,
        "minimum_identified_set_coverage": summary.groupby("method")
        .identified_set_coverage.min().to_dict(),
        "total_failures": summary.groupby("method").failures.sum().to_dict(),
        "source_commit": config["source_commit"],
        "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/finite_population")
    run(parser.parse_args().output_dir)
