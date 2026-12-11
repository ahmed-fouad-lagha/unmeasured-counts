"""Private-PGM point estimates on both release studies.

Private-PGM (McKenna, Sheldon and Miklau, 2019; the ``mbi`` package) fits a
graphical model to the noisy marginals: each released marginal is a measurement
with its true noise standard deviation (sqrt(2) s for Laplace, sigma for Gaussian),
estimated by mirror descent on the weighted L2 loss. The target estimate is
c^T p_hat for the fitted joint p_hat. It is a point estimate with no uncertainty
statement, so it is summarized by its error against the truth and by how often it
falls inside the identified interval, beside the saved FACE-UNION-KL coverage.

Releases are the regenerated Laplace releases of ``results/noise_aware_certification``
and Gaussian releases of ``results/gaussian_releases``; each must reproduce the saved
BOX interval exactly. Conditions run in spawned worker processes (JAX is not
fork-safe); per-replicate seeds keep results independent of the worker count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from private_structural_identification.bounds import interval_structural_bounds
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

from study_tools import CONTAINMENT_TOLERANCE, source_commit

ROOT = Path(__file__).resolve().parents[1]
METHOD = "PRIVATE-PGM"
LOADERS = {"adult": load_adult_benchmark, "bank": load_bank_benchmark,
           "credit": load_credit_benchmark}
SAMPLE_SIZES = (500, 2000, 10000)
EPSILONS = (0.25, 1.0, 4.0)
REPLICATES = 500
MAX_ITERATIONS = 20000
# mbi stops once the normalized primal-dual gap is <= TOLERANCE (its default 1e-3
# stopped after 100-300 iterations and moved estimates by up to 3e-3).
TOLERANCE = 1e-7
CALLBACK_EVERY = 50  # mbi checks the gap every 50 iterations
MECHANISMS = {
    "laplace": {
        "seed_namespace": "noise-aware-v1",
        "box_trials": ROOT / "results/noise_aware_certification/trials",
        "union_trials": ROOT / "results/reference_adaptation/laplace/trials",
    },
    "gaussian": {
        "seed_namespace": "gaussian-release-v1",
        "box_trials": ROOT / "results/gaussian_releases/trials",
        "union_trials": ROOT / "results/reference_adaptation/gaussian/trials",
    },
}
SOURCE_PATHS = (
    "experiments/15_private_pgm_baseline.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/gaussian.py",
    "src/private_structural_identification/real_data.py",
    "src/private_structural_identification/seeding.py",
)


def configure_jax() -> None:
    """Float64 and no persistent compilation cache, as recommended by mbi."""
    import jax
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_enable_compilation_cache", False)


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
    """Fit Private-PGM on one condition's releases and summarize its point estimates."""
    import mbi

    mechanism, dataset, target, n, epsilon = task
    spec = MECHANISMS[mechanism]
    benchmark = LOADERS[dataset]()
    A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
    c, k = benchmark.target_vectors[target], A.shape[0]
    cardinalities = list(domain.cardinalities)
    names = tuple(f"x{i}" for i in range(len(cardinalities)))
    mbi_domain = mbi.Domain(names, cardinalities)
    blocks, row = [], 0
    for scope in benchmark.scopes:
        size = int(np.prod([cardinalities[v] for v in scope]))
        blocks.append((tuple(names[v] for v in scope), row, row + size))
        row += size
    if row != k:
        raise RuntimeError("Workload rows do not match the marginal scopes.")

    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
    saved_box = pd.read_csv(spec["box_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
    saved_union = pd.read_csv(spec["union_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
    scale = noise_scale(mechanism, benchmark.num_scopes, n, epsilon)
    stddev = float(np.sqrt(2.0) * scale) if mechanism == "laplace" else float(scale)

    estimates = np.empty(REPLICATES)
    iterations = np.empty(REPLICATES, dtype=np.int64)
    for rep in range(REPLICATES):
        rng = np.random.default_rng(stable_seed(
            spec["seed_namespace"], benchmark.name, target, n, epsilon, rep))
        sample = sample_empirical_distribution(p, n, rng=rng)
        release = A @ sample + draw_noise(mechanism, rng, scale, k)

        box = interval_structural_bounds(box_confidence_region(
            A, release, n, scale, domain=domain, noise=mechanism), c)
        saved = saved_box.iloc[rep]
        if (not box.success) != bool(saved["BOX:failed"]) or (
                box.success and (box.lower != saved["BOX:lower"] or box.upper != saved["BOX:upper"])):
            raise RuntimeError(f"{mechanism} {stem} replicate {rep}: regenerated release "
                               "does not reproduce the saved BOX interval.")

        measurements = [mbi.LinearMeasurement(release[start:stop], clique, stddev=stddev)
                        for clique, start, stop in blocks]
        checks = [0]

        def count(_marginals, checks=checks):
            checks[0] += 1

        model = mbi.estimation.MirrorDescent().estimate(
            mbi_domain, measurements, known_total=1.0, iters=MAX_ITERATIONS,
            tol=TOLERANCE, callback_fn=count)
        iterations[rep] = checks[0] * CALLBACK_EVERY
        joint = np.asarray(model.project(names).datavector(), dtype=np.float64)
        estimates[rep] = float(c @ joint)

    truth = saved_box.truth.values
    id_low, id_up = saved_box.identified_lower.values, saved_box.identified_upper.values
    errors = estimates - truth
    inside = (estimates >= id_low - CONTAINMENT_TOLERANCE) & (estimates <= id_up + CONTAINMENT_TOLERANCE)
    union_low, union_up = saved_union["FACE-UNION-KL:lower"], saved_union["FACE-UNION-KL:upper"]
    union_covers = ((union_low <= id_low + CONTAINMENT_TOLERANCE) & (union_up >= id_up - CONTAINMENT_TOLERANCE)
                    & ~saved_union["FACE-UNION-KL:failed"]).values
    summary = {
        "mechanism": mechanism, "dataset": benchmark.name, "target": target, "n": n,
        "epsilon": epsilon, "method": METHOD, "replicates": REPLICATES,
        "truth": float(truth[0]), "identified_lower": float(id_low[0]),
        "identified_upper": float(id_up[0]), "A_ID": float(id_up[0] - id_low[0]),
        "mean_estimate": float(estimates.mean()), "bias": float(errors.mean()),
        "mean_absolute_error": float(np.abs(errors).mean()),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        # Undefined for point-identified targets, where it would require exact equality.
        "inside_identified_interval": (float(inside.mean()) if id_up[0] - id_low[0] > 1e-9
                                       else float("nan")),
        "median_iterations": float(np.median(iterations)),
        "max_iterations": int(iterations.max()),
        "fits_at_iteration_cap": int((iterations >= MAX_ITERATIONS).sum()),
        "face_union_kl_identified_coverage": float(union_covers.mean()),
        "face_union_kl_mean_width": float((union_up - union_low).mean()),
    }
    trials = pd.DataFrame({"replicate": np.arange(REPLICATES), f"{METHOD}:estimate": estimates,
                           f"{METHOD}:iterations": iterations})
    return {"mechanism": mechanism, "stem": stem, "summary": summary, "trials": trials}


def run(output_dir: Path, workers: int) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    import mbi

    output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    config = {
        "method": METHOD,
        "estimator": "mbi MirrorDescent on the weighted L2 marginal loss, known_total = 1",
        "max_iterations": MAX_ITERATIONS, "gap_tolerance": TOLERANCE,
        "measurement_stddev": "sqrt(2) s for Laplace, sigma for Gaussian",
        "reference": "McKenna, Sheldon and Miklau (2019), Private-PGM",
        "mechanisms": {name: {key: (str(value.relative_to(ROOT)) if isinstance(value, Path)
                                    else value) for key, value in spec.items()}
                       for name, spec in MECHANISMS.items()},
        "sample_sizes": list(SAMPLE_SIZES), "epsilons": list(EPSILONS),
        "replicates": REPLICATES, "jax_x64": True, "jax_compilation_cache": False,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "mbi": getattr(mbi, "__version__", "2.1.0"),
        "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    tasks = [(mechanism, dataset, target, n, epsilon)
             for mechanism in MECHANISMS for dataset, loader in LOADERS.items()
             for target in loader().target_vectors
             for n in SAMPLE_SIZES for epsilon in EPSILONS]
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn"),
                             initializer=configure_jax) as pool:
        results = list(pool.map(evaluate_condition, tasks))

    for result in results:
        trials_dir = output_dir / result["mechanism"] / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        result["trials"].to_csv(trials_dir / f"{result['stem']}.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
    summary = pd.DataFrame([result["summary"] for result in results])
    summary.to_csv(output_dir / "summary.csv", index=False)
    manifest = {
        "completed": True, "conditions_per_mechanism": len(summary) // len(MECHANISMS),
        "releases": len(summary) * REPLICATES,
        "saved_box_reproduced_on_every_release": True,
        "elapsed_seconds": perf_counter() - started,
        "mean_absolute_error": summary.groupby("mechanism").mean_absolute_error.mean().to_dict(),
        "minimum_inside_identified_interval": (
            summary.groupby("mechanism").inside_identified_interval.min().to_dict()),
        "source_commit": config["source_commit"],
        "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    configure_jax()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/private_pgm_baseline")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run(args.output_dir, args.workers)
