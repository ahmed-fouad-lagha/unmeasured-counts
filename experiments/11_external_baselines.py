"""External baseline on the frozen shared-release study.

Adds BOX-CP, the simultaneous workload box with exact Clopper-Pearson sampling
intervals and Bonferroni correction followed by LP projection (Moon, 2026),
using the same exact i.i.d. Laplace radius as BOX. It is evaluated on the
releases of ``results/noise_aware_certification``, regenerated from their
seeds. Before BOX-CP is computed on a release, BOX is recomputed and must
equal the saved BOX interval exactly, so every comparison uses the identical
sample and privacy noise. The frozen study is read, never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from private_structural_identification.bounds import interval_structural_bounds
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

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "results/noise_aware_certification"
METHOD = "BOX-CP"
COMPARATORS = ("BOX", "FACE-UNIFORM", "REF-UNIFORM")
COMPARISON_TOLERANCE = 1e-7
BOOTSTRAP_RESAMPLES = 1000
MULTIPLICITY_RESAMPLES = 2000
SOURCE_PATHS = (
    "experiments/11_external_baselines.py",
    "src/private_structural_identification/sampling.py",
    "src/private_structural_identification/laplace.py",
    "src/private_structural_identification/bounds.py",
    "src/private_structural_identification/real_data.py",
    "src/private_structural_identification/seeding.py",
)


def paired_summary(differences: np.ndarray, indices: np.ndarray) -> dict[str, float]:
    """Mean paired difference, percentile bootstrap interval, win and tie rates."""
    means = differences[indices].mean(axis=1)
    return {
        "mean_difference": float(differences.mean()),
        "ci_lower": float(np.quantile(means, .025)),
        "ci_upper": float(np.quantile(means, .975)),
        "win_rate": float(np.mean(differences < -COMPARISON_TOLERANCE)),
        "tie_rate": float(np.mean(np.abs(differences) <= COMPARISON_TOLERANCE)),
    }


def bootstrap_p_value(differences: np.ndarray, indices: np.ndarray) -> float:
    """Two-sided paired bootstrap p-value, floored at the resolution 1 / B."""
    means = differences[indices].mean(axis=1)
    p_value = 2 * min(float((means >= 0).mean()), float((means <= 0).mean()))
    return min(1.0, max(p_value, 1 / len(indices)))


def holm_adjust(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Holm step-down adjustment within each comparator family."""
    adjusted = comparisons.copy()
    for _, group in adjusted.groupby("comparator", sort=False):
        order = group.p_value.sort_values().index
        m = len(order)
        values = np.maximum.accumulate(
            np.minimum(1.0, (m - np.arange(m)) * adjusted.loc[order, "p_value"].values))
        adjusted.loc[order, "holm_adjusted_p"] = values
        adjusted.loc[order, "reject_holm_05"] = values <= .05
    return adjusted


def source_commit() -> str:
    """Current commit, marked dirty when tracked files differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")


def run(output_dir: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    frozen_config = json.loads((FROZEN / "config.json").read_text())
    output_dir.mkdir(parents=True, exist_ok=True)
    trials_dir = output_dir / "trials"
    trials_dir.mkdir()
    started = perf_counter()
    config = {
        "method": METHOD,
        "reference": "Moon (2026): Bonferroni per-statistic intervals and LP projection",
        "sampling_bound": "clopper_pearson", "alpha_samp": .025, "alpha_priv": .025,
        "frozen_study": str(FROZEN.relative_to(ROOT)),
        "seed_namespace": frozen_config["seed_namespace"],
        "sample_sizes": frozen_config["sample_sizes"],
        "epsilons": frozen_config["epsilons"],
        "replicates": frozen_config["replicates"],
        "comparators": list(COMPARATORS),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "multiplicity_resamples": MULTIPLICITY_RESAMPLES,
        "comparison_tolerance": COMPARISON_TOLERANCE,
        "coverage_failure_convention": "LP failures count as noncoverage with full-support width",
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    replicates = config["replicates"]
    summaries, comparisons = [], []
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
        k = A.shape[0]
        for target, c in benchmark.target_vectors.items():
            c_min, c_max = float(c.min()), float(c.max())
            for n in config["sample_sizes"]:
                for epsilon in config["epsilons"]:
                    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
                    frozen = pd.read_csv(FROZEN / "trials" / f"{stem}.csv.gz")
                    if len(frozen) != replicates:
                        raise RuntimeError(f"{stem}: expected {replicates} frozen replicates.")
                    scale = 2 * benchmark.num_scopes / (n * epsilon)
                    lower, upper = np.empty(replicates), np.empty(replicates)
                    failed = np.zeros(replicates, dtype=bool)
                    for rep in range(replicates):
                        rng = np.random.default_rng(stable_seed(
                            config["seed_namespace"], benchmark.name, target, n, epsilon, rep))
                        sample = sample_empirical_distribution(p, n, rng=rng)
                        release = A @ sample + rng.laplace(0, scale, size=k)

                        box = interval_structural_bounds(box_confidence_region(
                            A, release, n, scale, domain=domain), c)
                        saved = frozen.iloc[rep]
                        if (not box.success) != bool(saved["BOX:failed"]) or (
                                box.success and (box.lower != saved["BOX:lower"]
                                                 or box.upper != saved["BOX:upper"])):
                            raise RuntimeError(f"{stem} replicate {rep}: regenerated release "
                                               "does not reproduce the frozen BOX interval.")

                        result = interval_structural_bounds(box_confidence_region(
                            A, release, n, scale, sampling_bound="clopper_pearson",
                            domain=domain), c)
                        if result.success:
                            lower[rep], upper[rep] = result.lower, result.upper
                        else:
                            failed[rep] = True
                            lower[rep], upper[rep] = c_min, c_max

                    truth = frozen.truth.values
                    id_low, id_up = frozen.identified_lower.values, frozen.identified_upper.values
                    covered = (lower <= truth + 1e-9) & (upper >= truth - 1e-9) & ~failed
                    set_covered = (lower <= id_low + 1e-9) & (upper >= id_up - 1e-9) & ~failed
                    width = upper - lower
                    condition = {"dataset": benchmark.name, "target": target,
                                 "n": n, "epsilon": epsilon}
                    summaries.append({
                        **condition, "method": METHOD, "replicates": replicates,
                        "A_ID": float(id_up[0] - id_low[0]),
                        "mean_width": float(width.mean()), "median_width": float(np.median(width)),
                        "point_coverage": float(covered.mean()),
                        "identified_set_coverage": float(set_covered.mean()),
                        "failures": int(failed.sum()),
                    })
                    pd.DataFrame({
                        "replicate": np.arange(replicates), f"{METHOD}:lower": lower,
                        f"{METHOD}:upper": upper, f"{METHOD}:failed": failed,
                    }).to_csv(trials_dir / f"{stem}.csv.gz", index=False,
                              compression={"method": "gzip", "mtime": 0})

                    for comparator in COMPARATORS:
                        differences = width - (frozen[f"{comparator}:upper"]
                                               - frozen[f"{comparator}:lower"]).values
                        rng = np.random.default_rng(stable_seed(
                            "external-baselines-bootstrap-v1", stem, comparator))
                        indices = rng.integers(0, replicates, size=(BOOTSTRAP_RESAMPLES, replicates))
                        rng = np.random.default_rng(stable_seed(
                            "external-baselines-multiplicity-v1", stem, comparator))
                        p_indices = rng.integers(
                            0, replicates, size=(MULTIPLICITY_RESAMPLES, replicates))
                        comparisons.append({
                            **condition, "method": METHOD, "comparator": comparator,
                            **paired_summary(differences, indices),
                            "p_value": bootstrap_p_value(differences, p_indices),
                        })
                    print(f"{stem}: {METHOD}={width.mean():.4f} "
                          f"set_coverage={set_covered.mean():.3f} failures={failed.sum()}",
                          flush=True)

    summary = pd.DataFrame(summaries)
    paired = holm_adjust(pd.DataFrame(comparisons))
    summary.to_csv(output_dir / "summary.csv", index=False)
    paired.to_csv(output_dir / "paired_comparison.csv", index=False)
    manifest = {
        "completed": True, "conditions": len(summary),
        "releases": len(summary) * replicates,
        "frozen_box_reproduced_on_every_release": True,
        "elapsed_seconds": perf_counter() - started,
        "minimum_point_coverage": float(summary.point_coverage.min()),
        "minimum_identified_set_coverage": float(summary.identified_set_coverage.min()),
        "total_failures": int(summary.failures.sum()),
        "source_commit": config["source_commit"],
        "source_sha256": config["source_sha256"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/external_baselines")
    run(parser.parse_args().output_dir)
