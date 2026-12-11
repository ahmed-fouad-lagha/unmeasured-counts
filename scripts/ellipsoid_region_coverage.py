"""How often the ELLIPSOID baseline's chi-square region contains the population workload.

The ELLIPSOID baseline (``experiments/14_ellipsoid_baseline.py``) certifies the
identified interval through the region
    { b : (b - b_tilde)^T Sigma_hat^{-1} (b - b_tilde) <= chi2_{k, 0.95} },
with the plug-in covariance Sigma_hat of ``ellipsoid_confidence_region``. Its
interval contains the identified interval whenever the region contains the
population workload b* = A p*, so the region's own coverage of b* is the quantity
its nominal level refers to. This script regenerates the 500 seeded releases of
every condition of both release studies (the same seeds as the saved trials)
and records how often the region contains b*, with the plug-in covariance and
with the true covariance (A diag(p*) A^T - b* b*^T) / n + v I.

No interval is recomputed; the script only evaluates quadratic forms.
Usage: ``PYTHONPATH=src:experiments python scripts/ellipsoid_region_coverage.py``
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from private_structural_identification.sampling import (
    ellipsoid_confidence_region,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ellipsoid_region_coverage"
spec = importlib.util.spec_from_file_location(
    "ellipsoid_study", ROOT / "experiments/14_ellipsoid_baseline.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def main() -> None:
    rows = []
    for mechanism, mechanism_spec in study.MECHANISMS.items():
        for dataset, loader in study.LOADERS.items():
            benchmark = loader()
            A, p = benchmark.A_workload, benchmark.P_pop
            k = A.shape[0]
            b_star = A @ p
            threshold = chi2.ppf(0.95, k)
            sampling_true = A @ (p[:, None] * A.T) - np.outer(b_star, b_star)
            for target in benchmark.target_vectors:
                for n in study.SAMPLE_SIZES:
                    for epsilon in study.EPSILONS:
                        scale = study.noise_scale(mechanism, benchmark.num_scopes, n, epsilon)
                        variance = 2 * scale ** 2 if mechanism == "laplace" else scale ** 2
                        true_cov = sampling_true / n + variance * np.eye(k)
                        plug, oracle = [], []
                        for rep in range(study.REPLICATES):
                            rng = np.random.default_rng(stable_seed(
                                mechanism_spec["seed_namespace"], benchmark.name, target, n,
                                epsilon, rep))
                            sample = sample_empirical_distribution(p, n, rng=rng)
                            release = A @ sample + study.draw_noise(mechanism, rng, scale, k)
                            region = ellipsoid_confidence_region(A, release, n, scale,
                                                                 noise=mechanism)
                            d = release - b_star
                            plug.append(d @ np.linalg.solve(region.covariance, d) <= threshold)
                            oracle.append(d @ np.linalg.solve(true_cov, d) <= threshold)
                        rows.append({"mechanism": mechanism, "dataset": benchmark.name,
                                     "target": target, "n": n, "epsilon": epsilon,
                                     "releases": study.REPLICATES,
                                     "plug_in_region_coverage": float(np.mean(plug)),
                                     "true_covariance_region_coverage": float(np.mean(oracle))})
    OUT.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "summary.csv", index=False)
    by = frame.groupby("mechanism")
    report = {
        "nominal": 0.95,
        "plug_in_min": by.plug_in_region_coverage.min().to_dict(),
        "plug_in_mean": by.plug_in_region_coverage.mean().round(4).to_dict(),
        "plug_in_conditions_below_095": by.plug_in_region_coverage.apply(
            lambda s: int((s < 0.95).sum())).to_dict(),
        "true_covariance_min": by.true_covariance_region_coverage.min().to_dict(),
        "true_covariance_mean": by.true_covariance_region_coverage.mean().round(4).to_dict(),
        "conditions_per_mechanism": int(len(frame) // 2),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    worst = frame.sort_values("plug_in_region_coverage").head(8)
    print(worst.to_string(index=False))


if __name__ == "__main__":
    main()
