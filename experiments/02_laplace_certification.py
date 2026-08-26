#!/usr/bin/env python3
"""Experiment 02: Laplace-Private Structural Certification and Privacy-Identification Frontier.

Milestone M2 Controlled Benchmark.

Evaluates simultaneous coverage and structural bounds under calibrated Laplace
differential privacy noise across a grid of epsilon and sample size n values.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
import numpy as np

from private_structural_identification.domains import Domain
from private_structural_identification.workloads import (
    evaluate_workload,
    marginal_operator,
)
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    LaplaceWorkloadMechanism,
    laplace_structural_certificate,
)


def wilson_score_interval(
    k: int,
    n: int,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """Compute Wilson score confidence interval for binomial proportion k / n."""
    if n == 0:
        return (0.0, 0.0)
    p_hat = float(k) / float(n)
    # 95% standard normal quantile z = 1.95996
    z = 1.95996 if confidence == 0.95 else 2.57583  # 99% fallback
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p_hat + z2 / (2.0 * float(n))) / denom
    margin = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) / float(n)) + (z2 / (4.0 * float(n) * float(n))))
    lower = max(0.0, float(center - margin))
    upper = min(1.0, float(center + margin))
    return (lower, upper)


def run_m2_benchmark(
    epsilons: list[float] | None = None,
    sample_sizes: list[int] | None = None,
    num_repetitions: int = 500,
    seed: int = 20260825,
) -> dict[str, Any]:
    if epsilons is None:
        epsilons = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    if sample_sizes is None:
        sample_sizes = [500, 2000, 10000]

    alpha = 0.05
    domain = Domain(cardinalities=[2, 2], variable_names=["X", "Y"])
    p_star = np.array([0.40, 0.10, 0.20, 0.30], dtype=np.float64)

    # Structural functional: S(p) = P(X = Y) = p(0,0) + p(1,1)
    c_structural = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    true_s = float(np.dot(c_structural, p_star))  # 0.70

    # Two workloads evaluated:
    # 1. 1-way marginals (under-identified structural baseline, M = 2 scopes, k = 4 queries)
    scopes_1way = [(0,), (1,)]
    A_1way = marginal_operator(domain, scopes_1way)
    b_1way = evaluate_workload(A_1way, p_star)

    # 2. Joint marginals (point-identified baseline, M = 1 scope, k = 4 queries)
    scopes_joint = [(0, 1)]
    A_joint = marginal_operator(domain, scopes_joint)
    b_joint = evaluate_workload(A_joint, p_star)

    workloads = {
        "one_way_marginals": {
            "name": "One-Way Marginals [(0,), (1,)]",
            "A": A_1way,
            "b_star": b_1way,
            "num_scopes": len(scopes_1way),
            "exact_identified_width": 0.80,
        },
        "joint_distribution": {
            "name": "Full Joint Marginal [(0, 1)]",
            "A": A_joint,
            "b_star": b_joint,
            "num_scopes": len(scopes_joint),
            "exact_identified_width": 0.00,
        },
    }

    grid_results = []
    frontier_summary = []

    rng = np.random.default_rng(seed)

    for w_key, w_info in workloads.items():
        A = w_info["A"]
        b_star = w_info["b_star"]
        num_scopes = w_info["num_scopes"]

        for n in sample_sizes:
            for eps in epsilons:
                accounting = LaplacePrivacyAccounting(
                    epsilon=eps,
                    sample_size=n,
                    num_scopes=num_scopes,
                    neighbor_definition="replacement",
                )
                mechanism = LaplaceWorkloadMechanism(
                    A=A,
                    accounting=accounting,
                    alpha=alpha,
                    radius_method="exact_iid",
                    domain=domain,
                )

                radius = mechanism.radius
                scale = mechanism.scale

                workload_covered_count = 0
                structural_covered_count = 0
                feasible_count = 0

                widths = []
                lower_bounds = []
                upper_bounds = []

                trial_records = []

                for trial_idx in range(num_repetitions):
                    cert = laplace_structural_certificate(
                        mechanism=mechanism,
                        b_star=b_star,
                        c=c_structural,
                        p_star=p_star,
                        rng=rng,
                    )

                    w_covered = cert.release.workload_covered
                    s_covered = bool(cert.structural_covered)
                    is_feasible = cert.structural_result.success

                    if w_covered:
                        workload_covered_count += 1
                    if s_covered:
                        structural_covered_count += 1
                    if is_feasible:
                        feasible_count += 1
                        widths.append(cert.structural_result.ambiguity)
                        lower_bounds.append(cert.structural_result.lower)
                        upper_bounds.append(cert.structural_result.upper)

                    if trial_idx < 3:  # Save first 3 trials as detailed sample records
                        trial_records.append({
                            "trial_idx": trial_idx,
                            "workload_covered": w_covered,
                            "structural_covered": s_covered,
                            "is_feasible": is_feasible,
                            "lower": cert.structural_result.lower if is_feasible else None,
                            "upper": cert.structural_result.upper if is_feasible else None,
                            "width": cert.structural_result.ambiguity if is_feasible else None,
                            "noise_sample": cert.release.noise.tolist(),
                            "noisy_workload": cert.release.noisy_workload.tolist(),
                        })

                w_cov_rate = float(workload_covered_count) / float(num_repetitions)
                s_cov_rate = float(structural_covered_count) / float(num_repetitions)
                feas_rate = float(feasible_count) / float(num_repetitions)

                w_cov_ci = wilson_score_interval(workload_covered_count, num_repetitions, confidence=0.95)
                s_cov_ci = wilson_score_interval(structural_covered_count, num_repetitions, confidence=0.95)

                mean_width = float(np.mean(widths)) if widths else float("nan")
                median_width = float(np.median(widths)) if widths else float("nan")
                p10_width = float(np.percentile(widths, 10)) if widths else float("nan")
                p90_width = float(np.percentile(widths, 90)) if widths else float("nan")

                mean_lb = float(np.mean(lower_bounds)) if lower_bounds else float("nan")
                mean_ub = float(np.mean(upper_bounds)) if upper_bounds else float("nan")

                config_res = {
                    "workload_key": w_key,
                    "workload_name": w_info["name"],
                    "n": n,
                    "epsilon": eps,
                    "alpha": alpha,
                    "nominal_coverage": 1.0 - alpha,
                    "num_repetitions": num_repetitions,
                    "sensitivity": accounting.l1_sensitivity,
                    "scale": scale,
                    "radius": radius,
                    "workload_coverage": {
                        "count": workload_covered_count,
                        "rate": w_cov_rate,
                        "ci_95": list(w_cov_ci),
                    },
                    "structural_coverage": {
                        "count": structural_covered_count,
                        "rate": s_cov_rate,
                        "ci_95": list(s_cov_ci),
                    },
                    "feasibility_rate": feas_rate,
                    "structural_width": {
                        "mean": mean_width,
                        "median": median_width,
                        "p10": p10_width,
                        "p90": p90_width,
                        "mean_lower": mean_lb,
                        "mean_upper": mean_ub,
                    },
                    "sample_trials": trial_records,
                }

                grid_results.append(config_res)

                frontier_summary.append({
                    "workload_key": w_key,
                    "n": n,
                    "epsilon": eps,
                    "radius": radius,
                    "workload_coverage_rate": w_cov_rate,
                    "structural_coverage_rate": s_cov_rate,
                    "structural_width_mean": mean_width,
                    "structural_width_median": median_width,
                })

    full_output = {
        "experiment": "02_laplace_certification",
        "frozen_configuration": {
            "domain": [2, 2],
            "variable_names": ["X", "Y"],
            "p_star": p_star.tolist(),
            "target_functional": "P(X = Y)",
            "true_functional_value": true_s,
            "alpha": alpha,
            "nominal_coverage": 1.0 - alpha,
            "epsilons": epsilons,
            "sample_sizes": sample_sizes,
            "num_repetitions": num_repetitions,
            "neighbor_definition": "replacement",
            "seed": seed,
            "radius_method": "exact_iid",
        },
        "results_grid": grid_results,
        "frontier_summary": frontier_summary,
    }

    return full_output


def main() -> None:
    results = run_m2_benchmark(
        epsilons=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0],
        sample_sizes=[500, 2000, 10000],
        num_repetitions=500,
        seed=20260825,
    )

    out_dir = Path(__file__).resolve().parent.parent / "results" / "laplace_certification"
    out_dir.mkdir(parents=True, exist_ok=True)

    full_path = out_dir / "m2_laplace_certification.json"
    frontier_path = out_dir / "m2_frontier_summary.json"

    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    with open(frontier_path, "w", encoding="utf-8") as f:
        json.dump(results["frontier_summary"], f, indent=2)

    print(f"M2 Benchmark finished. Full artifact saved to: {full_path}")
    print(f"Frontier summary saved to: {frontier_path}")

    print("\n--- Privacy-Identification Frontier (Joint Workload, point-identified base A_S^ID=0) ---")
    print(f"{'n':>7} | {'eps':>5} | {'radius':>8} | {'Workload Cov':>12} | {'Structural Cov':>14} | {'Mean Width':>10}")
    print("-" * 72)
    for row in results["frontier_summary"]:
        if row["workload_key"] == "joint_distribution":
            print(
                f"{row['n']:>7} | {row['epsilon']:>5.2f} | {row['radius']:>8.4f} | "
                f"{row['workload_coverage_rate']:>11.1%} | {row['structural_coverage_rate']:>13.1%} | "
                f"{row['structural_width_mean']:>10.4f}"
            )


if __name__ == "__main__":
    main()
