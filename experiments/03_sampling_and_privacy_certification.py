#!/usr/bin/env python3
"""Experiment 03: Population Structural Certification Under Sampling + Differential Privacy.

Milestone M3 Controlled Benchmark & Nested Uncertainty Comparison.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any
import numpy as np

from private_structural_identification.domains import Domain
from private_structural_identification.workloads import (
    evaluate_workload,
    marginal_operator,
)
from private_structural_identification.bounds import (
    WorkloadPolytope,
    linear_structural_interval,
    interval_structural_bounds,
)
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    laplace_simultaneous_radius,
)
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    hoeffding_simultaneous_radius,
    population_structural_certificate,
    sample_empirical_distribution,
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
    z = 1.95996 if confidence == 0.95 else 2.57583
    z2 = z * z
    denom = 1.0 + z2 / float(n)
    center = (p_hat + z2 / (2.0 * float(n))) / denom
    margin = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) / float(n)) + (z2 / (4.0 * float(n) * float(n))))
    lower = max(0.0, float(center - margin))
    upper = min(1.0, float(center + margin))
    return (lower, upper)


def run_m3_benchmark(
    sample_sizes: list[int] | None = None,
    epsilons: list[float] | None = None,
    num_repetitions: int = 500,
    seed: int = 20260825,
) -> dict[str, Any]:
    if sample_sizes is None:
        sample_sizes = [100, 500, 2000, 10000]
    if epsilons is None:
        epsilons = [0.25, 1.0, 4.0, 8.0]

    alpha_total = 0.05
    budget = JointSamplingPrivacyBudget.equal_split(alpha_total)  # 0.025 / 0.025

    domain = Domain(cardinalities=[2, 2], variable_names=["X", "Y"])
    P = np.array([0.40, 0.10, 0.20, 0.30], dtype=np.float64)
    c_structural = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    true_s = float(np.dot(c_structural, P))  # 0.70

    scopes_1way = [(0,), (1,)]
    A_1way = marginal_operator(domain, scopes_1way)

    scopes_joint = [(0, 1)]
    A_joint = marginal_operator(domain, scopes_joint)

    workloads = {
        "one_way_marginals": {
            "name": "One-Way Marginals [(0,), (1,)]",
            "A": A_1way,
            "num_scopes": len(scopes_1way),
        },
        "joint_distribution": {
            "name": "Full Joint Marginal [(0, 1)]",
            "A": A_joint,
            "num_scopes": len(scopes_joint),
        },
    }

    rng = np.random.default_rng(seed)

    coverage_rows = []
    decomposition_rows = []
    summary_grid = []

    for w_key, w_info in workloads.items():
        A = w_info["A"]
        num_scopes = w_info["num_scopes"]
        num_queries = A.shape[0]
        b_pop = A @ P

        # A. Identification Only baseline
        poly_exact = WorkloadPolytope(A, b_pop, domain=domain)
        res_exact = linear_structural_interval(poly_exact, c_structural)
        a_id = float(res_exact.width)

        for n in sample_sizes:
            # B. Sampling Only (no DP) radius at nominal alpha_total
            r_samp_pure = hoeffding_simultaneous_radius(
                num_queries=num_queries,
                sample_size=n,
                alpha=alpha_total,
            )

            for eps in epsilons:
                accounting = LaplacePrivacyAccounting(
                    epsilon=eps,
                    sample_size=n,
                    num_scopes=num_scopes,
                    neighbor_definition="replacement",
                )

                r_samp = hoeffding_simultaneous_radius(
                    num_queries=num_queries,
                    sample_size=n,
                    alpha=budget.alpha_samp,
                )
                r_priv = laplace_simultaneous_radius(
                    scale=accounting.scale,
                    num_queries=num_queries,
                    alpha=budget.alpha_priv,
                    method="exact_iid",
                )
                r_tot = r_samp + r_priv

                # Trackers
                samp_cov_count = 0
                priv_cov_count = 0
                pop_w_cov_count = 0
                pop_s_cov_count = 0
                feasible_count = 0

                widths_id_samp_dp = []
                widths_id_samp_pure = []

                for _ in range(num_repetitions):
                    # 1. Empirical sampling draw
                    P_hat = sample_empirical_distribution(P, n=n, rng=rng)
                    b_hat = A @ P_hat

                    # 2. Privacy noise draw
                    noise = rng.laplace(loc=0.0, scale=accounting.scale, size=num_queries)
                    b_tilde = b_hat + noise

                    # 3. Coverage checks
                    s_cov = bool(np.all(np.abs(b_hat - b_pop) <= r_samp + 1e-14))
                    p_cov = bool(np.all(np.abs(b_tilde - b_hat) <= r_priv + 1e-14))
                    pw_cov = bool(np.all(np.abs(b_tilde - b_pop) <= r_tot + 1e-14))

                    if s_cov:
                        samp_cov_count += 1
                    if p_cov:
                        priv_cov_count += 1
                    if pw_cov:
                        pop_w_cov_count += 1

                    # 4. Identification + Sampling (pure, no DP)
                    w_samp_pure = IntervalWorkload(
                        A=A,
                        lower=b_hat - r_samp_pure,
                        upper=b_hat + r_samp_pure,
                        domain=domain,
                    )
                    res_samp_pure = interval_structural_bounds(w_samp_pure, c_structural)
                    if res_samp_pure.success:
                        widths_id_samp_pure.append(res_samp_pure.ambiguity)

                    # 5. Identification + Sampling + Privacy (combined)
                    w_combined = IntervalWorkload(
                        A=A,
                        lower=b_tilde - r_tot,
                        upper=b_tilde + r_tot,
                        domain=domain,
                    )
                    res_combined = interval_structural_bounds(w_combined, c_structural)

                    if res_combined.success:
                        feasible_count += 1
                        widths_id_samp_dp.append(res_combined.ambiguity)
                        is_struct_cov = bool(res_combined.lower - 1e-9 <= true_s <= res_combined.upper + 1e-9)
                        if is_struct_cov:
                            pop_s_cov_count += 1

                # Statistics
                samp_cov_rate = float(samp_cov_count) / float(num_repetitions)
                priv_cov_rate = float(priv_cov_count) / float(num_repetitions)
                pop_w_cov_rate = float(pop_w_cov_count) / float(num_repetitions)
                pop_s_cov_rate = float(pop_s_cov_count) / float(num_repetitions)
                feas_rate = float(feasible_count) / float(num_repetitions)

                w_ci = wilson_score_interval(pop_w_cov_count, num_repetitions)
                s_ci = wilson_score_interval(pop_s_cov_count, num_repetitions)

                mean_w_id_samp_pure = float(np.mean(widths_id_samp_pure)) if widths_id_samp_pure else float("nan")
                mean_w_combined = float(np.mean(widths_id_samp_dp)) if widths_id_samp_dp else float("nan")
                median_w_combined = float(np.median(widths_id_samp_dp)) if widths_id_samp_dp else float("nan")

                cov_entry = {
                    "workload": w_key,
                    "n": n,
                    "epsilon": eps,
                    "r_samp": r_samp,
                    "r_priv": r_priv,
                    "r_total": r_tot,
                    "sampling_coverage": samp_cov_rate,
                    "privacy_coverage": priv_cov_rate,
                    "population_workload_coverage": pop_w_cov_rate,
                    "population_workload_ci_lower": w_ci[0],
                    "population_workload_ci_upper": w_ci[1],
                    "population_structural_coverage": pop_s_cov_rate,
                    "population_structural_ci_lower": s_ci[0],
                    "population_structural_ci_upper": s_ci[1],
                    "feasibility_rate": feas_rate,
                }
                coverage_rows.append(cov_entry)

                decomp_entry = {
                    "workload": w_key,
                    "n": n,
                    "epsilon": eps,
                    "A_ID": a_id,
                    "A_ID_SAMP": mean_w_id_samp_pure,
                    "A_ID_SAMP_DP": mean_w_combined,
                    "A_ID_SAMP_DP_median": median_w_combined,
                }
                decomposition_rows.append(decomp_entry)

                summary_grid.append({
                    **cov_entry,
                    **decomp_entry,
                })

    full_output = {
        "experiment": "03_sampling_and_privacy_certification",
        "configuration": {
            "domain": [2, 2],
            "variable_names": ["X", "Y"],
            "P": P.tolist(),
            "target_functional": "P(X = Y)",
            "true_functional_value": true_s,
            "alpha_total": alpha_total,
            "alpha_samp": budget.alpha_samp,
            "alpha_priv": budget.alpha_priv,
            "sample_sizes": sample_sizes,
            "epsilons": epsilons,
            "num_repetitions": num_repetitions,
            "neighbor_definition": "replacement",
            "seed": seed,
        },
        "summary": summary_grid,
        "coverage_records": coverage_rows,
        "decomposition_records": decomposition_rows,
    }

    return full_output


def main() -> None:
    results = run_m3_benchmark(
        sample_sizes=[100, 500, 2000, 10000],
        epsilons=[0.25, 1.0, 4.0, 8.0],
        num_repetitions=500,
        seed=20260825,
    )

    out_dir = Path(__file__).resolve().parent.parent / "results" / "sampling_privacy_certification"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Config JSON
    config_path = out_dir / "m3_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(results["configuration"], f, indent=2)

    # 2. Coverage CSV
    cov_path = out_dir / "m3_population_coverage.csv"
    with open(cov_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["coverage_records"][0].keys()))
        writer.writeheader()
        writer.writerows(results["coverage_records"])

    # 3. Decomposition CSV
    decomp_path = out_dir / "m3_uncertainty_decomposition.csv"
    with open(decomp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["decomposition_records"][0].keys()))
        writer.writeheader()
        writer.writerows(results["decomposition_records"])

    # 4. Summary JSON
    summary_path = out_dir / "m3_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results["summary"], f, indent=2)

    print(f"M3 benchmark finished successfully. Artifacts saved to {out_dir}/")
    print("\n--- Uncertainty Decomposition (Joint Distribution Workload, A_ID = 0.00) ---")
    print(f"{'n':>7} | {'eps':>5} | {'r_samp':>7} | {'r_priv':>7} | {'r_tot':>7} | {'Pop W Cov':>10} | {'Pop S Cov':>10} | {'A_ID':>5} | {'A_SAMP':>7} | {'A_SAMP_DP':>9}")
    print("-" * 96)
    for r in results["summary"]:
        if r["workload"] == "joint_distribution":
            print(
                f"{r['n']:>7} | {r['epsilon']:>5.2f} | {r['r_samp']:>7.4f} | {r['r_priv']:>7.4f} | {r['r_total']:>7.4f} | "
                f"{r['population_workload_coverage']:>9.1%} | {r['population_structural_coverage']:>9.1%} | "
                f"{r['A_ID']:>5.2f} | {r['A_ID_SAMP']:>7.4f} | {r['A_ID_SAMP_DP']:>9.4f}"
            )


if __name__ == "__main__":
    main()
