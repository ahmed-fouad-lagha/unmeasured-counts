#!/usr/bin/env python3
"""Experiment 04: Target-Aware Private Structural Certification & Dimension Scaling.

Milestone M4 Benchmark comparing Target-Aware Certification against M3 Box Baseline.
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
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    laplace_simultaneous_radius,
)
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    hoeffding_simultaneous_radius,
    sample_empirical_distribution,
)
from private_structural_identification.target_aware import (
    find_canonical_dual_directions,
    target_aware_structural_certificate,
    directional_sampling_radius,
    directional_laplace_radius,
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


def run_m4_benchmark(
    sample_sizes: list[int] | None = None,
    epsilons: list[float] | None = None,
    num_repetitions: int = 500,
    seed: int = 20260825,
) -> dict[str, Any]:
    if sample_sizes is None:
        sample_sizes = [500, 2000, 10000]
    if epsilons is None:
        epsilons = [0.5, 1.0, 4.0]

    alpha_total = 0.05
    budget = JointSamplingPrivacyBudget.equal_split(alpha_total)

    # -------------------------------------------------------------------------
    # Benchmark 1: Binary 2x2 Domain (Frozen M3 Setting)
    # -------------------------------------------------------------------------
    domain_2x2 = Domain(cardinalities=[2, 2], variable_names=["X", "Y"])
    P_2x2 = np.array([0.40, 0.10, 0.20, 0.30], dtype=np.float64)
    c_2x2 = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)  # S(P) = P(X = Y) = 0.70

    # -------------------------------------------------------------------------
    # Benchmark 2: 4-Variable Domain with Overlapping & Irrelevant Marginals
    # Variables: (X1, X2, X3, X4) in {0, 1}^4 (d = 16 states)
    # Target: S(P) = P(X1 = X2) (depends ONLY on X1, X2)
    # Workload scopes: (0, 1) [relevant], (1, 2) [overlap], (2, 3) [irrelevant], (2,), (3,) [irrelevant]
    # Total k = 4 + 4 + 4 + 2 + 2 = 16 queries
    # -------------------------------------------------------------------------
    domain_4var = Domain(cardinalities=[2, 2, 2, 2], variable_names=["X1", "X2", "X3", "X4"])
    # Construct a structured 4-variable distribution P_4var
    # (X1, X2) distributed as P_2x2, X3 independent Bern(0.6), X4 independent Bern(0.3)
    p_x3 = np.array([0.4, 0.6])
    p_x4 = np.array([0.7, 0.3])
    P_4var = np.kron(P_2x2, np.kron(p_x3, p_x4))  # shape (16,)

    # Structural functional c for P(X1 = X2) on 16 states:
    # State is (x1, x2, x3, x4): 1 if x1 == x2 else 0
    c_4var = np.zeros(16, dtype=np.float64)
    for idx, state in enumerate(domain_4var.states):
        if state[0] == state[1]:
            c_4var[idx] = 1.0

    scopes_4var = [(0, 1), (1, 2), (2, 3), (2,), (3,)]
    A_4var = marginal_operator(domain_4var, scopes_4var)

    benchmarks = {
        "bench1_2x2_joint": {
            "name": "Benchmark 1: 2x2 Joint Workload",
            "domain": domain_2x2,
            "P": P_2x2,
            "c": c_2x2,
            "A": marginal_operator(domain_2x2, [(0, 1)]),
            "num_scopes": 1,
            "true_s": 0.70,
        },
        "bench1_2x2_1way": {
            "name": "Benchmark 1: 2x2 One-Way Marginals",
            "domain": domain_2x2,
            "P": P_2x2,
            "c": c_2x2,
            "A": marginal_operator(domain_2x2, [(0,), (1,)]),
            "num_scopes": 2,
            "true_s": 0.70,
        },
        "bench2_4var_nuisance": {
            "name": "Benchmark 2: 4-Variable System with Nuisance Subsystem",
            "domain": domain_4var,
            "P": P_4var,
            "c": c_4var,
            "A": A_4var,
            "num_scopes": len(scopes_4var),
            "true_s": 0.70,
        },
    }

    rng = np.random.default_rng(seed)

    coverage_rows = []
    summary_rows = []

    for b_key, b_info in benchmarks.items():
        domain = b_info["domain"]
        P = b_info["P"]
        c = b_info["c"]
        A = b_info["A"]
        num_scopes = b_info["num_scopes"]
        true_s = b_info["true_s"]
        num_queries = A.shape[0]

        # Precompute canonical non-adaptive dual directions
        dual_pair = find_canonical_dual_directions(A=A, c=c, domain=domain)

        for n in sample_sizes:
            for eps in epsilons:
                accounting = LaplacePrivacyAccounting(
                    epsilon=eps,
                    sample_size=n,
                    num_scopes=num_scopes,
                    neighbor_definition="replacement",
                )

                # M3 Box Radii
                r_samp_box = hoeffding_simultaneous_radius(
                    num_queries=num_queries, sample_size=n, alpha=budget.alpha_samp
                )
                r_priv_box = laplace_simultaneous_radius(
                    scale=accounting.scale, num_queries=num_queries, alpha=budget.alpha_priv, method="exact_iid"
                )
                r_tot_box = r_samp_box + r_priv_box

                # Target-Aware Radii (Upper direction)
                r_s_ta = directional_sampling_radius(A, dual_pair.lambda_upper, n, alpha=budget.alpha_samp / 2.0)
                r_p_ta = directional_laplace_radius(dual_pair.lambda_upper, accounting.scale, alpha=budget.alpha_priv / 2.0)
                r_tot_ta = r_s_ta + r_p_ta

                box_covered_count = 0
                ta_covered_count = 0

                widths_box = []
                widths_ta = []

                for _ in range(num_repetitions):
                    # Empirical sampling
                    P_hat = sample_empirical_distribution(P, n=n, rng=rng)
                    b_hat = A @ P_hat

                    # Privacy noise
                    noise = rng.laplace(loc=0.0, scale=accounting.scale, size=num_queries)
                    b_tilde = b_hat + noise

                    # 1. M3 Box Certificate
                    w_box = IntervalWorkload(
                        A=A,
                        lower=b_tilde - r_tot_box,
                        upper=b_tilde + r_tot_box,
                        domain=domain,
                    )
                    res_box = interval_structural_bounds(w_box, c)
                    if res_box.success:
                        widths_box.append(res_box.ambiguity)
                        if res_box.lower - 1e-9 <= true_s <= res_box.upper + 1e-9:
                            box_covered_count += 1

                    # 2. Target-Aware Certificate
                    val_up = float(np.dot(dual_pair.lambda_upper, b_tilde) + dual_pair.nu_upper + r_tot_ta)
                    val_low = float(np.dot(dual_pair.mu_lower, b_tilde) + dual_pair.eta_lower - r_tot_ta)
                    c_min, c_max = float(np.min(c)), float(np.max(c))
                    u_ta = min(c_max, val_up)
                    l_ta = max(c_min, val_low)
                    if l_ta > u_ta:
                        l_ta = u_ta = 0.5 * (l_ta + u_ta)
                    w_ta = u_ta - l_ta
                    widths_ta.append(w_ta)
                    if l_ta - 1e-9 <= true_s <= u_ta + 1e-9:
                        ta_covered_count += 1

                box_cov_rate = float(box_covered_count) / float(num_repetitions)
                ta_cov_rate = float(ta_covered_count) / float(num_repetitions)

                box_ci = wilson_score_interval(box_covered_count, num_repetitions)
                ta_ci = wilson_score_interval(ta_covered_count, num_repetitions)

                mean_w_box = float(np.mean(widths_box)) if widths_box else float("nan")
                median_w_box = float(np.median(widths_box)) if widths_box else float("nan")
                mean_w_ta = float(np.mean(widths_ta)) if widths_ta else float("nan")
                median_w_ta = float(np.median(widths_ta)) if widths_ta else float("nan")

                ratio = mean_w_ta / mean_w_box if mean_w_box > 0 else 1.0

                row = {
                    "benchmark": b_key,
                    "benchmark_name": b_info["name"],
                    "k_queries": num_queries,
                    "n": n,
                    "epsilon": eps,
                    "box_coverage": box_cov_rate,
                    "box_ci_lower": box_ci[0],
                    "box_ci_upper": box_ci[1],
                    "ta_coverage": ta_cov_rate,
                    "ta_ci_lower": ta_ci[0],
                    "ta_ci_upper": ta_ci[1],
                    "mean_width_box": mean_w_box,
                    "median_width_box": median_w_box,
                    "mean_width_ta": mean_w_ta,
                    "median_width_ta": median_w_ta,
                    "width_ratio_ta_to_box": ratio,
                    "r_total_box": r_tot_box,
                    "r_total_ta": r_tot_ta,
                }
                coverage_rows.append(row)
                summary_rows.append(row)

    # -------------------------------------------------------------------------
    # Dimension-Scaling Experiment:
    # Scale nuisance marginal dimension from k = 4 to k = 8, 16, 32, 64
    # Fixed n = 2000, eps = 1.0 on 4-variable domain with added synthetic nuisance queries
    # -------------------------------------------------------------------------
    dim_scaling_rows = []
    fixed_n = 2000
    fixed_eps = 1.0

    # Base relevant operator for (X1, X2) on 16 states (4 queries)
    A_base = marginal_operator(domain_4var, [(0, 1)])  # 4 queries

    # We add 0, 4, 12, 28 dummy / nuisance queries
    nuisance_counts = [0, 4, 12, 28, 60]

    for extra_k in nuisance_counts:
        if extra_k == 0:
            A_scaled = A_base
            num_sc = 1
        else:
            # Create synthetic nuisance queries with zero correlation with target
            # e.g., indicator queries on nuisance states
            rng_mat = np.random.default_rng(999 + extra_k)
            random_queries = rng_mat.binomial(1, 0.5, size=(extra_k, 16)).astype(np.float64)
            A_scaled = np.vstack([A_base, random_queries])
            num_sc = 1 + extra_k

        tot_k = A_scaled.shape[0]
        acc_scaled = LaplacePrivacyAccounting(
            epsilon=fixed_eps,
            sample_size=fixed_n,
            num_scopes=num_sc,
            neighbor_definition="replacement",
        )

        r_box_s = hoeffding_simultaneous_radius(tot_k, fixed_n, budget.alpha_samp)
        r_box_p = laplace_simultaneous_radius(acc_scaled.scale, tot_k, budget.alpha_priv, "exact_iid")
        r_box_tot = r_box_s + r_box_p

        dual_p = find_canonical_dual_directions(A=A_scaled, c=c_4var, domain=domain_4var)
        r_ta_s = directional_sampling_radius(A_scaled, dual_p.lambda_upper, fixed_n, budget.alpha_samp / 2.0)
        r_ta_p = directional_laplace_radius(dual_p.lambda_upper, acc_scaled.scale, budget.alpha_priv / 2.0)
        r_ta_tot = r_ta_s + r_ta_p

        # Evaluate width on population expected signal
        # For M3 Box: width scales with r_box_tot
        # For TA: width scales with r_ta_tot
        w_box_eval = 2.0 * r_box_tot  # for point identified base
        w_ta_eval = 2.0 * r_ta_tot

        dim_scaling_rows.append({
            "total_queries_k": tot_k,
            "nuisance_queries": extra_k,
            "n": fixed_n,
            "epsilon": fixed_eps,
            "r_total_box": r_box_tot,
            "r_total_ta": r_ta_tot,
            "certificate_width_box": min(1.0, w_box_eval),
            "certificate_width_ta": min(1.0, w_ta_eval),
            "tightening_ratio_ta_to_box": min(1.0, w_ta_eval) / min(1.0, w_box_eval),
        })

    full_output = {
        "experiment": "04_target_aware_certification",
        "configuration": {
            "alpha": alpha_total,
            "alpha_samp": budget.alpha_samp,
            "alpha_priv": budget.alpha_priv,
            "sample_sizes": sample_sizes,
            "epsilons": epsilons,
            "num_repetitions": num_repetitions,
            "seed": seed,
        },
        "coverage_records": coverage_rows,
        "dimension_scaling_records": dim_scaling_rows,
        "summary": summary_rows,
    }

    return full_output


def main() -> None:
    results = run_m4_benchmark(
        sample_sizes=[500, 2000, 10000],
        epsilons=[0.5, 1.0, 4.0],
        num_repetitions=500,
        seed=20260825,
    )

    out_dir = Path(__file__).resolve().parent.parent / "results" / "target_aware_certification"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Config JSON
    config_path = out_dir / "m4_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(results["configuration"], f, indent=2)

    # 2. Coverage CSV
    cov_path = out_dir / "m4_coverage.csv"
    with open(cov_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["coverage_records"][0].keys()))
        writer.writeheader()
        writer.writerows(results["coverage_records"])

    # 3. Dimension Scaling CSV
    dim_path = out_dir / "m4_dimension_scaling.csv"
    with open(dim_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["dimension_scaling_records"][0].keys()))
        writer.writeheader()
        writer.writerows(results["dimension_scaling_records"])

    # 4. Summary JSON
    summary_path = out_dir / "m4_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(results["summary"], f, indent=2)

    print(f"M4 Benchmark completed. Artifacts saved to {out_dir}/")
    print("\n--- Benchmark Comparison: Target-Aware (TA) vs M3 Box ---")
    print(f"{'Benchmark':<24} | {'n':>6} | {'eps':>4} | {'Box Cov':>8} | {'TA Cov':>8} | {'Box Width':>9} | {'TA Width':>9} | {'Ratio':>7}")
    print("-" * 92)
    for r in results["summary"]:
        print(
            f"{r['benchmark'][:24]:<24} | {r['n']:>6} | {r['epsilon']:>4.1f} | "
            f"{r['box_coverage']:>7.1%} | {r['ta_coverage']:>7.1%} | "
            f"{r['mean_width_box']:>9.4f} | {r['mean_width_ta']:>9.4f} | {r['width_ratio_ta_to_box']:>6.1%}"
        )

    print("\n--- Dimension Scaling (k growing from 4 to 64 with irrelevant queries) ---")
    print(f"{'Total k':>8} | {'Nuisance k':>10} | {'Box Radius':>10} | {'TA Radius':>10} | {'Box Width':>9} | {'TA Width':>9} | {'Tightening':>10}")
    print("-" * 85)
    for r in results["dimension_scaling_records"]:
        print(
            f"{r['total_queries_k']:>8} | {r['nuisance_queries']:>10} | {r['r_total_box']:>10.4f} | {r['r_total_ta']:>10.4f} | "
            f"{r['certificate_width_box']:>9.4f} | {r['certificate_width_ta']:>9.4f} | {r['tightening_ratio_ta_to_box']:>9.1%}"
        )


if __name__ == "__main__":
    main()
