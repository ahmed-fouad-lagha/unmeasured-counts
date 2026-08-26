#!/usr/bin/env python3
"""Experiment 05: Real-Data Validation of Target-Aware Private Structural Certification.

Milestone M5 Benchmark across Adult, Bank Marketing, and Taiwanese Credit Default.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any
import numpy as np

from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
    RealDatasetBenchmark,
)
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    laplace_simultaneous_radius,
)
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    hoeffding_simultaneous_radius,
    sample_empirical_distribution,
)
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.target_aware import (
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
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


def bootstrap_ci_mean_difference(
    diffs: np.ndarray,
    num_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute deterministic non-parametric bootstrap confidence interval for mean(A_BOX - A_TA)."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    if n == 0:
        return (0.0, 0.0)
    boot_indices = rng.integers(0, n, size=(num_boot, n))
    boot_means = np.mean(diffs[boot_indices], axis=1)
    alpha = 1.0 - confidence
    lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return (lower, upper)


def run_m5_benchmark(
    sample_sizes: list[int] | None = None,
    epsilons: list[float] | None = None,
    num_repetitions: int = 500,
    seed: int = 20260826,
) -> dict[str, Any]:
    if sample_sizes is None:
        sample_sizes = [500, 2000, 10000]
    if epsilons is None:
        epsilons = [0.25, 1.0, 4.0]

    alpha_total = 0.05
    budget = JointSamplingPrivacyBudget.equal_split(alpha_total)

    # 1. Load the 3 frozen benchmarks
    benchmarks: list[RealDatasetBenchmark] = [
        load_adult_benchmark(),
        load_bank_benchmark(),
        load_credit_benchmark(),
    ]

    # Pre-record dataset summary & identification bounds
    dataset_summary_rows = []
    id_bounds_rows = []
    dual_diag_rows = []

    # Map dataset -> target -> DualDirectionPair
    precomputed_duals: dict[str, dict[str, Any]] = {}

    for b in benchmarks:
        rank = int(np.linalg.matrix_rank(b.A_workload))
        # Sensitivity per sample: Delta_1 = 2 * M / n (here we record 2 * M)
        delta1_numerator = 2.0 * float(b.num_scopes)

        dataset_summary_rows.append({
            "dataset": b.name,
            "raw_records": len(b.df_preprocessed),
            "num_states": b.domain.num_states,
            "num_scopes_M": b.num_scopes,
            "num_queries_k": b.A_workload.shape[0],
            "matrix_rank": rank,
            "delta1_factor": delta1_numerator,
            "scopes_repr": str(b.scopes),
        })

        precomputed_duals[b.name] = {}

        for t_name in b.target_names:
            c_vec = b.target_vectors[t_name]
            s_val = b.true_target_values[t_name]
            a_id = b.exact_id_ambiguity[t_name]
            status = "ALREADY_IDENTIFIED" if a_id <= 1e-10 else "PARTIALLY_IDENTIFIED"

            id_bounds_rows.append({
                "dataset": b.name,
                "target": t_name,
                "true_value": s_val,
                "A_ID": a_id,
                "status": status,
            })

            # Solve canonical dual directions pre-replicate
            dual_pair = find_canonical_dual_directions(A=b.A_workload, c=c_vec, domain=b.domain)
            precomputed_duals[b.name][t_name] = dual_pair

            # Record dual diagnostics
            lam_up = dual_pair.lambda_upper
            lam_low = dual_pair.mu_lower

            span_up = float(np.max(b.A_workload.T @ lam_up) - np.min(b.A_workload.T @ lam_up))
            span_low = float(np.max(b.A_workload.T @ lam_low) - np.min(b.A_workload.T @ lam_low))

            dual_diag_rows.append({
                "dataset": b.name,
                "target": t_name,
                "direction": "upper",
                "l0_norm": int(np.sum(np.abs(lam_up) > 1e-10)),
                "l1_norm": float(np.sum(np.abs(lam_up))),
                "l2_norm": float(np.linalg.norm(lam_up)),
                "linf_norm": float(np.max(np.abs(lam_up))),
                "span_A_T_lambda": span_up,
            })
            dual_diag_rows.append({
                "dataset": b.name,
                "target": t_name,
                "direction": "lower",
                "l0_norm": int(np.sum(np.abs(lam_low) > 1e-10)),
                "l1_norm": float(np.sum(np.abs(lam_low))),
                "l2_norm": float(np.linalg.norm(lam_low)),
                "linf_norm": float(np.max(np.abs(lam_low))),
                "span_A_T_lambda": span_low,
            })

    # Master simulation loop
    coverage_rows = []
    widths_rows = []
    paired_comp_rows = []
    summary_rows = []

    # Master RNG with deterministic seed
    master_rng = np.random.default_rng(seed)

    print(f"Starting M5 Real-Data Benchmark ({len(benchmarks)*2*len(sample_sizes)*len(epsilons)} conditions, N={num_repetitions} reps)...")
    start_time = time.time()

    for b in benchmarks:
        k = b.A_workload.shape[0]
        M = b.num_scopes

        for t_name in b.target_names:
            c_vec = b.target_vectors[t_name]
            true_s = b.true_target_values[t_name]
            a_id = b.exact_id_ambiguity[t_name]
            dual_pair = precomputed_duals[b.name][t_name]

            for n in sample_sizes:
                for eps in epsilons:
                    acc = LaplacePrivacyAccounting(
                        epsilon=eps,
                        sample_size=n,
                        num_scopes=M,
                        neighbor_definition="replacement",
                    )
                    scale = acc.scale

                    # 1. Radii computation
                    # BOX simultaneous radii
                    r_samp_box = hoeffding_simultaneous_radius(num_queries=k, sample_size=n, alpha=budget.alpha_samp)
                    r_priv_box = laplace_simultaneous_radius(scale=scale, num_queries=k, alpha=budget.alpha_priv, method="exact_iid")
                    r_tot_box = r_samp_box + r_priv_box

                    # TA directional radii (upper & lower)
                    alpha_s_ta = budget.alpha_samp / 2.0
                    alpha_p_ta = budget.alpha_priv / 2.0

                    r_s_up = directional_sampling_radius(b.A_workload, dual_pair.lambda_upper, n, alpha=alpha_s_ta)
                    r_p_up = directional_laplace_radius(dual_pair.lambda_upper, scale, alpha=alpha_p_ta)
                    r_tot_up = r_s_up + r_p_up

                    r_s_low = directional_sampling_radius(b.A_workload, dual_pair.mu_lower, n, alpha=alpha_s_ta)
                    r_p_low = directional_laplace_radius(dual_pair.mu_lower, scale, alpha=alpha_p_ta)
                    r_tot_low = r_s_low + r_p_low

                    box_covered_cnt = 0
                    ta_covered_cnt = 0

                    widths_box = []
                    widths_ta = []

                    # Replicates
                    for rep in range(num_repetitions):
                        # Draw sample with replacement from P_pop
                        P_hat = sample_empirical_distribution(b.P_pop, n=n, rng=master_rng)
                        b_hat = b.A_workload @ P_hat

                        # Private noise
                        noise = master_rng.laplace(loc=0.0, scale=scale, size=k)
                        b_tilde = b_hat + noise

                        # Method 1: BOX (M3 simultaneous interval bounds)
                        w_box = IntervalWorkload(
                            A=b.A_workload,
                            lower=b_tilde - r_tot_box,
                            upper=b_tilde + r_tot_box,
                            domain=b.domain,
                        )
                        res_box = interval_structural_bounds(w_box, c_vec)
                        if res_box.success:
                            w_b = res_box.ambiguity
                            widths_box.append(w_b)
                            if res_box.lower - 1e-9 <= true_s <= res_box.upper + 1e-9:
                                box_covered_cnt += 1
                        else:
                            # LP infeasible fallback to [0, 1]
                            widths_box.append(1.0)

                        # Method 2: TA (M4 target-aware directional certificate)
                        v_up = float(np.dot(dual_pair.lambda_upper, b_tilde) + dual_pair.nu_upper + r_tot_up)
                        v_low = float(np.dot(dual_pair.mu_lower, b_tilde) + dual_pair.eta_lower - r_tot_low)

                        c_min = float(np.min(c_vec))
                        c_max = float(np.max(c_vec))
                        u_ta = min(c_max, v_up)
                        l_ta = max(c_min, v_low)
                        if l_ta > u_ta:
                            l_ta = u_ta = 0.5 * (l_ta + u_ta)
                        w_t = u_ta - l_ta
                        widths_ta.append(w_t)
                        if l_ta - 1e-9 <= true_s <= u_ta + 1e-9:
                            ta_covered_cnt += 1

                    arr_w_box = np.array(widths_box)
                    arr_w_ta = np.array(widths_ta)

                    # Coverage stats
                    box_cov_rate = float(box_covered_cnt) / float(num_repetitions)
                    ta_cov_rate = float(ta_covered_cnt) / float(num_repetitions)

                    box_ci = wilson_score_interval(box_covered_cnt, num_repetitions)
                    ta_ci = wilson_score_interval(ta_covered_cnt, num_repetitions)

                    cov_row = {
                        "dataset": b.name,
                        "target": t_name,
                        "n": n,
                        "epsilon": eps,
                        "box_coverage": box_cov_rate,
                        "box_ci_lower": box_ci[0],
                        "box_ci_upper": box_ci[1],
                        "ta_coverage": ta_cov_rate,
                        "ta_ci_lower": ta_ci[0],
                        "ta_ci_upper": ta_ci[1],
                    }
                    coverage_rows.append(cov_row)

                    # Width stats
                    mean_box = float(np.mean(arr_w_box))
                    med_box = float(np.median(arr_w_box))
                    std_box = float(np.std(arr_w_box))
                    p25_box = float(np.percentile(arr_w_box, 25))
                    p75_box = float(np.percentile(arr_w_box, 75))

                    mean_ta = float(np.mean(arr_w_ta))
                    med_ta = float(np.median(arr_w_ta))
                    std_ta = float(np.std(arr_w_ta))
                    p25_ta = float(np.percentile(arr_w_ta, 25))
                    p75_ta = float(np.percentile(arr_w_ta, 75))

                    excess_box = max(0.0, mean_box - a_id)
                    excess_ta = max(0.0, mean_ta - a_id)

                    w_row = {
                        "dataset": b.name,
                        "target": t_name,
                        "n": n,
                        "epsilon": eps,
                        "mean_width_box": mean_box,
                        "median_width_box": med_box,
                        "std_width_box": std_box,
                        "p25_width_box": p25_box,
                        "p75_width_box": p75_box,
                        "mean_width_ta": mean_ta,
                        "median_width_ta": med_ta,
                        "std_width_ta": std_ta,
                        "p25_width_ta": p25_ta,
                        "p75_width_ta": p75_ta,
                        "A_ID": a_id,
                        "mean_excess_box": excess_box,
                        "mean_excess_ta": excess_ta,
                    }
                    widths_rows.append(w_row)

                    # Paired stats
                    diffs = arr_w_box - arr_w_ta
                    ratios = np.where(arr_w_box > 1e-12, arr_w_ta / arr_w_box, 1.0)
                    tightenings = 1.0 - ratios

                    mean_d = float(np.mean(diffs))
                    med_d = float(np.median(diffs))
                    prop_d_pos = float(np.mean(diffs > 0.0))
                    boot_ci = bootstrap_ci_mean_difference(diffs, seed=seed + n + int(eps * 100))

                    mean_r = float(np.mean(ratios))
                    med_r = float(np.median(ratios))
                    mean_tightening = float(np.mean(tightenings))
                    med_tightening = float(np.median(tightenings))

                    paired_row = {
                        "dataset": b.name,
                        "target": t_name,
                        "n": n,
                        "epsilon": eps,
                        "mean_paired_diff": mean_d,
                        "median_paired_diff": med_d,
                        "prop_box_wider_than_ta": prop_d_pos,
                        "boot_ci_diff_lower": boot_ci[0],
                        "boot_ci_diff_upper": boot_ci[1],
                        "mean_ratio_ta_to_box": mean_r,
                        "median_ratio_ta_to_box": med_r,
                        "mean_relative_tightening": mean_tightening,
                        "median_relative_tightening": med_tightening,
                    }
                    paired_comp_rows.append(paired_row)

                    summary_rows.append({
                        **cov_row,
                        **w_row,
                        **paired_row,
                    })

    elapsed = time.time() - start_time
    print(f"Benchmark completed in {elapsed:.2f}s.")

    return {
        "configuration": {
            "alpha": alpha_total,
            "sample_sizes": sample_sizes,
            "epsilons": epsilons,
            "num_repetitions": num_repetitions,
            "seed": seed,
            "runtime_seconds": elapsed,
        },
        "dataset_summary": dataset_summary_rows,
        "identification_bounds": id_bounds_rows,
        "dual_diagnostics": dual_diag_rows,
        "coverage": coverage_rows,
        "widths": widths_rows,
        "paired_comparison": paired_comp_rows,
        "summary": summary_rows,
    }


def main() -> None:
    results = run_m5_benchmark(
        sample_sizes=[500, 2000, 10000],
        epsilons=[0.25, 1.0, 4.0],
        num_repetitions=500,
        seed=20260826,
    )

    out_dir = Path(__file__).resolve().parent.parent / "results" / "real_data_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. m5_config.json
    with open(out_dir / "m5_config.json", "w", encoding="utf-8") as f:
        json.dump(results["configuration"], f, indent=2)

    # 2. m5_dataset_summary.csv
    with open(out_dir / "m5_dataset_summary.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["dataset_summary"][0].keys()))
        writer.writeheader()
        writer.writerows(results["dataset_summary"])

    # 3. m5_identification_bounds.csv
    with open(out_dir / "m5_identification_bounds.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["identification_bounds"][0].keys()))
        writer.writeheader()
        writer.writerows(results["identification_bounds"])

    # 4. m5_coverage.csv
    with open(out_dir / "m5_coverage.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["coverage"][0].keys()))
        writer.writeheader()
        writer.writerows(results["coverage"])

    # 5. m5_widths.csv
    with open(out_dir / "m5_widths.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["widths"][0].keys()))
        writer.writeheader()
        writer.writerows(results["widths"])

    # 6. m5_paired_comparison.csv
    with open(out_dir / "m5_paired_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["paired_comparison"][0].keys()))
        writer.writeheader()
        writer.writerows(results["paired_comparison"])

    # 7. m5_dual_diagnostics.csv
    with open(out_dir / "m5_dual_diagnostics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["dual_diagnostics"][0].keys()))
        writer.writeheader()
        writer.writerows(results["dual_diagnostics"])

    # 8. m5_summary.json
    with open(out_dir / "m5_summary.json", "w", encoding="utf-8") as f:
        json.dump(results["summary"], f, indent=2)

    print(f"Artifacts successfully saved to {out_dir}/")


if __name__ == "__main__":
    main()
