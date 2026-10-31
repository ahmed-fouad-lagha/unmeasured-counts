#!/usr/bin/env python3
"""Experiment 01: Exact Structural Bounds Under Uncertain Interval Workloads.

Decisive Three-Case Benchmark for Paper III Milestone M1.

Domain: (X, Y) in {0, 1}^2 (4 states: (0,0), (0,1), (1,0), (1,1))
Structural functional: S(p) = P(X = Y) = p(0,0) + p(1,1)

Ground truth distribution p_star:
    p(0, 0) = 0.40
    p(0, 1) = 0.10
    p(1, 0) = 0.20
    p(1, 1) = 0.30
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.domains import Domain
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.workloads import (
    evaluate_workload,
    marginal_operator,
)


def run_benchmark() -> dict:
    # 1. Setup Domain and Ground Truth Distribution
    domain = Domain(cardinalities=[2, 2], variable_names=["X", "Y"])
    p_star = np.array([0.40, 0.10, 0.20, 0.30], dtype=np.float64)

    assert domain.validate_pmf(p_star), "p_star must be a valid PMF."

    # Linear functional S(p) = P(X = Y) = p(0,0) + p(1,1)
    # States in lexicographical order: (0,0)->idx 0, (0,1)->idx 1, (1,0)->idx 2, (1,1)->idx 3
    c_structural = np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float64)
    true_functional_val = float(np.dot(c_structural, p_star))  # 0.70

    # 2. Case A: Structural Ambiguity Only
    # Workload observes only 1-way marginals of X and Y with EXACT answers
    scopes_1way = [(0,), (1,)]
    A_1way = marginal_operator(domain, scopes_1way)
    b_1way = evaluate_workload(A_1way, p_star)

    w_case_a = IntervalWorkload.from_exact(A_1way, b_1way, domain=domain)
    res_case_a = interval_structural_bounds(w_case_a, c_structural)

    # 3. Case B: Measurement-Uncertainty-Induced Ambiguity Only
    # Workload observes full joint (X, Y) marginal with exact vs interval answers
    scopes_joint = [(0, 1)]
    A_joint = marginal_operator(domain, scopes_joint)
    b_joint = evaluate_workload(A_joint, p_star)  # identical to p_star

    # Exact joint workload
    w_case_b_exact = IntervalWorkload.from_exact(A_joint, b_joint, domain=domain)
    res_case_b_exact = interval_structural_bounds(w_case_b_exact, c_structural)

    # Interval joint workload (uncertainty radius delta = 0.05 around each joint probability)
    delta_joint = 0.05
    lower_b_joint = np.clip(b_joint - delta_joint, 0.0, 1.0)
    upper_b_joint = np.clip(b_joint + delta_joint, 0.0, 1.0)
    w_case_b_interval = IntervalWorkload(A=A_joint, lower=lower_b_joint, upper=upper_b_joint, domain=domain)
    res_case_b_interval = interval_structural_bounds(w_case_b_interval, c_structural)

    # 4. Case C: Structural + Measurement Uncertainty
    # Insufficient 1-way marginal workload with widened interval answers (radius delta = 0.05)
    delta_1way = 0.05
    lower_c_1way = np.clip(b_1way - delta_1way, 0.0, 1.0)
    upper_c_1way = np.clip(b_1way + delta_1way, 0.0, 1.0)
    w_case_c_interval = IntervalWorkload(A=A_1way, lower=lower_c_1way, upper=upper_c_1way, domain=domain)
    res_case_c = interval_structural_bounds(w_case_c_interval, c_structural)

    # Compile results dictionary
    results = {
        "experiment": "01_interval_identification",
        "domain": {
            "cardinalities": list(domain.cardinalities),
            "variable_names": list(domain.variable_names),
            "num_states": domain.num_states,
            "states": [list(map(int, s)) for s in domain.states],
        },
        "ground_truth": {
            "p_star": p_star.tolist(),
            "structural_functional_name": "P(X = Y)",
            "structural_functional_c": c_structural.tolist(),
            "true_functional_value": true_functional_val,
        },
        "case_a_structural_only": {
            "description": "One-way marginals with exact answers (l = u = A_W p_star)",
            "workload_scopes": [list(s) for s in scopes_1way],
            "measurement_matrix_shape": list(A_1way.shape),
            "exact_workload_answer": b_1way.tolist(),
            "interval_lower": w_case_a.lower.tolist(),
            "interval_upper": w_case_a.upper.tolist(),
            "lower_bound": res_case_a.lower,
            "upper_bound": res_case_a.upper,
            "ambiguity": res_case_a.ambiguity,
            "lower_witness": res_case_a.lower_witness.tolist(),
            "upper_witness": res_case_a.upper_witness.tolist(),
            "feasibility_residuals": {
                "lower_workload_residual": res_case_a.lower_workload_residual,
                "upper_workload_residual": res_case_a.upper_workload_residual,
                "lower_normalization_residual": res_case_a.lower_normalization_residual,
                "upper_normalization_residual": res_case_a.upper_normalization_residual,
                "lower_min_probability": res_case_a.lower_min_probability,
                "upper_min_probability": res_case_a.upper_min_probability,
                "is_valid": res_case_a.is_valid,
            },
        },
        "case_b_exact_joint": {
            "description": "Full joint marginal with exact answers (l = u = A_W p_star)",
            "workload_scopes": [list(s) for s in scopes_joint],
            "measurement_matrix_shape": list(A_joint.shape),
            "exact_workload_answer": b_joint.tolist(),
            "interval_lower": w_case_b_exact.lower.tolist(),
            "interval_upper": w_case_b_exact.upper.tolist(),
            "lower_bound": res_case_b_exact.lower,
            "upper_bound": res_case_b_exact.upper,
            "ambiguity": res_case_b_exact.ambiguity,
            "lower_witness": res_case_b_exact.lower_witness.tolist(),
            "upper_witness": res_case_b_exact.upper_witness.tolist(),
            "feasibility_residuals": {
                "lower_workload_residual": res_case_b_exact.lower_workload_residual,
                "upper_workload_residual": res_case_b_exact.upper_workload_residual,
                "lower_normalization_residual": res_case_b_exact.lower_normalization_residual,
                "upper_normalization_residual": res_case_b_exact.upper_normalization_residual,
                "lower_min_probability": res_case_b_exact.lower_min_probability,
                "upper_min_probability": res_case_b_exact.upper_min_probability,
                "is_valid": res_case_b_exact.is_valid,
            },
        },
        "case_b_uncertainty_only": {
            "description": "Full joint marginal with interval uncertainty (radius delta = 0.05)",
            "workload_scopes": [list(s) for s in scopes_joint],
            "measurement_matrix_shape": list(A_joint.shape),
            "exact_workload_answer": b_joint.tolist(),
            "interval_lower": w_case_b_interval.lower.tolist(),
            "interval_upper": w_case_b_interval.upper.tolist(),
            "lower_bound": res_case_b_interval.lower,
            "upper_bound": res_case_b_interval.upper,
            "ambiguity": res_case_b_interval.ambiguity,
            "lower_witness": res_case_b_interval.lower_witness.tolist(),
            "upper_witness": res_case_b_interval.upper_witness.tolist(),
            "feasibility_residuals": {
                "lower_workload_residual": res_case_b_interval.lower_workload_residual,
                "upper_workload_residual": res_case_b_interval.upper_workload_residual,
                "lower_normalization_residual": res_case_b_interval.lower_normalization_residual,
                "upper_normalization_residual": res_case_b_interval.upper_normalization_residual,
                "lower_min_probability": res_case_b_interval.lower_min_probability,
                "upper_min_probability": res_case_b_interval.upper_min_probability,
                "is_valid": res_case_b_interval.is_valid,
            },
        },
        "case_c_structural_and_uncertainty": {
            "description": "One-way marginals with interval uncertainty (radius delta = 0.05)",
            "workload_scopes": [list(s) for s in scopes_1way],
            "measurement_matrix_shape": list(A_1way.shape),
            "exact_workload_answer": b_1way.tolist(),
            "interval_lower": w_case_c_interval.lower.tolist(),
            "interval_upper": w_case_c_interval.upper.tolist(),
            "lower_bound": res_case_c.lower,
            "upper_bound": res_case_c.upper,
            "ambiguity": res_case_c.ambiguity,
            "lower_witness": res_case_c.lower_witness.tolist(),
            "upper_witness": res_case_c.upper_witness.tolist(),
            "feasibility_residuals": {
                "lower_workload_residual": res_case_c.lower_workload_residual,
                "upper_workload_residual": res_case_c.upper_workload_residual,
                "lower_normalization_residual": res_case_c.lower_normalization_residual,
                "upper_normalization_residual": res_case_c.upper_normalization_residual,
                "lower_min_probability": res_case_c.lower_min_probability,
                "upper_min_probability": res_case_c.upper_min_probability,
                "is_valid": res_case_c.is_valid,
            },
        },
        "verifications": {
            "case_a_positive_structural_ambiguity": bool(res_case_a.ambiguity > 1e-6),
            "case_b_exact_zero_ambiguity": bool(res_case_b_exact.ambiguity < 1e-6),
            "case_b_interval_positive_ambiguity": bool(res_case_b_interval.ambiguity > 1e-6),
            "case_c_monotonic_widening": bool(res_case_c.ambiguity >= res_case_a.ambiguity - 1e-9),
            "case_c_strictly_greater_ambiguity": bool(res_case_c.ambiguity > res_case_a.ambiguity + 1e-6),
            "all_witnesses_valid": bool(
                res_case_a.is_valid
                and res_case_b_exact.is_valid
                and res_case_b_interval.is_valid
                and res_case_c.is_valid
            ),
        },
    }

    return results


def main() -> None:
    results = run_benchmark()
    output_path = Path(__file__).resolve().parent.parent / "results" / "interval_identification" / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"Benchmark completed successfully. Artifact saved to: {output_path}")
    print(f"Case A (Structural only) ambiguity: {results['case_a_structural_only']['ambiguity']:.4f}")
    print(f"Case B (Exact joint) ambiguity:     {results['case_b_exact_joint']['ambiguity']:.4f}")
    print(f"Case B (Interval joint) ambiguity:  {results['case_b_uncertainty_only']['ambiguity']:.4f}")
    print(f"Case C (Structural+Unc) ambiguity:  {results['case_c_structural_and_uncertainty']['ambiguity']:.4f}")
    print(f"Verifications: {results['verifications']}")


if __name__ == "__main__":
    main()
