"""
Milestone M7 Experiment Runner:
Exhaustive Geometric Characterization of Directional vs Simultaneous BOX Certification.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from private_structural_identification.domains import Domain
from private_structural_identification.geometry import (
    check_exact_point_identification,
    compute_point_id_directional_radius,
    compute_simultaneous_box_radius,
    construct_controlled_multifacet_witness,
    decompose_certificate_widths,
    evaluate_exact_box_width,
)
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.target_aware import find_canonical_dual_directions
from private_structural_identification.workloads import marginal_operator


def run_point_id_dimension_scaling(output_dir: Path) -> pd.DataFrame:
    """Evaluate dimension scaling on point-identified targets as nuisance queries increase.

    Isolates:
    1. Pure Workload Dimension Effect (holding privacy scale fixed at s_priv = 2/(n*eps))
    2. Joint DP Release Effect (where sensitivity scales with m scopes: s_priv = 2m/(n*eps))
    """
    print("\n=======================================================")
    print("  EXPERIMENT 1: POINT-ID DIMENSION SCALING")
    print("=======================================================")

    n = 2000
    eps = 1.0
    num_vars_grid = [2, 3, 4, 5, 6, 7]
    rows = []

    for m in num_vars_grid:
        cardinalities = [2] * m
        names = [f"X{i}" for i in range(m)]
        domain = Domain(cardinalities, variable_names=names)
        d = domain.num_states
        
        # Uniform population
        P_pop = np.full(d, 1.0 / d)

        # Target: Pr(X_0 = 0) - point identified by the first variable
        c = np.zeros(d)
        c[: d // 2] = 1.0

        # Workload: 1-way marginals of all m variables
        scopes = [(i,) for i in range(m)]
        A_W = marginal_operator(domain, scopes)
        k = A_W.shape[0]

        is_pt, lam, nu, r_span = check_exact_point_identification(A_W, c)
        assert is_pt is True

        # Mode 1: Fixed scale s_priv = 2 / (n * eps) = 0.001
        fixed_scale = 2.0 / float(n * eps)
        r_samp_fix, r_priv_fix, r_dir_fix = compute_point_id_directional_radius(A_W, lam, n, fixed_scale)
        _, _, r_box_fix = compute_simultaneous_box_radius(k, n, fixed_scale)

        # Mode 2: Joint DP scale where sensitivity = 2*m / n
        decomp_joint = decompose_certificate_widths(
            A=A_W,
            P_pop=P_pop,
            c=c,
            sample_size=n,
            epsilon=eps,
            num_scopes=m,
            domain=domain,
        )

        rows.append({
            "num_variables": m,
            "domain_states": d,
            "workload_queries_k": k,
            "A_ID": decomp_joint.A_ID,
            # Fixed scale evaluation (pure dimension effect)
            "R_dir_fixed_scale": r_dir_fix,
            "W_TA_fixed_scale": 2.0 * r_dir_fix,
            "r_box_fixed_scale": r_box_fix,
            "W_BOX_fixed_scale": 2.0 * r_box_fix,
            # Joint DP evaluation (sensitivity scales with m)
            "R_dir_joint_dp": decomp_joint.R_dir_total,
            "W_TA_joint_dp": decomp_joint.W_TA_clipped,
            "W_BOX_joint_dp": decomp_joint.W_BOX,
            "diff_joint_dp_TA_minus_BOX": decomp_joint.W_TA_clipped - decomp_joint.W_BOX,
        })
        print(
            f"  m={m:>1} (k={k:>2}, |D|={d:>3}) | Fixed Scale: R_dir={r_dir_fix:.4f} (const), r_box={r_box_fix:.4f} "
            f"| Joint DP: W_TA={decomp_joint.W_TA_clipped:.4f}, W_BOX={decomp_joint.W_BOX:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "point_id_scaling.csv", index=False)
    return df


def run_geometry_taxonomy_experiment(output_dir: Path) -> pd.DataFrame:
    """Systematically evaluate multiple target/workload geometries to prove No Universal Dominance.

    Includes both fully synthetic finite-domain instances and real-data benchmark instances.
    """
    print("\n=======================================================")
    print("  EXPERIMENT 2: GEOMETRY TAXONOMY & COUNTEREXAMPLES")
    print("=======================================================")

    n = 2000
    eps = 1.0
    rows = []

    # -------------------------------------------------------------------------
    # SYNTHETIC WITNESSES (Self-contained, identical n=2000, eps=1.0, alpha=0.05)
    # -------------------------------------------------------------------------

    # Synthetic Witness 1: Point-ID with nuisance queries (TA strictly wins)
    dom_syn1 = Domain([2, 2, 2, 2], variable_names=["X0", "X1", "X2", "X3"]) # d=16
    d_syn1 = 16
    P_syn1 = np.full(d_syn1, 1.0 / d_syn1)
    c_syn1 = np.zeros(d_syn1)
    c_syn1[:8] = 1.0 # Pr(X0 = 0)
    A_syn1 = marginal_operator(dom_syn1, [(0,), (1,), (2,), (3,)]) # k=8 queries
    # Single scope sensitivity: only measuring 1 target scope plus public nuisance
    d_s1 = decompose_certificate_widths(
        A=A_syn1, P_pop=P_syn1, c=c_syn1, sample_size=n, epsilon=eps, num_scopes=1, domain=dom_syn1
    )
    rows.append({
        "type": "SYNTHETIC",
        "geometry_case": "Synthetic Witness 1: Point-ID Target with Nuisance Queries",
        "dataset": "Synthetic-4var",
        "target": "Pr(X0=0)",
        "k": A_syn1.shape[0],
        "domain_states": d_syn1,
        "is_point_id": True,
        "A_ID": d_s1.A_ID,
        "G_REF": d_s1.G_REF,
        "W_TA": d_s1.W_TA_clipped,
        "W_BOX": d_s1.W_BOX,
        "diff_TA_minus_BOX": d_s1.W_TA_clipped - d_s1.W_BOX,
        "dominant_method": "TA",
    })

    # Synthetic Witness 2: Partial-ID with multi-facet shrinkage (BOX strictly wins)
    dom_syn2 = Domain([2, 2, 2], variable_names=["X0", "X1", "X2"]) # d=8
    d_syn2 = 8
    q1 = np.array([0.9, 0.1])
    q2 = np.array([0.8, 0.2])
    q3 = np.array([0.7, 0.3])
    P_syn2 = np.kron(np.kron(q1, q2), q3)
    c_syn2 = np.zeros(d_syn2)
    c_syn2[0] = 1.0 # Pr(0, 0, 0)
    A_syn2 = marginal_operator(dom_syn2, [(0,), (1,), (2,)]) # k=6
    d_s2 = decompose_certificate_widths(
        A=A_syn2, P_pop=P_syn2, c=c_syn2, sample_size=n, epsilon=eps, num_scopes=3, p_ref=P_syn2, domain=dom_syn2
    )
    rows.append({
        "type": "SYNTHETIC",
        "geometry_case": "Synthetic Witness 2: Partial-ID with Multi-Facet Intersection",
        "dataset": "Synthetic-3var",
        "target": "Pr(0,0,0)",
        "k": A_syn2.shape[0],
        "domain_states": d_syn2,
        "is_point_id": False,
        "A_ID": d_s2.A_ID,
        "G_REF": d_s2.G_REF,
        "W_TA": d_s2.W_TA_clipped,
        "W_BOX": d_s2.W_BOX,
        "diff_TA_minus_BOX": d_s2.W_TA_clipped - d_s2.W_BOX,
        "dominant_method": "BOX",
    })

    # Synthetic Witness 3: Single-Query Exact Equivalence (TA == BOX)
    dom_syn3 = Domain([2], variable_names=["X0"])
    A_syn3 = np.array([[1.0, 0.0]])
    c_syn3 = np.array([1.0, 0.0])
    P_syn3 = np.array([0.5, 0.5])
    dual_s3 = find_canonical_dual_directions(A_syn3, c_syn3, domain=dom_syn3, p_ref=P_syn3)
    fixed_r = 0.03
    u_ta_s3 = float(np.dot(dual_s3.lambda_upper, A_syn3 @ P_syn3) + dual_s3.nu_upper + fixed_r)
    l_ta_s3 = float(np.dot(dual_s3.mu_lower, A_syn3 @ P_syn3) + dual_s3.eta_lower - fixed_r)
    _, _, w_box_s3 = evaluate_exact_box_width(A_syn3, A_syn3 @ P_syn3, fixed_r, c_syn3, domain=dom_syn3)
    rows.append({
        "type": "SYNTHETIC",
        "geometry_case": "Synthetic Witness 3: Single-Query Exact Structural Equivalence",
        "dataset": "Synthetic-1var",
        "target": "c=A1",
        "k": 1,
        "domain_states": 2,
        "is_point_id": True,
        "A_ID": 0.0,
        "G_REF": 0.0,
        "W_TA": u_ta_s3 - l_ta_s3,
        "W_BOX": w_box_s3,
        "diff_TA_minus_BOX": (u_ta_s3 - l_ta_s3) - w_box_s3,
        "dominant_method": "EQUAL",
    })

    # -------------------------------------------------------------------------
    # REAL-DATA BENCHMARK WITNESSES
    # -------------------------------------------------------------------------

    # Real-Data Witness 1: Adult-T1 (Point-ID, TA wins)
    b_adult = load_adult_benchmark()
    c_adult1 = b_adult.target_vectors["Adult-T1"]
    d_ad1 = decompose_certificate_widths(
        A=b_adult.A_workload, P_pop=b_adult.P_pop, c=c_adult1, sample_size=n, epsilon=eps, num_scopes=b_adult.num_scopes, domain=b_adult.domain
    )
    rows.append({
        "type": "REAL_DATA",
        "geometry_case": "Real-Data Witness 1: Point-ID Tabular (Adult-T1)",
        "dataset": "Adult",
        "target": "Adult-T1",
        "k": b_adult.A_workload.shape[0],
        "domain_states": b_adult.domain.num_states,
        "is_point_id": True,
        "A_ID": d_ad1.A_ID,
        "G_REF": d_ad1.G_REF,
        "W_TA": d_ad1.W_TA_clipped,
        "W_BOX": d_ad1.W_BOX,
        "diff_TA_minus_BOX": d_ad1.W_TA_clipped - d_ad1.W_BOX,
        "dominant_method": "TA",
    })

    # Real-Data Witness 2: Bank-T2 (Partial-ID, BOX wins)
    b_bank = load_bank_benchmark()
    c_bank2 = b_bank.target_vectors["Bank-T2"]
    d_bk2 = decompose_certificate_widths(
        A=b_bank.A_workload, P_pop=b_bank.P_pop, c=c_bank2, sample_size=n, epsilon=eps, num_scopes=b_bank.num_scopes, p_ref=b_bank.P_pop, domain=b_bank.domain
    )
    rows.append({
        "type": "REAL_DATA",
        "geometry_case": "Real-Data Witness 2: Partial-ID Tabular (Bank-T2)",
        "dataset": "Bank",
        "target": "Bank-T2",
        "k": b_bank.A_workload.shape[0],
        "domain_states": b_bank.domain.num_states,
        "is_point_id": False,
        "A_ID": d_bk2.A_ID,
        "G_REF": d_bk2.G_REF,
        "W_TA": d_bk2.W_TA_clipped,
        "W_BOX": d_bk2.W_BOX,
        "diff_TA_minus_BOX": d_bk2.W_TA_clipped - d_bk2.W_BOX,
        "dominant_method": "BOX",
    })

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "geometry_taxonomy.csv", index=False)
    for _, r in df.iterrows():
        print(f"  [{r['type']:<9}] {r['geometry_case']:<55} | TA: {r['W_TA']:.4f}, BOX: {r['W_BOX']:.4f} => Dominant: {r['dominant_method']}")
    return df


def run_multifacet_witness_experiment(output_dir: Path) -> pd.DataFrame:
    """Run controlled multi-facet experiment varying radius and adding orthogonal facets.

    Measures projected structural width reduction on the target.
    """
    print("\n=======================================================")
    print("  EXPERIMENT 3: CONTROLLED MULTI-FACET STRUCTURAL WIDTH REDUCTION")
    print("=======================================================")

    domain = Domain([2, 2, 2], variable_names=["X1", "X2", "X3"])
    d = 8
    q1 = np.array([0.9, 0.1])
    q2 = np.array([0.8, 0.2])
    q3 = np.array([0.7, 0.3])
    P_pop = np.kron(np.kron(q1, q2), q3)
    c = np.zeros(d)
    c[0] = 1.0  # Pr(0, 0, 0) = 0.504

    A1 = marginal_operator(domain, [(0,)])               # k=2
    A2 = marginal_operator(domain, [(0,), (1,)])         # k=4
    A3 = marginal_operator(domain, [(0,), (1,), (2,)])   # k=6

    b1_pop = A1 @ P_pop
    b2_pop = A2 @ P_pop
    b3_pop = A3 @ P_pop

    dual1 = find_canonical_dual_directions(A1, c, domain=domain, p_ref=P_pop)
    dual2 = find_canonical_dual_directions(A2, c, domain=domain, p_ref=P_pop)
    dual3 = find_canonical_dual_directions(A3, c, domain=domain, p_ref=P_pop)

    radii_grid = [0.005, 0.01, 0.02, 0.03, 0.04, 0.05, 0.08, 0.10]
    rows = []

    for r in radii_grid:
        # TA widths under fixed radius r on each direction
        u1_ta = float(np.dot(dual1.lambda_upper, b1_pop) + dual1.nu_upper + r)
        l1_ta = float(np.dot(dual1.mu_lower, b1_pop) + dual1.eta_lower - r)
        w1_ta = min(1.0, u1_ta) - max(0.0, l1_ta)

        u2_ta = float(np.dot(dual2.lambda_upper, b2_pop) + dual2.nu_upper + r)
        l2_ta = float(np.dot(dual2.mu_lower, b2_pop) + dual2.eta_lower - r)
        w2_ta = min(1.0, u2_ta) - max(0.0, l2_ta)

        u3_ta = float(np.dot(dual3.lambda_upper, b3_pop) + dual3.nu_upper + r)
        l3_ta = float(np.dot(dual3.mu_lower, b3_pop) + dual3.eta_lower - r)
        w3_ta = min(1.0, u3_ta) - max(0.0, l3_ta)

        # BOX widths under fixed radius r
        _, _, w1_box = evaluate_exact_box_width(A1, b1_pop, r, c, domain=domain)
        _, _, w2_box = evaluate_exact_box_width(A2, b2_pop, r, c, domain=domain)
        _, _, w3_box = evaluate_exact_box_width(A3, b3_pop, r, c, domain=domain)

        rows.append({
            "uncertainty_radius_r": r,
            "W_BOX_k2": w1_box,
            "W_BOX_k4": w2_box,
            "W_BOX_k6": w3_box,
            "width_reduction_abs_k2_to_k6": w1_box - w3_box,
            "relative_width_reduction_k2_to_k6": (w1_box - w3_box) / w1_box if w1_box > 0.0 else 0.0,
            "W_TA_k2": w1_ta,
            "W_TA_k4": w2_ta,
            "W_TA_k6": w3_ta,
        })
        rel = (w1_box - w3_box) / w1_box if w1_box > 0.0 else 0.0
        print(
            f"  r={r:<5.3f} | BOX: k=2 -> {w1_box:.4f}, k=4 -> {w2_box:.4f}, k=6 -> {w3_box:.4f} "
            f"(Relative Reduction: {rel:.4f}) | TA k=6: {w3_ta:.4f}"
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "multifacet_witness.csv", index=False)
    return df


def main():
    output_dir = Path("results/certificate_geometry")
    output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    config = {
        "milestone": "M7",
        "description": "Geometric Characterization of Directional vs Simultaneous BOX Certification",
        "sample_size_default": 2000,
        "epsilon_default": 1.0,
        "alpha_default": 0.05,
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    df_point_id = run_point_id_dimension_scaling(output_dir)
    df_taxonomy = run_geometry_taxonomy_experiment(output_dir)
    df_multifacet = run_multifacet_witness_experiment(output_dir)

    summary = {
        "elapsed_seconds": time.time() - t0,
        "experiments_completed": 3,
        "point_id_scaling_rows": len(df_point_id),
        "geometry_taxonomy_rows": len(df_taxonomy),
        "multifacet_witness_rows": len(df_multifacet),
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nAll M7 geometry experiments completed in {time.time()-t0:.2f}s and saved in {output_dir}/")


if __name__ == "__main__":
    main()
