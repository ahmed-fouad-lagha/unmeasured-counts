"""
Milestone M6 Experiment Runner:
Privately Adapted Target-Aware (PA-TA) Certification across Synthetic & Real-Data Benchmarks.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from private_structural_identification.bounds import (
    WorkloadPolytope,
    interval_structural_bounds,
)
from private_structural_identification.domains import Domain
from private_structural_identification.laplace import (
    laplace_simultaneous_radius,
)
from private_structural_identification.private_reference import (
    check_point_identification_dispatch,
    construct_product_reference,
    project_to_simplex,
)
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    hoeffding_simultaneous_radius,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import (
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
)
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.workloads import marginal_operator


def bootstrap_mean_diff_ci(
    diffs: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Compute bootstrap mean and (1-alpha) percentile confidence interval for paired differences."""
    generator = rng if rng is not None else np.random.default_rng(12345)
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    if n <= 1:
        return mean_diff, mean_diff, mean_diff
    indices = generator.integers(0, n, size=(n_boot, n))
    boot_means = np.mean(diffs[indices], axis=1)
    ci_lower = float(np.percentile(boot_means, 100.0 * (alpha / 2.0)))
    ci_upper = float(np.percentile(boot_means, 100.0 * (1.0 - alpha / 2.0)))
    return mean_diff, ci_lower, ci_upper


# ==============================================================================
# 1. Synthetic Mechanism Check
# ==============================================================================

def run_synthetic_mechanism_check(
    output_dir: Path,
    n_reps: int = 500,
) -> dict[str, Any]:
    """Run synthetic experiment testing whether private reference learning reduces G_REF."""
    print("\n=======================================================")
    print("  SECTION 1: SYNTHETIC MECHANISM CHECK")
    print("=======================================================")

    domain = Domain([2, 2, 2], variable_names=["X1", "X2", "X3"])
    d = domain.num_states
    
    q1_true = np.array([0.9, 0.1])
    q2_true = np.array([0.8, 0.2])
    q3_true = np.array([0.7, 0.3])
    P_pop = np.kron(np.kron(q1_true, q2_true), q3_true)
    P_pop = P_pop / np.sum(P_pop)

    A_W = marginal_operator(domain, [(0,), (1,), (2,)])
    b_pop = A_W @ P_pop

    c = np.zeros(d)
    c[0] = 1.0  # S(P) = Pr(0, 0, 0)
    s_true = float(np.dot(c, P_pop))

    poly = WorkloadPolytope(A_W, b_pop)
    res_min = poly.minimize(c)
    res_max = poly.maximize(c)
    A_ID = res_max.fun - res_min.fun

    dual_unif = find_canonical_dual_directions(A=A_W, c=c, domain=domain, p_ref=np.full(d, 1.0 / d))
    u_unif = min(1.0, float(np.dot(dual_unif.lambda_upper, b_pop) + dual_unif.nu_upper))
    l_unif = max(0.0, float(np.dot(dual_unif.mu_lower, b_pop) + dual_unif.eta_lower))
    A_REF_unif = max(0.0, u_unif - l_unif)
    G_REF_unif = A_REF_unif - A_ID

    dual_oracle = find_canonical_dual_directions(A=A_W, c=c, domain=domain, p_ref=P_pop)
    u_oracle = min(1.0, float(np.dot(dual_oracle.lambda_upper, b_pop) + dual_oracle.nu_upper))
    l_oracle = max(0.0, float(np.dot(dual_oracle.mu_lower, b_pop) + dual_oracle.eta_lower))
    A_REF_oracle = max(0.0, u_oracle - l_oracle)
    G_REF_oracle = A_REF_oracle - A_ID

    print(f"Domain: |D|={d}, Workload k={A_W.shape[0]}, Target: Pr(0,0,0)")
    print(f"True Target Value S(P): {s_true:.4f}")
    print(f"Exact Identified Set:   [{res_min.fun:.4f}, {res_max.fun:.4f}] (A_ID = {A_ID:.4f})")
    print(f"Uniform Reference:      [{l_unif:.4f}, {u_unif:.4f}] (A_REF = {A_REF_unif:.4f}, G_REF = {G_REF_unif:.4f})")
    print(f"Oracle Reference:       [{l_oracle:.4f}, {u_oracle:.4f}] (A_REF = {A_REF_oracle:.4f}, G_REF = {G_REF_oracle:.4f})")

    n = 2000
    eps = 1.0
    rho_grid = [0.0, 0.05, 0.10, 0.20, 0.30]

    op_1way_list = [marginal_operator(domain, [(v,)]) for v in range(3)]
    m_vars = 3
    delta_1_ref = 2.0 * float(m_vars) / float(n)
    num_scopes = 3
    delta_1_cert = 2.0 * float(num_scopes) / float(n)

    budget = JointSamplingPrivacyBudget.equal_split(0.05)
    alpha_s = budget.alpha_samp / 2.0
    alpha_p = budget.alpha_priv / 2.0

    synth_rows = []
    for rho in rho_grid:
        covered = 0
        widths = []
        g_refs = []

        eps_ref = rho * eps
        eps_cert = (1.0 - rho) * eps
        scale_ref = delta_1_ref / eps_ref if eps_ref > 0 else 0.0
        scale_cert = delta_1_cert / eps_cert

        for rep in range(n_reps):
            rng = np.random.default_rng(202600 + int(rho * 1000) + rep)
            P_hat = sample_empirical_distribution(P_pop, n, rng=rng)
            b_hat = A_W @ P_hat
            noise_cert = rng.laplace(0.0, scale_cert, size=A_W.shape[0])
            b_tilde = b_hat + noise_cert

            if rho == 0.0:
                dual_pair = dual_unif
            else:
                marginals_priv = []
                for op in op_1way_list:
                    q_emp = op @ P_hat
                    noise = rng.laplace(0.0, scale_ref, size=len(q_emp))
                    marginals_priv.append(project_to_simplex(q_emp + noise))
                p_ref_priv = construct_product_reference(marginals_priv)
                dual_pair = find_canonical_dual_directions(A=A_W, c=c, domain=domain, p_ref=p_ref_priv)

            r_s_up = directional_sampling_radius(A_W, dual_pair.lambda_upper, n, alpha=alpha_s)
            r_p_up = directional_laplace_radius(dual_pair.lambda_upper, scale_cert, alpha=alpha_p)
            r_s_low = directional_sampling_radius(A_W, dual_pair.mu_lower, n, alpha=alpha_s)
            r_p_low = directional_laplace_radius(dual_pair.mu_lower, scale_cert, alpha=alpha_p)

            val_up = float(np.dot(dual_pair.lambda_upper, b_tilde) + dual_pair.nu_upper + r_s_up + r_p_up)
            val_low = float(np.dot(dual_pair.mu_lower, b_tilde) + dual_pair.eta_lower - (r_s_low + r_p_low))

            u_clip = min(1.0, val_up)
            l_clip = max(0.0, val_low)
            if l_clip > u_clip:
                l_clip, u_clip = 0.0, 1.0

            is_cov = (l_clip - 1e-9 <= s_true <= u_clip + 1e-9)
            if is_cov:
                covered += 1
            widths.append(u_clip - l_clip)

            u_p = min(1.0, float(np.dot(dual_pair.lambda_upper, b_pop) + dual_pair.nu_upper))
            l_p = max(0.0, float(np.dot(dual_pair.mu_lower, b_pop) + dual_pair.eta_lower))
            a_p = max(0.0, u_p - l_p)
            g_refs.append(a_p - A_ID)

        mean_w = float(np.mean(widths))
        mean_g = float(np.mean(g_refs))
        cov = float(covered / n_reps)
        synth_rows.append({
            "rho": rho,
            "mean_width": mean_w,
            "mean_G_REF": mean_g,
            "coverage": cov,
        })
        print(f"  rho={rho:<4.2f} => Mean Width: {mean_w:.4f}, Mean G_REF: {mean_g:.4f} (vs Unif {G_REF_unif:.4f}), Cov: {cov*100:.1f}%")

    synth_df = pd.DataFrame(synth_rows)
    synth_df.to_csv(output_dir / "synthetic_mechanism.csv", index=False)

    return {
        "s_true": s_true,
        "A_ID": A_ID,
        "A_REF_uniform": A_REF_unif,
        "G_REF_uniform": G_REF_unif,
        "A_REF_oracle": A_REF_oracle,
        "G_REF_oracle": G_REF_oracle,
        "results": synth_rows,
    }


# ==============================================================================
# 2. Real-Data Benchmark
# ==============================================================================

def run_real_data_benchmark(
    output_dir: Path,
    n_reps: int = 500,
    sample_sizes: list[int] | None = None,
    epsilons: list[float] | None = None,
    rhos: list[float] | None = None,
) -> dict[str, Any]:
    """Run full real-data benchmark across Adult, Bank, and Taiwanese Credit."""
    print("\n=======================================================")
    print("  SECTION 2: REAL-DATA BENCHMARK")
    print("=======================================================")

    if sample_sizes is None:
        sample_sizes = [500, 2000, 10000]
    if epsilons is None:
        epsilons = [0.25, 1.0, 4.0]
    if rhos is None:
        rhos = [0.05, 0.10, 0.20, 0.30]

    benchmarks = [
        load_adult_benchmark(),
        load_bank_benchmark(),
        load_credit_benchmark(),
    ]

    coverage_rows = []
    width_rows = []
    paired_rows = []

    total_conditions = len(benchmarks) * 2 * len(sample_sizes) * len(epsilons)
    cond_idx = 0
    t_start_all = time.time()

    for b in benchmarks:
        A_W = b.A_workload
        P_pop = b.P_pop
        d = b.domain.num_states
        k = A_W.shape[0]
        num_scopes = b.num_scopes
        b_pop = A_W @ P_pop

        # Precompute 1-way marginal operators for fast Stage 1 estimation
        num_vars = len(b.domain.cardinalities)
        op_1way_list = [marginal_operator(b.domain, [(v,)]) for v in range(num_vars)]

        for target_name in b.target_names:
            c = b.target_vectors[target_name]
            s_true = b.true_target_values[target_name]
            A_ID = b.exact_id_ambiguity[target_name]
            c_min = float(np.min(c))
            c_max = float(np.max(c))

            is_point_id, r_span = check_point_identification_dispatch(A_W, c)
            id_status = "ALREADY_IDENTIFIED" if is_point_id else "PARTIALLY_IDENTIFIED"

            # Pre-compute Uniform and Oracle dual directions
            dual_unif = find_canonical_dual_directions(A=A_W, c=c, domain=b.domain, p_ref=np.full(d, 1.0 / d))
            u_unif = min(c_max, float(np.dot(dual_unif.lambda_upper, b_pop) + dual_unif.nu_upper))
            l_unif = max(c_min, float(np.dot(dual_unif.mu_lower, b_pop) + dual_unif.eta_lower))
            A_REF_unif = max(0.0, u_unif - l_unif)
            G_REF_unif = A_REF_unif - A_ID

            dual_oracle = find_canonical_dual_directions(A=A_W, c=c, domain=b.domain, p_ref=P_pop)
            u_oracle = min(c_max, float(np.dot(dual_oracle.lambda_upper, b_pop) + dual_oracle.nu_upper))
            l_oracle = max(c_min, float(np.dot(dual_oracle.mu_lower, b_pop) + dual_oracle.eta_lower))
            A_REF_oracle = max(0.0, u_oracle - l_oracle)
            G_REF_oracle = A_REF_oracle - A_ID

            for n in sample_sizes:
                for eps in epsilons:
                    cond_idx += 1
                    t_cond_start = time.time()

                    method_names = [
                        "BOX",
                        "TA-UNIFORM",
                        "PA-TA (rho=0.05)",
                        "PA-TA (rho=0.10)",
                        "PA-TA (rho=0.20)",
                        "PA-TA (rho=0.30)",
                        "ORACLE-TA",
                    ]
                    rep_widths = {m: np.zeros(n_reps) for m in method_names}
                    rep_covered = {m: np.zeros(n_reps, dtype=bool) for m in method_names}
                    rep_g_refs = {m: np.zeros(n_reps) for m in method_names}
                    rep_crossed = {m: np.zeros(n_reps, dtype=bool) for m in method_names}

                    budget_5pct = JointSamplingPrivacyBudget.equal_split(0.05)
                    alpha_s = budget_5pct.alpha_samp / 2.0
                    alpha_p = budget_5pct.alpha_priv / 2.0

                    # Pre-calculate Box radii for full epsilon
                    delta_1_full = 2.0 * float(num_scopes) / float(n)
                    scale_full = delta_1_full / eps
                    r_priv_box = laplace_simultaneous_radius(scale_full, k, alpha=budget_5pct.alpha_priv)
                    r_samp_box = hoeffding_simultaneous_radius(sample_size=n, num_queries=k, alpha=budget_5pct.alpha_samp)
                    r_tot_box = r_priv_box + r_samp_box

                    # Precompute directional radii for fixed dual directions
                    # 1. TA-UNIFORM radii (uses scale_full)
                    r_s_up_unif = directional_sampling_radius(A_W, dual_unif.lambda_upper, n, alpha=alpha_s)
                    r_p_up_unif = directional_laplace_radius(dual_unif.lambda_upper, scale_full, alpha=alpha_p)
                    r_tot_up_unif = r_s_up_unif + r_p_up_unif

                    r_s_low_unif = directional_sampling_radius(A_W, dual_unif.mu_lower, n, alpha=alpha_s)
                    r_p_low_unif = directional_laplace_radius(dual_unif.mu_lower, scale_full, alpha=alpha_p)
                    r_tot_low_unif = r_s_low_unif + r_p_low_unif

                    # 2. ORACLE-TA radii (uses scale_full)
                    r_s_up_orc = directional_sampling_radius(A_W, dual_oracle.lambda_upper, n, alpha=alpha_s)
                    r_p_up_orc = directional_laplace_radius(dual_oracle.lambda_upper, scale_full, alpha=alpha_p)
                    r_tot_up_orc = r_s_up_orc + r_p_up_orc

                    r_s_low_orc = directional_sampling_radius(A_W, dual_oracle.mu_lower, n, alpha=alpha_s)
                    r_p_low_orc = directional_laplace_radius(dual_oracle.mu_lower, scale_full, alpha=alpha_p)
                    r_tot_low_orc = r_s_low_orc + r_p_low_orc

                    # Stage 1 reference noise parameters
                    delta_1_ref = 2.0 * float(num_vars) / float(n)

                    for rep in range(n_reps):
                        # Deterministic, process-independent per-replicate seed.
                        seed_rep = stable_seed(b.name, target_name, n, eps, rep)
                        rng = np.random.default_rng(seed_rep)

                        # Sample empirical distribution ONCE per paired trial
                        P_hat = sample_empirical_distribution(P_pop, n, rng=rng)
                        b_hat = A_W @ P_hat

                        # 1. BOX baseline (M3 / M5)
                        noise_box = rng.laplace(0.0, scale_full, size=k)
                        b_tilde_box = b_hat + noise_box
                        w_box = IntervalWorkload(
                            A=A_W,
                            lower=b_tilde_box - r_tot_box,
                            upper=b_tilde_box + r_tot_box,
                            domain=b.domain,
                        )
                        res_box = interval_structural_bounds(w_box, c)
                        if res_box.success:
                            w_b = res_box.ambiguity
                            rep_widths["BOX"][rep] = w_b
                            rep_covered["BOX"][rep] = (res_box.lower - 1e-9 <= s_true <= res_box.upper + 1e-9)
                        else:
                            rep_widths["BOX"][rep] = 1.0
                            rep_covered["BOX"][rep] = False
                        rep_g_refs["BOX"][rep] = 0.0

                        # 2. TA-UNIFORM baseline (rho=0)
                        rng_ta = np.random.default_rng(seed_rep + 1000)
                        noise_ta = rng_ta.laplace(0.0, scale_full, size=k)
                        b_tilde_ta = b_hat + noise_ta
                        val_up_ta = float(np.dot(dual_unif.lambda_upper, b_tilde_ta) + dual_unif.nu_upper + r_tot_up_unif)
                        val_low_ta = float(np.dot(dual_unif.mu_lower, b_tilde_ta) + dual_unif.eta_lower - r_tot_low_unif)
                        u_ta = min(c_max, val_up_ta)
                        l_ta = max(c_min, val_low_ta)
                        if l_ta > u_ta:
                            rep_crossed["TA-UNIFORM"][rep] = True
                            l_ta, u_ta = c_min, c_max
                        rep_widths["TA-UNIFORM"][rep] = u_ta - l_ta
                        rep_covered["TA-UNIFORM"][rep] = (l_ta - 1e-9 <= s_true <= u_ta + 1e-9)
                        rep_g_refs["TA-UNIFORM"][rep] = G_REF_unif

                        # 3. PA-TA for each rho
                        for rho_val in rhos:
                            m_label = f"PA-TA (rho={rho_val:.2f})"
                            rng_pata = np.random.default_rng(seed_rep + 2000 + int(rho_val * 1000))

                            if is_point_id:
                                # Structural dispatch: exactly identical to TA-UNIFORM at rho_eff=0
                                rep_widths[m_label][rep] = rep_widths["TA-UNIFORM"][rep]
                                rep_covered[m_label][rep] = rep_covered["TA-UNIFORM"][rep]
                                rep_g_refs[m_label][rep] = 0.0
                                rep_crossed[m_label][rep] = rep_crossed["TA-UNIFORM"][rep]
                            else:
                                # Partially identified: Stage 1 private reference estimation
                                eps_ref = rho_val * eps
                                eps_cert = (1.0 - rho_val) * eps
                                scale_ref = delta_1_ref / eps_ref
                                scale_cert = delta_1_full / eps_cert

                                marginals_priv = []
                                for op in op_1way_list:
                                    q_emp = op @ P_hat
                                    noise_1w = rng_pata.laplace(0.0, scale_ref, size=len(q_emp))
                                    marginals_priv.append(project_to_simplex(q_emp + noise_1w))
                                p_ref_priv = construct_product_reference(marginals_priv)

                                dual_pata = find_canonical_dual_directions(
                                    A=A_W, c=c, domain=b.domain, p_ref=p_ref_priv
                                )

                                # Stage 2 certification release
                                noise_cert = rng_pata.laplace(0.0, scale_cert, size=k)
                                b_tilde_pata = b_hat + noise_cert

                                r_s_up = directional_sampling_radius(A_W, dual_pata.lambda_upper, n, alpha=alpha_s)
                                r_p_up = directional_laplace_radius(dual_pata.lambda_upper, scale_cert, alpha=alpha_p)
                                r_tot_up = r_s_up + r_p_up

                                r_s_low = directional_sampling_radius(A_W, dual_pata.mu_lower, n, alpha=alpha_s)
                                r_p_low = directional_laplace_radius(dual_pata.mu_lower, scale_cert, alpha=alpha_p)
                                r_tot_low = r_s_low + r_p_low

                                val_up_p = float(np.dot(dual_pata.lambda_upper, b_tilde_pata) + dual_pata.nu_upper + r_tot_up)
                                val_low_p = float(np.dot(dual_pata.mu_lower, b_tilde_pata) + dual_pata.eta_lower - r_tot_low)

                                u_p = min(c_max, val_up_p)
                                l_p = max(c_min, val_low_p)
                                if l_p > u_p:
                                    rep_crossed[m_label][rep] = True
                                    l_p, u_p = c_min, c_max

                                rep_widths[m_label][rep] = u_p - l_p
                                rep_covered[m_label][rep] = (l_p - 1e-9 <= s_true <= u_p + 1e-9)

                                # Realized G_REF
                                u_pop_ref = min(c_max, float(np.dot(dual_pata.lambda_upper, b_pop) + dual_pata.nu_upper))
                                l_pop_ref = max(c_min, float(np.dot(dual_pata.mu_lower, b_pop) + dual_pata.eta_lower))
                                a_pop_ref = max(0.0, u_pop_ref - l_pop_ref)
                                rep_g_refs[m_label][rep] = a_pop_ref - A_ID

                        # 4. ORACLE-TA (Diagnostic Benchmark)
                        rng_orc = np.random.default_rng(seed_rep + 9000)
                        noise_orc = rng_orc.laplace(0.0, scale_full, size=k)
                        b_tilde_orc = b_hat + noise_orc
                        val_up_orc = float(np.dot(dual_oracle.lambda_upper, b_tilde_orc) + dual_oracle.nu_upper + r_tot_up_orc)
                        val_low_orc = float(np.dot(dual_oracle.mu_lower, b_tilde_orc) + dual_oracle.eta_lower - r_tot_low_orc)
                        u_orc = min(c_max, val_up_orc)
                        l_orc = max(c_min, val_low_orc)
                        if l_orc > u_orc:
                            rep_crossed["ORACLE-TA"][rep] = True
                            l_orc, u_orc = c_min, c_max
                        rep_widths["ORACLE-TA"][rep] = u_orc - l_orc
                        rep_covered["ORACLE-TA"][rep] = (l_orc - 1e-9 <= s_true <= u_orc + 1e-9)
                        rep_g_refs["ORACLE-TA"][rep] = G_REF_oracle

                    # Record metrics
                    for m in method_names:
                        w_arr = rep_widths[m]
                        c_arr = rep_covered[m]
                        g_arr = rep_g_refs[m]

                        coverage_rows.append({
                            "dataset": b.name,
                            "target": target_name,
                            "id_status": id_status,
                            "n": n,
                            "epsilon": eps,
                            "method": m,
                            "nominal_coverage": 0.95,
                            "empirical_coverage": float(np.mean(c_arr)),
                            "num_trials": n_reps,
                        })

                        width_rows.append({
                            "dataset": b.name,
                            "target": target_name,
                            "id_status": id_status,
                            "n": n,
                            "epsilon": eps,
                            "method": m,
                            "A_ID": A_ID,
                            "mean_width": float(np.mean(w_arr)),
                            "median_width": float(np.median(w_arr)),
                            "std_width": float(np.std(w_arr)),
                            "p25_width": float(np.percentile(w_arr, 25)),
                            "p75_width": float(np.percentile(w_arr, 75)),
                            "mean_excess_width": float(np.mean(w_arr) - A_ID),
                            "mean_G_REF": float(np.mean(g_arr)),
                            "empty_endpoint_intersections": int(np.sum(rep_crossed[m])),
                        })

                    # Paired comparisons against BOX and TA-UNIFORM
                    w_box = rep_widths["BOX"]
                    w_ta_unif = rep_widths["TA-UNIFORM"]

                    for m in method_names:
                        if m == "BOX":
                            continue
                        w_m = rep_widths[m]

                        diff_vs_box = w_m - w_box
                        mean_d_box, ci_low_box, ci_high_box = bootstrap_mean_diff_ci(diff_vs_box)
                        prop_tighter_box = float(np.mean(w_m < w_box))

                        diff_vs_ta = w_m - w_ta_unif
                        mean_d_ta, ci_low_ta, ci_high_ta = bootstrap_mean_diff_ci(diff_vs_ta)
                        prop_tighter_ta = float(np.mean(w_m < w_ta_unif))

                        paired_rows.append({
                            "dataset": b.name,
                            "target": target_name,
                            "id_status": id_status,
                            "n": n,
                            "epsilon": eps,
                            "method": m,
                            "mean_width": float(np.mean(w_m)),
                            "mean_width_box": float(np.mean(w_box)),
                            "mean_width_ta_unif": float(np.mean(w_ta_unif)),
                            "diff_vs_box_mean": mean_d_box,
                            "diff_vs_box_ci_lower": ci_low_box,
                            "diff_vs_box_ci_upper": ci_high_box,
                            "prop_tighter_than_box": prop_tighter_box,
                            "diff_vs_ta_mean": mean_d_ta,
                            "diff_vs_ta_ci_lower": ci_low_ta,
                            "diff_vs_ta_ci_upper": ci_high_ta,
                            "prop_tighter_than_ta": prop_tighter_ta,
                        })

                    t_cond_elapsed = time.time() - t_cond_start
                    box_w = float(np.mean(rep_widths["BOX"]))
                    ta_u_w = float(np.mean(rep_widths["TA-UNIFORM"]))
                    pata_10_w = float(np.mean(rep_widths["PA-TA (rho=0.10)"]))
                    orc_w = float(np.mean(rep_widths["ORACLE-TA"]))
                    print(
                        f"[{cond_idx:02d}/{total_conditions}] {b.name:<6} {target_name:<9} ({id_status[:7]}) n={n:>5} eps={eps:<4.2f} "
                        f"| BOX={box_w:.4f}, TA-U={ta_u_w:.4f}, PA-TA(0.10)={pata_10_w:.4f}, ORC={orc_w:.4f} ({t_cond_elapsed:.2f}s)",
                        flush=True,
                    )

    # Save CSV artifacts
    df_coverage = pd.DataFrame(coverage_rows)
    df_widths = pd.DataFrame(width_rows)
    df_paired = pd.DataFrame(paired_rows)

    df_coverage.to_csv(output_dir / "coverage.csv", index=False)
    df_widths.to_csv(output_dir / "widths.csv", index=False)
    df_paired.to_csv(output_dir / "paired_comparison.csv", index=False)

    ref_gap_summary = (
        df_widths[df_widths["epsilon"] == 1.0]
        .groupby(["dataset", "target", "id_status", "method"])[["mean_G_REF", "mean_width", "mean_excess_width"]]
        .mean()
        .reset_index()
    )
    ref_gap_summary.to_csv(output_dir / "reference_gap.csv", index=False)

    summary_data = {
        "num_datasets": len(benchmarks),
        "num_targets": 6,
        "sample_sizes": sample_sizes,
        "epsilons": epsilons,
        "rhos": rhos,
        "num_replicates": n_reps,
        "total_conditions": total_conditions,
        "elapsed_seconds": time.time() - t_start_all,
    }
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary_data, f, indent=2)

    print(f"\nAll M6 benchmark artifacts successfully saved in {output_dir}/ (Total time: {time.time()-t_start_all:.2f}s)", flush=True)
    return summary_data


def main():
    output_dir = Path("results/private_adaptive_certification_corrected")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = {
        "milestone": "M6",
        "description": "Exploratory privately adapted target-aware certification benchmark",
        "sample_sizes": [500, 2000, 10000],
        "epsilons": [0.25, 1.0, 4.0],
        "rhos": [0.05, 0.10, 0.20, 0.30],
        "rho_baseline": 0.00,
        "replicates_per_condition": 500,
        "nominal_confidence": 0.95,
        "alpha": 0.05,
        "crossed_endpoint_policy": "use full known target range",
    }
    with open(output_dir / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    synth_summary = run_synthetic_mechanism_check(output_dir, n_reps=500)
    benchmark_summary = run_real_data_benchmark(output_dir, n_reps=500)


if __name__ == "__main__":
    main()
