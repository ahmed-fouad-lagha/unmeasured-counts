"""
Milestone M7: Geometric Analysis of Private Structural Certification.

Theoretical foundation and exact computational tools comparing:
1. Simultaneous BOX certification (polytope projection)
2. Directional / Target-Aware (TA) certification (dual scalarization)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence
import numpy as np
from scipy.optimize import linprog

from private_structural_identification.domains import Domain
from private_structural_identification.bounds import WorkloadPolytope, interval_structural_bounds
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    hoeffding_simultaneous_radius,
)
from private_structural_identification.laplace import laplace_simultaneous_radius
from private_structural_identification.target_aware import (
    DualDirectionPair,
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
)


@dataclass(frozen=True)
class GeometricWidthDecomposition:
    """Exact mathematical decomposition of structural certificate widths.

    Attributes
    ----------
    A_ID:
        True identification ambiguity (population identified set width).
    G_REF:
        Reference prior duality gap A_REF(p_ref) - A_ID >= 0.
    R_dir_upper:
        Directional uncertainty radius for upper bound.
    R_dir_lower:
        Directional uncertainty radius for lower bound.
    R_dir_total:
        Total directional measurement uncertainty R_dir_upper + R_dir_lower.
    noise_residual:
        Realized measurement noise scalarization (lambda - mu)^T (tilde_b - b_pop).
    W_TA_raw:
        Unclipped directional width A_ID + G_REF + R_dir_total + noise_residual.
    W_TA_clipped:
        Physically clipped directional width.
    W_BOX:
        Projected simultaneous BOX width.
    is_point_identified:
        True if target is point-identified (c in span(A^T, 1)).
    """

    A_ID: float
    G_REF: float
    R_dir_upper: float
    R_dir_lower: float
    R_dir_total: float
    noise_residual: float
    W_TA_raw: float
    W_TA_clipped: float
    W_BOX: float
    is_point_identified: bool


def check_exact_point_identification(
    A: np.ndarray,
    c: np.ndarray,
    tol: float = 1e-9,
) -> tuple[bool, np.ndarray | None, float | None, float]:
    """Check if c lies in affine span(A^T, 1) and return exact dual coefficients (lambda, nu).

    Returns
    -------
    (is_point_id, lambda_vec, nu_scalar, span_residual)
    """
    A_arr = np.asarray(A, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    k, d = A_arr.shape

    M = np.column_stack([A_arr.T, np.ones(d)])
    sol, residuals, rank, s = np.linalg.lstsq(M, c_arr, rcond=None)
    reconstruction = M @ sol
    r_span = float(np.max(np.abs(reconstruction - c_arr)))

    if r_span <= tol:
        lam = sol[:k]
        nu = float(sol[k])
        return True, lam, nu, r_span
    return False, None, None, r_span


def compute_point_id_directional_radius(
    A: np.ndarray,
    lambda_vec: np.ndarray,
    sample_size: int,
    scale_priv: float,
    alpha_samp: float = 0.025,
    alpha_priv: float = 0.025,
) -> tuple[float, float, float]:
    """Compute exact directional radii for a point-identified target with dual multiplier lambda.

    Returns
    -------
    (r_samp, r_priv, r_total)
    """
    r_samp = directional_sampling_radius(A, lambda_vec, sample_size, alpha=alpha_samp)
    r_priv = directional_laplace_radius(lambda_vec, scale_priv, alpha=alpha_priv)
    return r_samp, r_priv, r_samp + r_priv


def compute_simultaneous_box_radius(
    k: int,
    sample_size: int,
    scale_priv: float,
    alpha_samp: float = 0.025,
    alpha_priv: float = 0.025,
) -> tuple[float, float, float]:
    """Compute simultaneous coordinate-wise radius r_box across k queries.

    ``alpha_samp`` and ``alpha_priv`` are the actual component failure budgets;
    their sum bounds the failure probability of the combined workload region.

    Returns
    -------
    (r_samp_box, r_priv_box, r_total_box)
    """
    r_samp = hoeffding_simultaneous_radius(num_queries=k, sample_size=sample_size, alpha=alpha_samp)
    r_priv = laplace_simultaneous_radius(scale=scale_priv, num_queries=k, alpha=alpha_priv)
    return r_samp, r_priv, r_samp + r_priv


def evaluate_exact_box_width(
    A: np.ndarray,
    b_center: np.ndarray,
    r_box: float,
    c: np.ndarray,
    domain: Domain | None = None,
) -> tuple[float, float, float]:
    """Solve primal LP to compute exact projected BOX certificate bounds [L_BOX, U_BOX].

    Returns
    -------
    (L_BOX, U_BOX, W_BOX)
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b_center, dtype=np.float64).ravel()
    c_arr = np.asarray(c, dtype=np.float64).ravel()

    w_box = IntervalWorkload(
        A=A_arr,
        lower=b_arr - r_box,
        upper=b_arr + r_box,
        domain=domain,
    )
    res = interval_structural_bounds(w_box, c_arr)
    if not res.success:
        # Fallback to [min(c), max(c)] if infeasible
        c_min = float(np.min(c_arr))
        c_max = float(np.max(c_arr))
        return c_min, c_max, c_max - c_min

    return res.lower, res.upper, res.ambiguity


def decompose_certificate_widths(
    A: np.ndarray,
    P_pop: np.ndarray,
    c: np.ndarray,
    sample_size: int,
    epsilon: float,
    num_scopes: int = 1,
    p_ref: np.ndarray | None = None,
    b_noisy: np.ndarray | None = None,
    domain: Domain | None = None,
    budget: JointSamplingPrivacyBudget | None = None,
) -> GeometricWidthDecomposition:
    """Decompose directional certificate width and compare with BOX certificate width.

    Parameters
    ----------
    A:
        Workload matrix (k, d).
    P_pop:
        Population distribution (d,).
    c:
        Structural target vector (d,).
    sample_size:
        Dataset size n.
    epsilon:
        Privacy budget.
    num_scopes:
        Number of scopes for sensitivity calculation.
    p_ref:
        Reference distribution for TA dual direction (default: P_pop for Oracle-TA).
    b_noisy:
        Optional noisy workload realization (default: b_pop = A P_pop).
    domain:
        Domain representation.
    budget:
        Statistical budget (default: 5% split 2.5%/2.5%).

    Returns
    -------
    GeometricWidthDecomposition
    """
    if budget is None:
        budget = JointSamplingPrivacyBudget.equal_split(0.05)

    A_arr = np.asarray(A, dtype=np.float64)
    P_arr = np.asarray(P_pop, dtype=np.float64).ravel()
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    k, d = A_arr.shape
    b_pop = A_arr @ P_arr

    b_center = b_pop if b_noisy is None else np.asarray(b_noisy, dtype=np.float64).ravel()

    # 1. Identification ambiguity
    poly = WorkloadPolytope(A_arr, b_pop)
    res_min = poly.minimize(c_arr)
    res_max = poly.maximize(c_arr)
    A_ID = float(res_max.fun - res_min.fun)

    # 2. Check Point Identification
    is_point_id, lam_pt, nu_pt, _ = check_exact_point_identification(A_arr, c_arr)

    # 3. Dual directions
    ref_vec = P_arr if p_ref is None else np.asarray(p_ref, dtype=np.float64).ravel()
    dual_pair = find_canonical_dual_directions(A=A_arr, c=c_arr, domain=domain, p_ref=ref_vec)

    # Population reference gap
    c_min = float(np.min(c_arr))
    c_max = float(np.max(c_arr))
    u_pop_ref = min(c_max, float(np.dot(dual_pair.lambda_upper, b_pop) + dual_pair.nu_upper))
    l_pop_ref = max(c_min, float(np.dot(dual_pair.mu_lower, b_pop) + dual_pair.eta_lower))
    A_REF = max(0.0, u_pop_ref - l_pop_ref)
    G_REF = max(0.0, A_REF - A_ID)

    # 4. Radii
    delta_1 = 2.0 * float(num_scopes) / float(sample_size)
    scale_priv = delta_1 / epsilon
    alpha_s = budget.alpha_samp / 2.0
    alpha_p = budget.alpha_priv / 2.0

    r_s_up = directional_sampling_radius(A_arr, dual_pair.lambda_upper, sample_size, alpha=alpha_s)
    r_p_up = directional_laplace_radius(dual_pair.lambda_upper, scale_priv, alpha=alpha_p)
    R_dir_up = r_s_up + r_p_up

    r_s_low = directional_sampling_radius(A_arr, dual_pair.mu_lower, sample_size, alpha=alpha_s)
    r_p_low = directional_laplace_radius(dual_pair.mu_lower, scale_priv, alpha=alpha_p)
    R_dir_low = r_s_low + r_p_low

    R_dir_tot = R_dir_up + R_dir_low

    # Noise residual
    delta_b = b_center - b_pop
    noise_res = float(np.dot(dual_pair.lambda_upper - dual_pair.mu_lower, delta_b))

    # Raw and clipped TA width
    val_up = float(np.dot(dual_pair.lambda_upper, b_center) + dual_pair.nu_upper + R_dir_up)
    val_low = float(np.dot(dual_pair.mu_lower, b_center) + dual_pair.eta_lower - R_dir_low)
    W_TA_raw = val_up - val_low

    u_clip = min(c_max, val_up)
    l_clip = max(c_min, val_low)
    if l_clip > u_clip:
        l_clip = u_clip = 0.5 * (l_clip + u_clip)
    W_TA_clipped = u_clip - l_clip

    # 5. BOX width
    _, _, r_box_tot = compute_simultaneous_box_radius(
        k, sample_size, scale_priv, budget.alpha_samp, budget.alpha_priv
    )
    _, _, W_BOX = evaluate_exact_box_width(A_arr, b_center, r_box_tot, c_arr, domain=domain)

    return GeometricWidthDecomposition(
        A_ID=A_ID,
        G_REF=G_REF,
        R_dir_upper=R_dir_up,
        R_dir_lower=R_dir_low,
        R_dir_total=R_dir_tot,
        noise_residual=noise_res,
        W_TA_raw=W_TA_raw,
        W_TA_clipped=W_TA_clipped,
        W_BOX=W_BOX,
        is_point_identified=is_point_id,
    )


# ==============================================================================
# Controlled Witness Construction for Multi-Facet Geometry Hypothesis
# ==============================================================================

def construct_controlled_multifacet_witness(
    sample_size: int = 2000,
    epsilon: float = 1.0,
    radius_override: float | None = None,
) -> dict[str, Any]:
    """Construct controlled witness demonstrating that adding independent facets shrinks BOX width

    while holding the target-aware directional structure and radius fixed.

    Domain: 3 binary variables (8 states).
    Target: c = [1, 0, 0, 0, 0, 0, 0, 0] (Indicator of state (0, 0, 0)).
    Workload 1 (A1): 1-way marginal of variable 0 (k=2).
    Workload 2 (A2): 1-way marginals of variables 0, 1, 2 (k=6).
    """
    domain = Domain([2, 2, 2], variable_names=["X1", "X2", "X3"])
    d = 8

    # Population distribution with non-uniform marginals: q1=[0.9, 0.1], q2=[0.8, 0.2], q3=[0.7, 0.3]
    q1 = np.array([0.9, 0.1])
    q2 = np.array([0.8, 0.2])
    q3 = np.array([0.7, 0.3])
    P_pop = np.kron(np.kron(q1, q2), q3)
    c = np.zeros(d)
    c[0] = 1.0  # Pr(X1=0, X2=0, X3=0) = 0.504

    from private_structural_identification.workloads import marginal_operator
    A1 = marginal_operator(domain, [(0,)])               # k=2
    A2 = marginal_operator(domain, [(0,), (1,), (2,)])   # k=6

    b1_pop = A1 @ P_pop
    b2_pop = A2 @ P_pop

    r = 0.02 if radius_override is None else radius_override

    # Oracle dual directions for Workload 1 and Workload 2
    dual1 = find_canonical_dual_directions(A1, c, domain=domain, p_ref=P_pop)
    dual2 = find_canonical_dual_directions(A2, c, domain=domain, p_ref=P_pop)

    # TA Width under fixed radius r
    u1_ta = float(np.dot(dual1.lambda_upper, b1_pop) + dual1.nu_upper + r)
    l1_ta = float(np.dot(dual1.mu_lower, b1_pop) + dual1.eta_lower - r)
    w1_ta = min(1.0, u1_ta) - max(0.0, l1_ta)

    u2_ta = float(np.dot(dual2.lambda_upper, b2_pop) + dual2.nu_upper + r)
    l2_ta = float(np.dot(dual2.mu_lower, b2_pop) + dual2.eta_lower - r)
    w2_ta = min(1.0, u2_ta) - max(0.0, l2_ta)

    # BOX Width under fixed radius r
    _, _, w1_box = evaluate_exact_box_width(A1, b1_pop, r, c, domain=domain)
    _, _, w2_box = evaluate_exact_box_width(A2, b2_pop, r, c, domain=domain)

    return {
        "domain_states": d,
        "fixed_radius": r,
        "W1_TA": w1_ta,
        "W2_TA": w2_ta,
        "W1_BOX": w1_box,
        "W2_BOX": w2_box,
        "delta_BOX_shrinkage": w1_box - w2_box,
        "delta_TA_change": w1_ta - w2_ta,
        "dual1_lambda_upper": dual1.lambda_upper.tolist(),
        "dual2_lambda_upper": dual2.lambda_upper.tolist(),
    }
