"""Privately Adapted Target-Aware (PA-TA) structural certification.

Theoretical Foundation
----------------------
Under partial identification, target-aware dual certificates evaluated at a fixed
uniform prior p0 incur a deterministic Reference-Certificate Gap:
    G_REF = A_REF - A_ID >= 0

PA-TA privately adapts the reference distribution to the dataset:
1. Total privacy budget epsilon is split:
       epsilon_ref = rho * epsilon
       epsilon_cert = (1 - rho) * epsilon
2. Stage 1 (Private Reference):
   Release private 1-way marginals via Laplace mechanism with L1 sensitivity:
       Delta_1(1-way) = 2 * m / n  (for m variables under replacement neighboring)
   Project noisy marginals onto simplex Delta(K_j) and construct product PMF:
       p_ref_priv = q_1 (x) q_2 (x) ... (x) q_m
3. Post-Processing:
   Compute non-adaptive dual directions (lambda_priv, mu_priv) at p_ref_priv.
4. Stage 2 (Certification Release):
   Release target workload A_W with Laplace scale:
       s_cert = Delta_1(A_W) / (n * epsilon_cert)
   Certify along (lambda_priv, mu_priv) using directional concentration.

Structural Dispatch:
Public pre-data test: if c in span(A_W^T, 1), target is point-identified.
Dispatch allocates rho_eff = 0, spending epsilon_ref = 0 and epsilon_cert = epsilon.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np

from private_structural_identification.domains import Domain
from private_structural_identification.laplace import LaplacePrivacyAccounting
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    sample_empirical_distribution,
)
from private_structural_identification.target_aware import (
    DualDirectionPair,
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
)
from private_structural_identification.workloads import marginal_operator


def project_to_simplex(v: np.ndarray) -> np.ndarray:
    """Compute the exact Euclidean projection of a vector v onto the probability simplex.

    Solves: min_{w in Delta(K)} 0.5 * ||w - v||_2^2
    where Delta(K) = { w in R^K : w >= 0, sum_i w_i = 1 }.

    Algorithm: Duchi et al. (ICML 2008), Wang & Carreira-Perpinan (2013).
    Complexity: O(K log K).

    Parameters
    ----------
    v:
        Real vector of shape (K,).

    Returns
    -------
    np.ndarray
        Projected vector w in Delta(K).
    """
    v_arr = np.asarray(v, dtype=np.float64).ravel()
    n_features = len(v_arr)
    if n_features == 0:
        raise ValueError("Cannot project empty vector onto simplex.")
    if n_features == 1:
        return np.array([1.0], dtype=np.float64)

    # Sort v in descending order
    u = np.sort(v_arr)[::-1]
    cssv = np.cumsum(u)
    indices = np.arange(1, n_features + 1)
    cond = u + (1.0 - cssv) / indices > 0.0
    rho = np.nonzero(cond)[0][-1]
    theta = (1.0 - cssv[rho]) / float(rho + 1)
    w = np.maximum(v_arr + theta, 0.0)
    # Ensure numerical sum is exactly 1.0
    w_sum = np.sum(w)
    if w_sum > 0:
        w = w / w_sum
    else:
        w = np.full(n_features, 1.0 / float(n_features))
    return w


def check_point_identification_dispatch(
    A: np.ndarray,
    c: np.ndarray,
    tol: float = 1e-6,
) -> tuple[bool, float]:
    """Check whether linear functional c lies in the affine row span of A.

    Parameters
    ----------
    A:
        Workload matrix (k, d).
    c:
        Functional vector (d,).
    tol:
        Numerical tolerance for infinity norm residual.

    Returns
    -------
    tuple[bool, float]
        (is_point_identified, span_residual).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    k, d = A_arr.shape

    M = np.column_stack([A_arr.T, np.ones(d)])
    sol, residuals, rank, s = np.linalg.lstsq(M, c_arr, rcond=None)
    recon = M @ sol
    r_span = float(np.max(np.abs(recon - c_arr)))
    is_point_id = bool(r_span <= tol)
    return is_point_id, r_span


def estimate_private_1way_marginals(
    P_hat: np.ndarray,
    domain: Domain,
    sample_size: int,
    epsilon_ref: float,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Privately release 1-way marginals and project onto categorical simplices.

    Parameters
    ----------
    P_hat:
        Empirical distribution over domain states (d,).
    domain:
        Domain object.
    sample_size:
        Sample size n.
    epsilon_ref:
        Privacy budget allocated to reference stage (epsilon_ref > 0).
    rng:
        Numpy random generator.

    Returns
    -------
    list of np.ndarray
        List of projected 1-way marginal vectors [q_1, ..., q_m].
    """
    if epsilon_ref <= 0.0:
        raise ValueError(f"epsilon_ref must be > 0, got {epsilon_ref}.")
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")

    m = len(domain.cardinalities)
    # L1 sensitivity under replacement: each record affects 1 cell per variable
    # Total L1 sensitivity across m 1-way tables: Delta_1 = 2 * m / n
    delta_1_ref = 2.0 * float(m) / float(sample_size)
    scale_ref = delta_1_ref / epsilon_ref

    projected_marginals: list[np.ndarray] = []

    for var_idx in range(m):
        op_1way = marginal_operator(domain, [(var_idx,)])
        q_emp = op_1way @ P_hat  # shape (K_j,)
        noise = rng.laplace(loc=0.0, scale=scale_ref, size=len(q_emp))
        q_noisy = q_emp + noise
        q_proj = project_to_simplex(q_noisy)
        projected_marginals.append(q_proj)

    return projected_marginals


def construct_product_reference(marginal_vectors: Sequence[np.ndarray]) -> np.ndarray:
    """Construct product reference distribution via Kronecker product of 1-way marginals.

    Parameters
    ----------
    marginal_vectors:
        Sequence of 1-way marginal probability vectors.

    Returns
    -------
    np.ndarray
        Normalized joint distribution vector over domain states.
    """
    if len(marginal_vectors) == 0:
        raise ValueError("marginal_vectors cannot be empty.")

    p_prod = np.asarray(marginal_vectors[0], dtype=np.float64).ravel()
    for q in marginal_vectors[1:]:
        p_prod = np.kron(p_prod, np.asarray(q, dtype=np.float64).ravel())

    # Ensure valid probability distribution
    p_prod = np.maximum(p_prod, 0.0)
    p_sum = float(np.sum(p_prod))
    if p_sum > 0:
        p_prod = p_prod / p_sum
    else:
        p_prod = np.full(len(p_prod), 1.0 / float(len(p_prod)))
    return p_prod


@dataclass(frozen=True)
class PATAResult:
    """Result of Privately Adapted Target-Aware (PA-TA) Certification.

    Attributes
    ----------
    lower:
        Certified population lower bound.
    upper:
        Certified population upper bound.
    ambiguity:
        Certified interval width (upper - lower).
    is_covered:
        True if true structural value is in [lower, upper].
    true_structural_value:
        True population target value S(P) = c^T P.
    is_point_identified:
        True if target was structurally dispatched as point-identified.
    r_span:
        Affine span residual.
    rho_requested:
        Requested budget split ratio rho.
    rho_effective:
        Effective budget split ratio rho_eff (0 if structurally dispatched).
    epsilon_total:
        Total privacy budget epsilon.
    epsilon_ref:
        Privacy budget spent on reference estimation.
    epsilon_cert:
        Privacy budget spent on certification workload release.
    r_total_upper:
        Total directional radius for upper bound.
    r_total_lower:
        Total directional radius for lower bound.
    dual_pair:
        DualDirectionPair used for certification.
    """

    lower: float
    upper: float
    ambiguity: float
    is_covered: bool
    true_structural_value: float
    is_point_identified: bool
    r_span: float
    rho_requested: float
    rho_effective: float
    epsilon_total: float
    epsilon_ref: float
    epsilon_cert: float
    r_total_upper: float
    r_total_lower: float
    dual_pair: DualDirectionPair
    endpoint_intersection_empty: bool = False


def privately_adapted_structural_certificate(
    A: np.ndarray,
    P: np.ndarray,
    c: np.ndarray,
    domain: Domain,
    sample_size: int,
    epsilon: float,
    rho: float = 0.10,
    num_workload_scopes: int = 1,
    budget: JointSamplingPrivacyBudget | None = None,
    P_hat: np.ndarray | None = None,
    dual_pair_precomputed: DualDirectionPair | None = None,
    rng: np.random.Generator | None = None,
    tol: float = 1e-9,
    span_tol: float = 1e-6,
) -> PATAResult:
    """Execute end-to-end Privately Adapted Target-Aware (PA-TA) Certification.

    Parameters
    ----------
    A:
        Workload matrix (k, d).
    P:
        True population distribution (d,).
    c:
        Target structural functional vector (d,).
    domain:
        Domain instance.
    sample_size:
        Sample size n.
    epsilon:
        Total privacy budget epsilon > 0.
    rho:
        Budget split fraction rho in [0, 1) for reference estimation.
    num_workload_scopes:
        Number of marginal scopes in A (for sensitivity accounting).
    budget:
        Statistical significance budget (default: alpha=0.05).
    P_hat:
        Optional pre-sampled empirical distribution vector (d,).
    dual_pair_precomputed:
        Optional precomputed DualDirectionPair (e.g. for point-ID or uniform baseline).
    rng:
        Random generator instance.
    tol:
        Numerical tolerance for coverage check.
    span_tol:
        Tolerance for structural point-ID dispatch.

    Returns
    -------
    PATAResult
        Complete certification outcome.
    """
    if epsilon <= 0.0:
        raise ValueError(f"Total epsilon must be > 0, got {epsilon}.")
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"rho must be in [0, 1), got {rho}.")
    if budget is None:
        budget = JointSamplingPrivacyBudget.equal_split(0.05)

    generator = rng if rng is not None else np.random.default_rng()
    P_arr = np.asarray(P, dtype=np.float64).ravel()
    A_arr = np.asarray(A, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    if A_arr.ndim != 2 or min(A_arr.shape) == 0:
        raise ValueError("A must be a nonempty two-dimensional matrix.")
    k, d = A_arr.shape
    if P_arr.shape != (d,) or not np.isfinite(P_arr).all() or np.any(P_arr < 0):
        raise ValueError("P must be a finite nonnegative probability vector.")
    if not np.isclose(P_arr.sum(), 1.0, atol=1e-10, rtol=0):
        raise ValueError("P must sum to one.")
    if c_arr.shape != (d,) or not np.isfinite(A_arr).all() or not np.isfinite(c_arr).all():
        raise ValueError("A and c must be finite and dimensionally compatible.")
    if not isinstance(sample_size, (int, np.integer)) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer.")
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite.")
    if not isinstance(num_workload_scopes, (int, np.integer)) or num_workload_scopes < 1:
        raise ValueError("num_workload_scopes must be a positive integer.")

    true_s = float(np.dot(c_arr, P_arr))

    # Obtain empirical sample if not provided
    if P_hat is None:
        P_hat_arr = sample_empirical_distribution(P_arr, sample_size, rng=generator)
    else:
        P_hat_arr = np.asarray(P_hat, dtype=np.float64).ravel()
        if (P_hat_arr.shape != (d,) or not np.isfinite(P_hat_arr).all()
                or np.any(P_hat_arr < 0)
                or not np.isclose(P_hat_arr.sum(), 1.0, atol=1e-10, rtol=0)):
            raise ValueError("P_hat must be a probability vector on the domain.")

    # 1. Structural Dispatch Check (Public Data-Independent Step)
    is_point_id, r_span = check_point_identification_dispatch(A_arr, c_arr, tol=span_tol)

    if is_point_id:
        # Point-ID target: allocate 100% budget to certification, 0% to reference
        rho_eff = 0.0
        eps_ref = 0.0
        eps_cert = epsilon
        # Fixed exact dual directions from linear algebra
        if dual_pair_precomputed is not None:
            dual_pair = dual_pair_precomputed
        else:
            dual_pair = find_canonical_dual_directions(A=A_arr, c=c_arr, domain=domain)
    else:
        # Partially identified target
        rho_eff = rho
        eps_ref = rho * epsilon
        eps_cert = (1.0 - rho) * epsilon

        if rho_eff == 0.0:
            # Uniform reference baseline (rho = 0)
            if dual_pair_precomputed is not None:
                dual_pair = dual_pair_precomputed
            else:
                dual_pair = find_canonical_dual_directions(A=A_arr, c=c_arr, domain=domain)
        else:
            # Stage 1: Privately estimate 1-way marginals and product reference
            marginals_priv = estimate_private_1way_marginals(
                P_hat=P_hat_arr,
                domain=domain,
                sample_size=sample_size,
                epsilon_ref=eps_ref,
                rng=generator,
            )
            p_ref_priv = construct_product_reference(marginals_priv)
            dual_pair = find_canonical_dual_directions(
                A=A_arr,
                c=c_arr,
                domain=domain,
                p_ref=p_ref_priv,
            )

    # 2. Stage 2: Certification Workload Release & Directional Bound
    b_hat = A_arr @ P_hat_arr
    delta_1_cert = 2.0 * float(num_workload_scopes) / float(sample_size)
    s_cert = delta_1_cert / eps_cert
    noise_cert = generator.laplace(loc=0.0, scale=s_cert, size=k)
    b_tilde = b_hat + noise_cert

    # 3. Compute directional radii
    alpha_s = budget.alpha_samp / 2.0
    alpha_p = budget.alpha_priv / 2.0

    r_s_up = directional_sampling_radius(A_arr, dual_pair.lambda_upper, sample_size, alpha=alpha_s)
    r_p_up = directional_laplace_radius(dual_pair.lambda_upper, s_cert, alpha=alpha_p)
    r_tot_up = r_s_up + r_p_up

    r_s_low = directional_sampling_radius(A_arr, dual_pair.mu_lower, sample_size, alpha=alpha_s)
    r_p_low = directional_laplace_radius(dual_pair.mu_lower, s_cert, alpha=alpha_p)
    r_tot_low = r_s_low + r_p_low

    # 4. Evaluate bounds
    val_upper = float(np.dot(dual_pair.lambda_upper, b_tilde) + dual_pair.nu_upper + r_tot_up)
    val_lower = float(np.dot(dual_pair.mu_lower, b_tilde) + dual_pair.eta_lower - r_tot_low)

    c_min = float(np.min(c_arr))
    c_max = float(np.max(c_arr))
    upper_clipped = min(c_max, val_upper)
    lower_clipped = max(c_min, val_lower)

    endpoint_intersection_empty = lower_clipped > upper_clipped
    if endpoint_intersection_empty:
        lower_clipped, upper_clipped = c_min, c_max

    ambiguity = upper_clipped - lower_clipped
    is_covered = bool(lower_clipped - tol <= true_s <= upper_clipped + tol)

    return PATAResult(
        lower=lower_clipped,
        upper=upper_clipped,
        ambiguity=ambiguity,
        is_covered=is_covered,
        true_structural_value=true_s,
        is_point_identified=is_point_id,
        r_span=r_span,
        rho_requested=rho,
        rho_effective=rho_eff,
        epsilon_total=epsilon,
        epsilon_ref=eps_ref,
        epsilon_cert=eps_cert,
        r_total_upper=r_tot_up,
        r_total_lower=r_tot_low,
        dual_pair=dual_pair,
        endpoint_intersection_empty=endpoint_intersection_empty,
    )
