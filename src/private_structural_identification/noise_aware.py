"""Offline noise-aware selection of dual confidence certificates.

References, targets, and selection inputs must be independent of the sample and
noise used for certification. Optimizing against the observed private workload
is NOT justified by the fixed-direction coverage theorem.

The reference-radius objective follows the prior-optimized affine-interval
principle of Stanley, Patil and Kuusela (2022), with this project's finite-sample
sampling and Laplace radii. The reference-optimal-face variant isolates the
effect of tie-breaking without changing the reference identification bounds.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal

import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from private_structural_identification.domains import Domain
from private_structural_identification.gaussian import directional_gaussian_radius
from private_structural_identification.sampling import JointSamplingPrivacyBudget, NoiseDistribution
from private_structural_identification.target_aware import (
    DualDirectionPair,
    directional_laplace_radius,
    directional_sampling_radius,
)

Selection = Literal["reference_optimal", "reference_radius"]


@dataclass(frozen=True)
class NoiseAwareDirectionResult:
    dual_pair: DualDirectionPair
    selection: Selection
    radius_upper: float
    radius_lower: float
    reference_upper: float
    reference_lower: float
    reference_identified_upper: float
    reference_identified_lower: float
    upper_reference_slack: float
    lower_reference_slack: float
    max_violation_before_repair: float
    solver_statuses: tuple[str, str]
    solve_seconds: float

    @property
    def raw_reference_width(self) -> float:
        return self.reference_upper - self.reference_lower + self.radius_upper + self.radius_lower


def find_noise_aware_dual_directions(
    A: np.ndarray,
    c: np.ndarray,
    sample_size: int,
    scale_priv: float,
    p_ref: np.ndarray | None = None,
    budget: JointSamplingPrivacyBudget | None = None,
    selection: Selection = "reference_optimal",
    reference_tolerance: float = 1e-8,
    noise: NoiseDistribution = "laplace",
    allow_inaccurate: bool = False,
) -> NoiseAwareDirectionResult:
    """Select dual directions by SOCP before the certification release.

    ``reference_optimal`` minimizes the radius on each noiseless reference-
    optimal dual face. Complementary slackness with a primal LP optimum exposes
    the face as equality constraints, avoiding an ill-conditioned near-optimal
    objective inequality. ``reference_tolerance`` controls the final face check.
    For globally identified targets it preserves the exact affine representation.

    ``reference_radius`` minimizes the reference upper endpoint plus radius and
    the negative reference lower endpoint plus radius over all feasible pairs.
    This allows structural slack in exchange for smaller concentration radii.
    Neither objective promises improvement on every realized noisy release.

    The radius is the two-sided Hoeffding term plus the two-sided privacy term of
    the release noise: the Bernstein radius for ``noise="laplace"`` and the exact
    radius sigma ||v||_2 Phi^{-1}(1 - alpha_p / 2) for ``noise="gaussian"``. Both are
    second-order cone representable. With a finite-population budget (``alpha_samp = 0``)
    the sampling term is dropped, matching the finite-population certificate.

    CLARABEL is run with absolute/relative gap and feasibility tolerances 1e-8.
    Returned intercepts are recomputed outward from the structural constraints;
    the diagnostics describe these repaired certificates, not solver epigraphs.
    A non-optimal solver status or failed feasibility/face check raises an error.
    With ``allow_inaccurate=True`` a reduced-accuracy (``optimal_inaccurate``)
    status is accepted. Coverage does not depend on solver accuracy: the outward
    offset repair makes every returned pair exactly dual feasible, and the
    reference and face checks below still apply, so only optimality of the
    radius is affected. Large domains need this (the default refuses it).
    """
    started = perf_counter()
    A = np.asarray(A, dtype=float)
    c = np.asarray(c, dtype=float).ravel()
    if A.ndim != 2 or min(A.shape) == 0:
        raise ValueError("A must be a nonempty two-dimensional matrix.")
    k, m = A.shape
    if c.shape != (m,) or not np.isfinite(A).all() or not np.isfinite(c).all():
        raise ValueError("A and c must be finite and dimensionally compatible.")
    if not isinstance(sample_size, (int, np.integer)) or sample_size < 1:
        raise ValueError("sample_size must be a positive integer.")
    if not np.isfinite(scale_priv) or scale_priv <= 0:
        raise ValueError("scale_priv must be positive and finite.")
    if selection not in ("reference_optimal", "reference_radius"):
        raise ValueError("Unknown noise-aware direction selection mode.")
    if noise not in ("laplace", "gaussian"):
        raise ValueError(f"noise must be 'laplace' or 'gaussian', got {noise!r}.")
    if not np.isfinite(reference_tolerance) or reference_tolerance < 0:
        raise ValueError("reference_tolerance must be finite and nonnegative.")
    p = np.full(m, 1.0 / m) if p_ref is None else np.asarray(p_ref, dtype=float).ravel()
    if (p.shape != (m,) or not np.isfinite(p).all() or np.any(p < 0)
            or not np.isclose(p.sum(), 1.0, atol=1e-10, rtol=0)):
        raise ValueError("p_ref must be a probability vector on the domain.")
    budget = budget or JointSamplingPrivacyBudget.equal_split(0.05)
    alpha_s, alpha_p = budget.alpha_samp / 2, budget.alpha_priv / 2
    b_ref = A @ p
    target_scale = max(1.0, float(np.max(np.abs(c))))
    face_tol = reference_tolerance * target_scale
    check_tol = 2e-7 * target_scale

    if np.ptp(c) == 0:
        pair = DualDirectionPair(np.zeros(k), float(c[0]), np.zeros(k), float(c[0]), True)
        return NoiseAwareDirectionResult(
            pair, selection, 0., 0., float(c[0]), float(c[0]), float(c[0]),
            float(c[0]), 0., 0., 0., ("constant", "constant"), perf_counter() - started,
        )

    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError("Install the optimization extra: pip install -e '.[optimization]'.") from exc

    # Primal LPs independently determine the exact reference-optimal face.
    A_eq = np.vstack((A, np.ones((1, m))))
    b_eq = np.r_[b_ref, 1.]
    lo = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    up = linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    if not lo.success or not up.success:
        raise RuntimeError("Reference identification LP failed.")
    lower_ref, upper_ref = float(lo.fun), float(-up.fun)
    affine = np.column_stack((A.T, np.ones(m)))
    reconstruction = affine @ np.linalg.lstsq(affine, c, rcond=None)[0]
    identified = np.max(np.abs(reconstruction - c)) <= 1e-10 * target_scale
    # A finite-population budget (alpha_samp = 0) has no sampling term to select for.
    h = 0.0 if alpha_s == 0 else float(np.sqrt(np.log(2 / alpha_s) / (2 * sample_size)))
    gamma = float(np.log(2 / alpha_p))
    z_gauss = float(norm.isf(alpha_p / 2))

    def solve_endpoint(upper: bool):
        v, offset = cp.Variable(k), cp.Variable()
        a, t = cp.Variable(nonneg=True), cp.Variable(nonneg=True)
        g_max, g_min = cp.Variable(), cp.Variable()
        g = A.T @ v
        if noise == "laplace":
            constraints = [v <= a, -v <= a, g <= g_max, g >= g_min,
                           cp.SOC(t, cp.hstack((gamma * a, 2 * np.sqrt(gamma) * v)))]
            radius = h * (g_max - g_min) + scale_priv * (gamma * a + t)
        else:
            constraints = [g <= g_max, g >= g_min, cp.SOC(t, v)]
            radius = h * (g_max - g_min) + scale_priv * z_gauss * t
        value = b_ref @ v + offset
        exact = identified and selection == "reference_optimal"
        if exact:
            constraints.append(g + offset == c)
        elif selection == "reference_optimal":
            # Given an optimal primal distribution q, a feasible dual is optimal
            # iff q_x (g_x + offset - c_x) = 0. Expose these affine equalities
            # directly instead of imposing an almost-active objective cutoff.
            primal = up.x if upper else lo.x
            support = np.flatnonzero(primal > 1e-12)
            complement = np.flatnonzero(primal <= 1e-12)
            constraints.append(g[support] + offset == c[support])
            if complement.size:
                constraints.append(g[complement] + offset >= c[complement] if upper
                                   else g[complement] + offset <= c[complement])
        else:
            constraints.append(g + offset >= c if upper else g + offset <= c)
        if selection == "reference_optimal":
            objective = radius
        else:
            objective = radius + (value if upper else -value)
        problem = cp.Problem(cp.Minimize(objective), constraints)
        problem.solve(solver="CLARABEL", tol_gap_abs=1e-8, tol_gap_rel=1e-8,
                      tol_feas=1e-8, max_iter=300)
        accepted = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) if allow_inaccurate else (cp.OPTIMAL,)
        if problem.status not in accepted or v.value is None or offset.value is None:
            raise RuntimeError(f"Noise-aware SOCP failed: {problem.status}.")
        vector = np.asarray(v.value, dtype=float).ravel()
        if not np.isfinite(vector).all():
            raise RuntimeError("Noise-aware solver returned non-finite multipliers.")
        g_actual = A.T @ vector
        solver_offset = float(offset.value)
        violation = float(max(0., np.max(c - g_actual - solver_offset) if upper
                              else np.max(g_actual + solver_offset - c)))
        return vector, solver_offset, violation, str(problem.status)

    lam, nu, violation_up, status_up = solve_endpoint(True)
    if identified and selection == "reference_optimal":
        mu, eta, violation_low, status_low = lam.copy(), nu, violation_up, status_up
    else:
        mu, eta, violation_low, status_low = solve_endpoint(False)

    # Tight offsets for these multiplier arrays, with a documented outward guard.
    guard = 5e-11 * max(target_scale, float(np.max(np.abs(A.T @ lam))),
                       float(np.max(np.abs(A.T @ mu))))
    nu = float(np.max(c - A.T @ lam) + guard)
    eta = float(np.min(c - A.T @ mu) - guard)
    ref_up, ref_low = float(lam @ b_ref + nu), float(mu @ b_ref + eta)
    slack_up, slack_low = ref_up - upper_ref, lower_ref - ref_low
    if slack_up < -check_tol or slack_low < -check_tol:
        raise RuntimeError("Repaired directions disagree with reference identification LPs.")
    if selection == "reference_optimal" and max(slack_up, slack_low) > face_tol + check_tol:
        raise RuntimeError("Repaired directions leave the reference-optimal face tolerance.")
    exact_returned = bool(
        np.max(np.abs(A.T @ lam + nu - c)) <= check_tol
        and np.max(np.abs(A.T @ mu + eta - c)) <= check_tol
    )
    pair = DualDirectionPair(lam, nu, mu, eta, exact_returned)

    def actual_radius(v):
        privacy = (directional_laplace_radius(v, scale_priv, alpha_p) if noise == "laplace"
                   else directional_gaussian_radius(v, scale_priv, alpha_p / 2))
        sampling = 0.0 if alpha_s == 0 else directional_sampling_radius(A, v, sample_size, alpha_s)
        return sampling + privacy

    return NoiseAwareDirectionResult(
        pair, selection, actual_radius(lam), actual_radius(mu), ref_up, ref_low,
        upper_ref, lower_ref, slack_up, slack_low, max(violation_up, violation_low),
        (status_up, status_low), perf_counter() - started,
    )


def candidate_dual_directions(
    A: np.ndarray,
    c: np.ndarray,
    sample_size: int,
    scale_priv: float,
    domain: Domain,
    rng: np.random.Generator,
    num_references: int = 300,
    concentration: float = 1.0,
    budget: JointSamplingPrivacyBudget | None = None,
    noise: NoiseDistribution = "laplace",
    allow_inaccurate: bool = False,
) -> list[DualDirectionPair]:
    """Distinct FACE direction pairs over a data-independent set of references.

    The uniform reference comes first; ``num_references`` product references
    follow, with each variable's one-way marginal drawn from a symmetric
    Dirichlet(``concentration``) using ``rng``. FACE depends on the reference only
    through its noiseless optimal dual face, of which there are finitely many, so
    the distinct pairs form a short list. The list must be built before the
    certification release and from no certification data; ``intersected_endpoints``
    then certifies all of them simultaneously.
    """
    if num_references < 0:
        raise ValueError(f"num_references must be nonnegative, got {num_references}.")
    if concentration <= 0:
        raise ValueError(f"concentration must be positive, got {concentration}.")
    references = [np.full(domain.num_states, 1.0 / domain.num_states)]
    for _ in range(num_references):
        reference = np.ones(1)
        for cardinality in domain.cardinalities:
            reference = np.kron(reference, rng.dirichlet(np.full(cardinality, concentration)))
        references.append(reference)

    candidates: list[DualDirectionPair] = []
    for reference in references:
        pair = find_noise_aware_dual_directions(
            A, c, sample_size, scale_priv, reference, budget=budget,
            selection="reference_optimal", noise=noise,
            allow_inaccurate=allow_inaccurate).dual_pair
        duplicate = any(
            np.allclose(pair.lambda_upper, other.lambda_upper, rtol=0, atol=1e-9)
            and np.allclose(pair.mu_lower, other.mu_lower, rtol=0, atol=1e-9)
            and abs(pair.nu_upper - other.nu_upper) <= 1e-9
            and abs(pair.eta_lower - other.eta_lower) <= 1e-9
            for other in candidates)
        if not duplicate:
            candidates.append(pair)
    return candidates
