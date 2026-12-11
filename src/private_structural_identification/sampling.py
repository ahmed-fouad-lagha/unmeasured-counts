"""Population structural certification under finite-sample empirical sampling and differential privacy.

Theoretical Framework
---------------------
Let D be a finite product domain with d = |D| states.
Let P in Delta(D) be an unknown true population distribution.
A normalized linear query operator A_W in R^{k x d} defines the true population workload:
    b = A_W P

1. Finite-Sample Empirical Sampling:
   Let X_1, ..., X_n ~ iid P.
   The empirical distribution is:
       P_hat_n = (1 / n) * sum_{i=1}^n delta_{X_i}
   The empirical workload is:
       b_hat = A_W P_hat_n

   For each query coordinate j in {1, ..., k} with indicator range [0, 1],
   by Hoeffding's inequality:
       Pr[ |b_hat_j - b_j| > t ] <= 2 * exp(-2 * n * t^2)
   By union bound over all k queries:
       Pr[ exists j : |b_hat_j - b_j| > t ] <= 2 * k * exp(-2 * n * t^2) = alpha_samp
   Yielding simultaneous sampling radius:
       r_samp = sqrt( ln(2 * k / alpha_samp) / (2 * n) )
   Guaranteed distribution-free without coordinate independence:
       Pr_{X_{1:n}}[ max_j |b_hat_j - b_j| <= r_samp ] >= 1 - alpha_samp

   Alternatively, when every query is a single marginal cell, n * b_hat_j is
   Binomial(n, b_j) and exact Clopper-Pearson intervals at level alpha_samp / k
   replace the Hoeffding radius (Moon, 2026). See ``box_confidence_region``.

2. Differential Privacy Mechanism:
   For privacy budget epsilon > 0 and sample size n, the Laplace mechanism
   adds independent noise Z_j ~ Laplace(0, s) with scale s = Delta_1 / epsilon:
       b_tilde = b_hat + Z
   With simultaneous privacy radius r_priv(alpha_priv):
       Pr_Z[ max_j |b_tilde_j - b_hat_j| <= r_priv ] >= 1 - alpha_priv

3. Joint Population Uncertainty Region:
   By the triangle inequality on each coordinate j:
       |b_tilde_j - b_j| <= |b_tilde_j - b_hat_j| + |b_hat_j - b_j| <= r_priv + r_samp
   Setting alpha_samp + alpha_priv = alpha (default alpha_samp = alpha_priv = alpha / 2),
   by union bound:
       r_total = r_samp(alpha_samp) + r_priv(alpha_priv)
       Pr_{X_{1:n}, Z}[ max_j |b_tilde_j - b_j| <= r_total ] >= 1 - alpha

4. Population Structural-Coverage Theorem:
   Let C_{1-alpha}(b_tilde) = [b_tilde - r_total, b_tilde + r_total].
   Define the population identified set:
       P(b_tilde) = { p in Delta(D) : b_tilde - r_total <= A_W p <= b_tilde + r_total }
   and certified bounds:
       L_S = inf_{p in P(b_tilde)} c^T p,   U_S = sup_{p in P(b_tilde)} c^T p
   Then:
       Pr_{X_{1:n}, Z}[ S(P) in [L_S, U_S] ] >= Pr_{X_{1:n}, Z}[ A_W P in C_{1-alpha}(b_tilde) ] >= 1 - alpha.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import beta, chi2

from private_structural_identification.bounds import (
    IntervalStructuralResult,
    interval_structural_bounds,
    workload_least_squares_projection,
)
from private_structural_identification.domains import Domain
from private_structural_identification.gaussian import gaussian_simultaneous_radius
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    laplace_simultaneous_radius,
)
from private_structural_identification.uncertainty import EllipsoidWorkload, IntervalWorkload


def hoeffding_simultaneous_radius(
    num_queries: int,
    sample_size: int,
    alpha: float = 0.025,
) -> float:
    """Compute distribution-free simultaneous sampling radius via Hoeffding + union bound.

    Parameters
    ----------
    num_queries:
        Number of workload queries k >= 1.
    sample_size:
        Sample size n >= 1.
    alpha:
        Significance level alpha in (0, 1).

    Returns
    -------
    float
        r_samp = sqrt( ln(2 * k / alpha) / (2 * n) ).
    """
    if num_queries < 1:
        raise ValueError(f"num_queries must be >= 1, got {num_queries}.")
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    numerator = np.log(2.0 * float(num_queries) / float(alpha))
    return float(np.sqrt(numerator / (2.0 * float(sample_size))))


@dataclass(frozen=True)
class JointSamplingPrivacyBudget:
    """Alpha allocation and radius decomposition for sampling + privacy uncertainty.

    Attributes
    ----------
    total_alpha:
        Total nominal miscoverage level alpha in (0, 1).
    alpha_samp:
        Miscoverage allocated to finite-sample empirical estimation.
    alpha_priv:
        Miscoverage allocated to differential privacy mechanism noise.
    """

    total_alpha: float = 0.05
    alpha_samp: float = 0.025
    alpha_priv: float = 0.025

    def __post_init__(self) -> None:
        if not (0.0 < self.total_alpha < 1.0):
            raise ValueError(f"total_alpha must be in (0, 1), got {self.total_alpha}.")
        if self.alpha_samp < 0 or self.alpha_priv <= 0:
            raise ValueError(
                "alpha_samp must be nonnegative and alpha_priv strictly positive "
                "(alpha_samp = 0 only for finite-population releases)."
            )
        if self.alpha_samp + self.alpha_priv > self.total_alpha + 1e-12:
            raise ValueError(
                f"Sum of alpha_samp ({self.alpha_samp}) and alpha_priv ({self.alpha_priv}) "
                f"exceeds total_alpha ({self.total_alpha})."
            )

    @classmethod
    def equal_split(cls, total_alpha: float = 0.05) -> JointSamplingPrivacyBudget:
        """Create equal split alpha_samp = alpha_priv = total_alpha / 2."""
        half = total_alpha / 2.0
        return cls(total_alpha=total_alpha, alpha_samp=half, alpha_priv=half)

    @classmethod
    def finite_population(cls, total_alpha: float = 0.05) -> JointSamplingPrivacyBudget:
        """All of alpha to privacy noise, for releases of the whole population (b_hat = b_star)."""
        return cls(total_alpha=total_alpha, alpha_samp=0.0, alpha_priv=total_alpha)


def sample_empirical_distribution(
    P: np.ndarray,
    n: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Draw an empirical distribution P_hat_n from population PMF P with sample size n."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a positive integer, got {n}.")

    P_arr = np.asarray(P, dtype=np.float64)
    if (
        P_arr.ndim != 1
        or P_arr.size == 0
        or not np.isfinite(P_arr).all()
        or np.any(P_arr < 0)
        or not np.isclose(P_arr.sum(), 1.0, atol=1e-12, rtol=0)
    ):
        raise ValueError("P must be a nonempty finite probability vector summing to one.")

    generator = rng if rng is not None else np.random.default_rng()
    # Draw multinomial counts
    counts = generator.multinomial(n, P_arr)
    return counts.astype(np.float64) / float(n)


NoiseDistribution = Literal["laplace", "gaussian"]


def simultaneous_privacy_radius(
    scale: float,
    num_queries: int,
    alpha: float,
    noise: NoiseDistribution = "laplace",
) -> float:
    """Exact radius r with Pr[max_j |Z_j| <= r] >= 1 - alpha for k i.i.d. noise coordinates."""
    if noise == "laplace":
        return laplace_simultaneous_radius(
            scale=scale, num_queries=num_queries, alpha=alpha, method="exact_iid",
        )
    if noise == "gaussian":
        return gaussian_simultaneous_radius(scale, num_queries, alpha)
    raise ValueError(f"noise must be 'laplace' or 'gaussian', got {noise!r}.")


def box_radii(
    num_queries: int,
    sample_size: int,
    privacy_scale: float,
    alpha_samp: float = 0.025,
    alpha_priv: float = 0.025,
    noise: NoiseDistribution = "laplace",
) -> tuple[float, float]:
    """Simultaneous BOX radii (r_samp, r_priv) over k queries.

    r_samp is the Hoeffding union-bound radius at ``alpha_samp`` and r_priv the
    exact i.i.d. radius of the release noise at ``alpha_priv``; the workload box
    b_tilde +/- (r_samp + r_priv) fails with probability at most their sum.
    """
    r_samp = hoeffding_simultaneous_radius(num_queries, sample_size, alpha_samp)
    r_priv = simultaneous_privacy_radius(privacy_scale, num_queries, alpha_priv, noise)
    return r_samp, r_priv


SamplingBound = Literal["hoeffding", "clopper_pearson", "none"]


def _clopper_pearson_bounds(
    counts: np.ndarray,
    sample_size: int,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-sided exact Clopper-Pearson bounds at confidence 1 - alpha for integer counts."""
    x = counts.astype(np.float64)
    n = float(sample_size)
    with np.errstate(invalid="ignore"):
        lower = np.where(x > 0, beta.ppf(alpha / 2.0, x, n - x + 1.0), 0.0)
        upper = np.where(x < n, beta.ppf(1.0 - alpha / 2.0, x + 1.0, n - x), 1.0)
    return lower, upper


def box_bounds(
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    sampling_bound: SamplingBound = "hoeffding",
    noise: NoiseDistribution = "laplace",
) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell bounds (lower, upper) of ``box_confidence_region`` without the operator."""
    if budget is None:
        budget = JointSamplingPrivacyBudget.equal_split(0.05)
    b_tilde = np.asarray(noisy_workload, dtype=np.float64).ravel()
    k = b_tilde.size
    r_priv = simultaneous_privacy_radius(privacy_scale, k, budget.alpha_priv, noise)
    if sampling_bound != "none" and budget.alpha_samp <= 0:
        raise ValueError("A sampling bound needs alpha_samp > 0; use 'none' for a full population.")

    if sampling_bound == "hoeffding":
        r_total = hoeffding_simultaneous_radius(k, sample_size, budget.alpha_samp) + r_priv
        lower, upper = b_tilde - r_total, b_tilde + r_total
    elif sampling_bound == "none":
        lower, upper = b_tilde - r_priv, b_tilde + r_priv
    elif sampling_bound == "clopper_pearson":
        n = int(sample_size)
        # Plain floor/ceil: floating-point error can only widen the count range.
        count_low = np.clip(np.floor(n * (b_tilde - r_priv)), 0, n).astype(np.int64)
        count_high = np.clip(np.ceil(n * (b_tilde + r_priv)), 0, n).astype(np.int64)
        alpha_cell = budget.alpha_samp / k
        lower, _ = _clopper_pearson_bounds(count_low, n, alpha_cell)
        _, upper = _clopper_pearson_bounds(count_high, n, alpha_cell)
    else:
        raise ValueError(
            "sampling_bound must be 'hoeffding', 'clopper_pearson', or 'none', "
            f"got {sampling_bound!r}."
        )
    return lower, upper


def box_confidence_region(
    A: np.ndarray,
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    sampling_bound: SamplingBound = "hoeffding",
    domain: Domain | None = None,
    noise: NoiseDistribution = "laplace",
) -> IntervalWorkload:
    """Simultaneous confidence region for the population workload (BOX).

    The privacy component always uses the exact i.i.d. radius r_priv of the
    release noise (Laplace or Gaussian) at ``budget.alpha_priv``. The sampling
    component is either

    - ``"hoeffding"``: the symmetric radius r_samp at ``budget.alpha_samp``,
      giving b_tilde +/- (r_samp + r_priv); valid for any [0, 1] queries.
    - ``"clopper_pearson"``: exact binomial intervals at ``alpha_samp / k``.
      Requires each query to be a single marginal cell, so that n * b_hat_j is
      Binomial(n, b_j). On the privacy event, n * b_hat_j lies in
      [floor(n (b_tilde_j - r_priv)), ceil(n (b_tilde_j + r_priv))]; because
      Clopper-Pearson endpoints are nondecreasing in the count, evaluating them
      at the ends of that range contains b_j whenever the interval at the
      realized count does.
    - ``"none"``: the release covers the whole population, so b_hat = b_star and
      the region is b_tilde +/- r_priv; use with ``alpha_samp = 0``
      (``JointSamplingPrivacyBudget.finite_population``).

    In every case ell <= A p_star <= u holds simultaneously with probability at
    least 1 - alpha_samp - alpha_priv.
    """
    lower, upper = box_bounds(noisy_workload, sample_size, privacy_scale, budget=budget,
                              sampling_bound=sampling_bound, noise=noise)
    return IntervalWorkload(A=A, lower=lower, upper=upper, domain=domain)



def ellipsoid_confidence_region(
    A: np.ndarray,
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    alpha: float = 0.05,
    noise: NoiseDistribution = "laplace",
    domain: Domain | None = None,
) -> EllipsoidWorkload:
    """Asymptotic Gaussian ellipsoid for the population workload (strict-bounds baseline).

    Approximates b_tilde - b_star as N(0, Sigma) with the plug-in covariance
        Sigma = (A diag(p_hat) A^T - A p_hat p_hat^T A^T) / n + v I,
    where p_hat is a least-squares projection of the release onto the simplex image
    and v is the noise variance (2 s^2 for Laplace, s^2 for Gaussian), and returns
    { b : (b - b_tilde)^T Sigma^{-1} (b - b_tilde) <= chi2_{k, 1 - alpha} }, as in the
    simultaneous strict bounds used by Stanley, Patil and Kuusela (2022). Coverage is
    asymptotic and relies on the plug-in; unlike ``box_confidence_region`` this is
    not a finite-sample guarantee.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if noise not in ("laplace", "gaussian"):
        raise ValueError(f"noise must be 'laplace' or 'gaussian', got {noise!r}.")
    A_arr = np.asarray(A, dtype=np.float64)
    b_tilde = np.asarray(noisy_workload, dtype=np.float64).ravel()
    p_hat = workload_least_squares_projection(A_arr, b_tilde)
    b_hat = A_arr @ p_hat
    sampling_covariance = (A_arr @ (p_hat[:, None] * A_arr.T) - np.outer(b_hat, b_hat)) / sample_size
    variance = 2.0 * privacy_scale ** 2 if noise == "laplace" else privacy_scale ** 2
    covariance = sampling_covariance + variance * np.eye(b_tilde.size)
    covariance = (covariance + covariance.T) / 2.0
    return EllipsoidWorkload(A=A_arr, center=b_tilde, covariance=covariance,
                             threshold=float(chi2.ppf(1.0 - alpha, b_tilde.size)), domain=domain)

@dataclass(frozen=True)
class PopulationCertificationResult:
    """Full outcome of population structural certification under sampling and privacy.

    Attributes
    ----------
    structural_result:
        IntervalStructuralResult from solving exact LP over combined uncertainty region.
    empirical_workload:
        Observed sample workload b_hat = A_W P_hat_n.
    private_workload:
        Observed noisy workload b_tilde = b_hat + Z.
    true_population_workload:
        Exact population workload b = A_W P.
    r_samp:
        Sampling uncertainty radius.
    r_priv:
        Privacy uncertainty radius.
    r_total:
        Combined total uncertainty radius = r_samp + r_priv.
    sampling_covered:
        True if max_j |b_hat_j - b_j| <= r_samp.
    privacy_covered:
        True if max_j |b_tilde_j - b_hat_j| <= r_priv.
    population_workload_covered:
        True if max_j |b_tilde_j - b_j| <= r_total.
    population_structural_covered:
        True if true S(P) in [L_S, U_S].
    true_structural_value:
        Exact population functional value S(P) = c^T P.
    """

    structural_result: IntervalStructuralResult
    empirical_workload: np.ndarray
    private_workload: np.ndarray
    true_population_workload: np.ndarray
    r_samp: float
    r_priv: float
    r_total: float
    sampling_covered: bool
    privacy_covered: bool
    population_workload_covered: bool
    population_structural_covered: bool
    true_structural_value: float


def population_structural_certificate(
    A: np.ndarray,
    P: np.ndarray,
    c: np.ndarray,
    sample_size: int,
    privacy_accounting: LaplacePrivacyAccounting,
    budget: JointSamplingPrivacyBudget | None = None,
    domain: Domain | None = None,
    rng: np.random.Generator | None = None,
    tol: float = 1e-9,
) -> PopulationCertificationResult:
    """Run end-to-end population structural certification under sampling + Laplace DP.

    Parameters
    ----------
    A:
        Linear measurement operator matrix (k, d).
    P:
        True population distribution vector (d,).
    c:
        Linear functional coefficient vector (d,).
    sample_size:
        Finite dataset sample size n.
    privacy_accounting:
        LaplacePrivacyAccounting instance.
    budget:
        JointSamplingPrivacyBudget instance (defaults to equal split alpha=0.05).
    domain:
        Optional Domain object.
    rng:
        Numpy random generator.
    tol:
        LP feasibility tolerance.
    """
    if budget is None:
        budget = JointSamplingPrivacyBudget.equal_split(0.05)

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
    if privacy_accounting.sample_size != sample_size:
        raise ValueError(
            "sample_size must match privacy_accounting.sample_size so the "
            "sampling and Laplace calibrations refer to the same release."
        )
    num_queries = k

    # 1. Exact population workload and functional
    b_pop = A_arr @ P_arr
    true_s = float(np.dot(c_arr, P_arr))

    # 2. Finite sample empirical draw
    generator = rng if rng is not None else np.random.default_rng()
    P_hat = sample_empirical_distribution(P_arr, sample_size, rng=generator)
    b_hat = A_arr @ P_hat

    # 3. Privacy noise draw
    scale = privacy_accounting.scale
    noise = generator.laplace(loc=0.0, scale=scale, size=num_queries)
    b_tilde = b_hat + noise

    # 4. Radii computation
    r_samp, r_priv = box_radii(
        num_queries, sample_size, scale, budget.alpha_samp, budget.alpha_priv,
    )
    r_total = r_samp + r_priv

    # 5. Coverage flags
    samp_cov = bool(np.all(np.abs(b_hat - b_pop) <= r_samp + 1e-14))
    priv_cov = bool(np.all(np.abs(b_tilde - b_hat) <= r_priv + 1e-14))
    pop_w_cov = bool(np.all(np.abs(b_tilde - b_pop) <= r_total + 1e-14))

    # 6. Structural bounding over combined uncertainty region
    interval_workload = box_confidence_region(
        A_arr, b_tilde, sample_size, scale, budget=budget, domain=domain,
    )
    struct_res = interval_structural_bounds(interval_workload, c_arr, tol=tol)

    struct_cov = False
    if struct_res.success:
        struct_cov = bool(struct_res.lower - tol <= true_s <= struct_res.upper + tol)

    return PopulationCertificationResult(
        structural_result=struct_res,
        empirical_workload=b_hat,
        private_workload=b_tilde,
        true_population_workload=b_pop,
        r_samp=r_samp,
        r_priv=r_priv,
        r_total=r_total,
        sampling_covered=samp_cov,
        privacy_covered=priv_cov,
        population_workload_covered=pop_w_cov,
        population_structural_covered=struct_cov,
        true_structural_value=true_s,
    )
