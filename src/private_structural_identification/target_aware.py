"""Target-aware private structural certification via dual directional concentration.

Theoretical Framework
---------------------
Let D be a finite product domain with d = |D| states.
Let P in Delta(D) be the true unknown population distribution.
The linear operator A_W in R^{k x d} defines the true population workload b = A_W P.
The target structural functional is S(P) = c^T P.

Primal structural identified set:
    P_W(b) = { p in Delta(D) : A_W p = b }

Dual LP for upper bound:
    U_S(b) = min_{lambda, nu} lambda^T b + nu   s.t.  A_W^T lambda + nu 1 >= c
Dual LP for lower bound:
    L_S(b) = max_{mu, eta} mu^T b + eta        s.t.  A_W^T mu + eta 1 <= c

Directional Sampling Concentration:
    For fixed lambda in R^k:
        R_samp(lambda) = Span(A_W^T lambda) * sqrt( ln(2 / alpha_samp) / (2 * n) )
    where Span(w) = max_x w_x - min_x w_x.

Directional Laplace Privacy Concentration:
    For fixed lambda in R^k and Z_j ~ Laplace(0, s):
        gamma = ln(2 / alpha_priv)
        R_priv(lambda) = s * gamma * ||lambda||_inf + s * sqrt( gamma^2 * ||lambda||_inf^2 + 4 * gamma * ||lambda||_2^2 )

Combined Target-Aware Certificate:
    R_total(lambda) = R_samp(lambda) + R_priv(lambda)
    U_S^{TA} = lambda^T b_tilde + nu + R_total(lambda)
    L_S^{TA} = mu^T b_tilde + eta - R_total(mu)

Tighter certificate (``directional_endpoints(..., bound="one_sided_kl")``):
    Each endpoint needs only one tail of each error source. The privacy term uses
    the one-sided Chernoff radius of the exact Laplace moment generating function,
    and the sampling term inverts Hoeffding's (1963, Theorem 1) Bernoulli-KL bound
    for the mean of the bounded values (A_W^T lambda)_{X_i}. Directions are still
    selected with the convex radius above; validity only requires them to be fixed
    before the certification release.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq, linprog, minimize_scalar
from scipy.stats import beta

from private_structural_identification.domains import Domain
from private_structural_identification.gaussian import directional_gaussian_radius
from private_structural_identification.laplace import LaplacePrivacyAccounting
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    NoiseDistribution,
    sample_empirical_distribution,
)


def directional_sampling_radius(
    A: np.ndarray,
    direction: np.ndarray,
    sample_size: int,
    alpha: float = 0.025,
) -> float:
    """Compute directional finite-sample Hoeffding concentration radius for lambda^T A_W P_hat.

    Parameters
    ----------
    A:
        Measurement matrix of shape (k, d).
    direction:
        Dual direction vector lambda of length k.
    sample_size:
        Dataset sample size n >= 1.
    alpha:
        Significance level alpha in (0, 1).

    Returns
    -------
    float
        R_samp = Span(A^T lambda) * sqrt( ln(2 / alpha) / (2 * n) ).
    """
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    A_arr = np.asarray(A, dtype=np.float64)
    lam = np.asarray(direction, dtype=np.float64).ravel()

    if A_arr.shape[0] != len(lam):
        raise ValueError(f"Dimension mismatch: A has {A_arr.shape[0]} rows, lambda has {len(lam)} entries.")

    w = A_arr.T @ lam  # shape (d,)
    span_w = float(np.max(w) - np.min(w))
    if span_w < 1e-15:
        return 0.0

    factor = np.sqrt(np.log(2.0 / alpha) / (2.0 * float(sample_size)))
    return float(span_w * factor)


def directional_laplace_radius(
    direction: np.ndarray,
    scale: float,
    alpha: float = 0.025,
) -> float:
    """Compute sub-exponential Bernstein concentration radius for sum_j lambda_j Z_j with Z_j ~ Laplace(0, scale).

    Parameters
    ----------
    direction:
        Dual direction vector lambda of length k.
    scale:
        Laplace noise scale s > 0.
    alpha:
        Significance level alpha in (0, 1).

    Returns
    -------
    float
        R_priv = s * gamma * ||lambda||_inf + s * sqrt( gamma^2 * ||lambda||_inf^2 + 4 * gamma * ||lambda||_2^2 ).
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    lam = np.asarray(direction, dtype=np.float64).ravel()
    l_inf = float(np.max(np.abs(lam)))
    l_2_sq = float(np.sum(lam ** 2))

    if l_inf < 1e-15:
        return 0.0

    gamma = float(np.log(2.0 / alpha))
    term1 = scale * gamma * l_inf
    term2 = scale * np.sqrt((gamma ** 2) * (l_inf ** 2) + 4.0 * gamma * l_2_sq)
    return float(term1 + term2)


def directional_laplace_chernoff_radius(
    direction: np.ndarray,
    scale: float,
    alpha: float,
) -> float:
    """One-sided Chernoff radius r with Pr[lambda^T Z >= r] <= alpha for Z_j ~ Laplace(0, s).

    Uses the exact moment generating function
        log E exp(t lambda^T Z) = sum_j -log(1 - s^2 lambda_j^2 t^2),  0 < t < 1 / (s ||lambda||_inf),
    so every admissible t gives the valid radius
        r(t) = ( log(1 / alpha) + sum_j -log(1 - s^2 lambda_j^2 t^2) ) / t.
    The Bernstein radius of ``directional_laplace_radius`` relaxes this bound, so the
    minimized Chernoff radius is never larger at the same one-sided level. An
    inexact minimizer only loosens the radius; the result is inflated by a relative
    1e-12 to absorb floating-point rounding. By symmetry, the same r bounds
    Pr[lambda^T Z <= -r].
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    weights = scale * np.abs(np.asarray(direction, dtype=np.float64).ravel())
    weights = weights[weights > 0.0]
    if weights.size == 0 or float(np.max(weights)) < 1e-15:
        return 0.0

    t_max = 1.0 / float(np.max(weights))
    log_inv_alpha = float(np.log(1.0 / alpha))

    def radius(u: float) -> float:
        t = u * t_max
        return (log_inv_alpha + float(np.sum(-np.log1p(-(weights * t) ** 2)))) / t

    best = minimize_scalar(radius, bounds=(1e-9, 1.0 - 1e-9), method="bounded",
                           options={"xatol": 1e-12})
    return float(radius(float(best.x))) * (1.0 + 1e-12)


def _bernoulli_kl(a: float, b: float) -> float:
    """Kullback-Leibler divergence kl(a || b) between Bernoulli(a) and Bernoulli(b)."""
    first = 0.0 if a <= 0.0 else a * np.log(a / b)
    second = 0.0 if a >= 1.0 else (1.0 - a) * np.log((1.0 - a) / (1.0 - b))
    return float(first + second)


def kl_upper_confidence_bound(
    observed_upper: float,
    low: float,
    high: float,
    sample_size: int,
    alpha: float,
) -> float:
    """Upper confidence bound for the mean of i.i.d. variables in [low, high].

    Let Y_1, ..., Y_n be i.i.d. in [low, high] with mean mu, sample mean Y_bar, and
    q(t) = (t - low) / (high - low). Hoeffding (1963, Theorem 1) gives, for s > 0,
        Pr[Y_bar <= mu - s] <= exp(-n kl(q(mu - s) || q(mu))).
    Since kl(x || q(mu)) decreases in x below q(mu), the event
    {Y_bar < mu and n kl(q(Y_bar) || q(mu)) > log(1 / alpha)} has probability at most
    alpha. Outside it mu <= K(Y_bar), where
        K(y) = sup{ m in [low, high] : m <= y  or  n kl(q(y) || q(m)) <= log(1 / alpha) }.
    K is nondecreasing, so any ``observed_upper`` >= Y_bar yields mu <= K(observed_upper)
    on the same event. The root is rounded outward.
    """
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if not high >= low:
        raise ValueError("high must be at least low.")

    y = min(max(float(observed_upper), low), high)
    if high - low < 1e-15 or y >= high:
        return float(high)
    a = (y - low) / (high - low)
    target = float(np.log(1.0 / alpha)) / sample_size
    top = 1.0 - 1e-15
    if _bernoulli_kl(a, top) <= target:
        return float(high)
    root = brentq(lambda b: _bernoulli_kl(a, b) - target, a, top, xtol=1e-14)
    root = min(top, root + 2e-14)
    return float(min(high, low + (high - low) * root))


def kl_lower_confidence_bound(
    observed_lower: float,
    low: float,
    high: float,
    sample_size: int,
    alpha: float,
) -> float:
    """Lower confidence bound for the mean; mirror image of ``kl_upper_confidence_bound``."""
    return -kl_upper_confidence_bound(-observed_lower, -high, -low, sample_size, alpha)


def binomial_upper_confidence_bound(
    observed_upper: float,
    low: float,
    high: float,
    sample_size: int,
    alpha: float,
) -> float:
    """Exact upper confidence bound for the mean of i.i.d. variables in {low, high}.

    When every Y_i takes one of the two values low < high, the count
    C = n (Y_bar - low) / (high - low) is Binomial(n, q(mu)), and the one-sided
    Clopper-Pearson bound q(mu) <= Beta^{-1}(1 - alpha; C + 1, n - C) holds with
    probability at least 1 - alpha. The bound is nondecreasing in C, and
    ``observed_upper`` >= Y_bar gives C <= n q(observed_upper); the count is taken
    as the floor of that value after an outward allowance for rounding. The exact
    binomial tail lies below its Chernoff bound, so the result never exceeds
    ``kl_upper_confidence_bound`` at the same input; the final minimum with it only
    guards against floating-point error.
    """
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if not high >= low:
        raise ValueError("high must be at least low.")
    if high - low < 1e-15:
        return float(high)
    y = min(max(float(observed_upper), low), high)
    n = int(sample_size)
    scaled = n * (y - low) / (high - low)
    count = int(min(n, np.floor(scaled * (1 + 1e-12) + 1e-9)))
    if count >= n:
        return float(high)
    q = float(beta.ppf(1.0 - alpha, count + 1, n - count))
    q = min(1.0, q + 1e-14)
    exact = low + (high - low) * q
    return float(min(high, exact, kl_upper_confidence_bound(y, low, high, n, alpha)))


def binomial_lower_confidence_bound(
    observed_lower: float,
    low: float,
    high: float,
    sample_size: int,
    alpha: float,
) -> float:
    """Mirror image of ``binomial_upper_confidence_bound``."""
    return -binomial_upper_confidence_bound(-observed_lower, -high, -low, sample_size, alpha)


@dataclass(frozen=True)
class TwoValuedSplit:
    """g(x) = B(x) + E(x) with B(x) in {low, high} and E(x) in [error_low, error_high].

    The mean of B over the sample is a scaled binomial, so the exact binomial bound
    applies to it; E only shifts the bound by its known range.
    """

    low: float
    high: float
    error_low: float
    error_high: float


# A direction counts as two-valued when its remainder is at most this fraction of
# the gap between the two values. The rule uses the direction only, never the data.
TWO_VALUED_TOLERANCE = 1e-6


def two_valued_split(values: np.ndarray) -> TwoValuedSplit | None:
    """Split g into its nearest two-valued part, or None if the remainder is too large."""
    values = np.asarray(values, dtype=np.float64)
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-15:
        return None
    nearest = np.where(values - low <= high - values, low, high)
    remainder = values - nearest
    error_low, error_high = float(remainder.min()), float(remainder.max())
    if max(-error_low, error_high) > TWO_VALUED_TOLERANCE * (high - low):
        return None
    return TwoValuedSplit(low, high, error_low, error_high)


def split_upper_confidence_bound(observed_upper: float, split: TwoValuedSplit,
                                 sample_size: int, alpha: float) -> float:
    """Upper bound for the mean of g = B + E: mean_B(sample) <= observed - error_low."""
    return split.error_high + binomial_upper_confidence_bound(
        observed_upper - split.error_low, split.low, split.high, sample_size, alpha)


def split_lower_confidence_bound(observed_lower: float, split: TwoValuedSplit,
                                 sample_size: int, alpha: float) -> float:
    """Lower bound for the mean of g = B + E: mean_B(sample) >= observed - error_high."""
    return split.error_low + binomial_lower_confidence_bound(
        observed_lower - split.error_high, split.low, split.high, sample_size, alpha)


@dataclass(frozen=True)
class DualDirectionPair:
    """Non-adaptive dual certificate directions for upper and lower structural bounds.

    Attributes
    ----------
    lambda_upper:
        Dual multiplier vector for upper bound.
    nu_upper:
        Scalar dual multiplier for upper bound normalization.
    mu_lower:
        Dual multiplier vector for lower bound.
    eta_lower:
        Scalar dual multiplier for lower bound normalization.
    is_exact_identification:
        True if A^T lambda + nu 1 == c (exact point identification).
    """

    lambda_upper: np.ndarray
    nu_upper: float
    mu_lower: np.ndarray
    eta_lower: float
    is_exact_identification: bool


DirectionalBound = Literal["two_sided_radius", "one_sided_kl", "one_sided_exact"]


_EXACT_RADIUS_CACHE: dict[tuple[bytes, float, float, int], float] = {}


def _laplace_lattice_pmf(b: float, h: float, tail: float) -> tuple[np.ndarray, int, float]:
    """Masses of h * ceil(Y / h) for Y ~ Laplace(0, b), truncated to a finite lattice.

    Returns ``(pmf, i_min, q)``: ``pmf[j]`` is the mass at h * (i_min + j); all mass
    below the lattice is moved up to its first point, and the mass q above the last
    point is reported separately (treated as +infinity by the caller). Every move
    rounds Y up, so the lattice variable dominates Y pointwise.
    """
    half_width = int(np.ceil(b * np.log(0.5 / tail) / h))
    i = np.arange(-half_width, half_width + 1)
    upper, lower = i * h, (i - 1) * h          # cell (lower, upper] maps to the point upper
    pmf = np.empty(i.size)
    pos = lower >= 0.0
    # Interval masses from the closed-form CDF, written to avoid cancellation.
    pmf[pos] = 0.5 * np.exp(-lower[pos] / b) * (-np.expm1(-h / b))
    neg = upper <= 0.0
    pmf[neg] = 0.5 * np.exp(upper[neg] / b) * (-np.expm1(-h / b))
    straddle = ~(pos | neg)
    pmf[straddle] = (1.0 - 0.5 * np.exp(-upper[straddle] / b)) - 0.5 * np.exp(lower[straddle] / b)
    pmf[0] = 0.5 * np.exp(upper[0] / b)        # all mass at or below the first point
    q = 0.5 * np.exp(-upper[-1] / b)           # mass above the last point
    return np.clip(pmf, 0.0, None), int(i[0]), float(q)


def _lattice_sum_pmf(weights: np.ndarray, h: float, tail: float):
    """Lattice pmf of sum_j h ceil(b_j Y_j / h) over the given Laplace scales b_j.

    Returns ``(pmf, offset, escape)``: ``pmf[i]`` is the mass at h (offset + i), and
    ``escape`` the total mass sent to +infinity by truncation. Equal weights share
    one transform, raised to their multiplicity (one inverse FFT in total).
    """
    from scipy.fft import next_fast_len

    values, counts = np.unique(weights, return_counts=True)
    groups = [(_laplace_lattice_pmf(float(b), h, tail), int(m)) for b, m in zip(values, counts)]
    length = 1 + sum(m * (pmf.size - 1) for (pmf, _, _), m in groups)
    size = next_fast_len(length, real=True)
    spectrum = np.ones(size // 2 + 1, dtype=np.complex128)
    offset, escape = 0, 0.0
    for (pmf, i_min, q), m in groups:
        spectrum *= np.fft.rfft(pmf, size) ** m
        offset += m * i_min
        escape += m * q
    return np.clip(np.fft.irfft(spectrum, size)[:length], 0.0, None), offset, escape


def _laplace_sum_chernoff_tail(weights: np.ndarray, t: np.ndarray, grid: int = 400) -> np.ndarray:
    """min(1, min_theta E[exp(theta S)] exp(-theta t)) for S = sum_j b_j Y_j, Y_j ~ Laplace(0, 1).

    Each theta on the grid gives a valid Chernoff bound, so the minimum over the grid
    is a valid, nonincreasing bound on Pr[S >= t] for every t.
    """
    theta_max = 1.0 / float(weights.max())
    thetas = theta_max * (1.0 - np.geomspace(1.0, 1e-6, grid))[1:]
    log_mgf = -np.sum(np.log1p(-np.square(np.outer(thetas, weights))), axis=1)
    out = np.ones(t.size)
    positive = t > 0
    tp = t[positive]
    best = np.zeros(tp.size)
    for start in range(0, tp.size, 20000):
        chunk = tp[start:start + 20000]
        best[start:start + chunk.size] = np.min(log_mgf[:, None] - np.outer(thetas, chunk), axis=0)
    out[positive] = np.exp(np.minimum(best, 0.0))
    return out


def directional_laplace_exact_radius(
    direction: np.ndarray,
    scale: float,
    alpha: float,
    resolution: int = 20000,
    max_exact_terms: int = 48,
) -> float:
    """Numerically certified one-sided radius r with Pr[lambda^T Z >= r] <= alpha, Z_j ~ Laplace(0, s).

    Each term lambda_j Z_j is a Laplace variable with scale b_j = s |lambda_j| (by
    symmetry). The ``max_exact_terms`` largest terms are rounded up to the lattice
    h Z with h = r_Chernoff / ``resolution`` (truncated mass goes to +infinity), so
    their rounded sum S'_big dominates the true S_big pointwise; its pmf is computed
    by FFT. The remaining terms S_rest are bounded by their exact-MGF Chernoff tail
    T(t) >= Pr[S_rest >= t], nonincreasing in t. Then
        Pr[S >= r] = E Pr[S_rest >= r - S_big] <= E T(r - S'_big),
    a convolution of the lattice pmf with T, evaluated for every lattice r by one
    FFT. With no remaining terms the bound is the exact lattice tail. The returned
    radius is the smallest lattice point at which the bound plus a round-off
    allowance (1e-14 per lattice point, at least 1e-12) is at most alpha, capped
    at the Chernoff radius. Rounding costs at most ``max_exact_terms`` * h.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    weights = np.sort(scale * np.abs(np.asarray(direction, dtype=np.float64).ravel()))[::-1]
    weights = np.ceil(weights[weights > 1e-15] * 1e13) / 1e13  # round up: conservative
    if weights.size == 0:
        return 0.0
    key = (weights.tobytes(), float(scale), float(alpha), int(resolution), int(max_exact_terms))
    if key in _EXACT_RADIUS_CACHE:
        return _EXACT_RADIUS_CACHE[key]

    chernoff = directional_laplace_chernoff_radius(direction, scale, alpha)
    h = chernoff / resolution
    big, rest = weights[:max_exact_terms], weights[max_exact_terms:]
    pmf, offset, escape = _lattice_sum_pmf(big, h, 1e-16 if rest.size == 0 else 1e-13)
    length = pmf.size
    if rest.size == 0:
        # bound[i] = Pr[S' >= h (offset + i)] over the finite part, plus escaped mass.
        bound = np.cumsum(pmf[::-1])[::-1] + escape
        allowance = max(1e-12, 1e-14 * length)
        first_index = offset
    else:
        from scipy.signal import fftconvolve

        # bound[i] = E T(h i - S'_big) for radii r = h i, i = 0..resolution.
        # With k = i - offset - j, T is needed for k in [-(length-1) - offset, resolution - offset].
        k_min = -(length - 1) - offset
        k = np.arange(k_min, resolution - offset + 1)
        tail_rest = _laplace_sum_chernoff_tail(rest, h * k)
        conv = fftconvolve(pmf, tail_rest)
        bound = np.clip(conv[length - 1:length - 1 + resolution + 1], 0.0, None) + escape
        allowance = max(1e-12, 1e-14 * (length + k.size))
        first_index = 0
    ok = np.nonzero(bound + allowance <= alpha)[0]
    radius = chernoff if ok.size == 0 else min(chernoff, h * (first_index + int(ok[0])))
    radius = float(max(radius, 0.0))
    _EXACT_RADIUS_CACHE[key] = radius
    return radius


def _directional_privacy_radius(
    direction: np.ndarray,
    scale: float,
    alpha: float,
    noise: NoiseDistribution,
    bound: DirectionalBound,
) -> float:
    """Privacy radius r with Pr[lambda^T Z <= -r] <= alpha for one endpoint.

    ``two_sided_radius`` keeps the original two-sided calibration at ``alpha``
    (Bernstein for Laplace, exact for Gaussian); ``one_sided_kl`` uses the
    exact-MGF Chernoff one-sided tail for Laplace and the exact tail for Gaussian;
    ``one_sided_exact`` uses the numerically certified exact tail of lambda^T Z for
    Laplace (``directional_laplace_exact_radius``) and the exact tail for Gaussian.
    """
    if noise == "laplace":
        if bound == "two_sided_radius":
            return directional_laplace_radius(direction, scale, alpha)
        if bound == "one_sided_exact":
            return directional_laplace_exact_radius(direction, scale, alpha)
        return directional_laplace_chernoff_radius(direction, scale, alpha)
    if noise == "gaussian":
        return directional_gaussian_radius(
            direction, scale, alpha / 2.0 if bound == "two_sided_radius" else alpha)
    raise ValueError(f"noise must be 'laplace' or 'gaussian', got {noise!r}.")


def directional_endpoints(
    A: np.ndarray,
    dual_pair: DualDirectionPair,
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    bound: DirectionalBound = "two_sided_radius",
    noise: NoiseDistribution = "laplace",
    finite_population: bool = False,
) -> tuple[float, float]:
    """Raw (unclipped) target-aware endpoints (L, U) from a noisy release.

    Each endpoint is allotted ``alpha_samp / 2`` for sampling and ``alpha_priv / 2``
    for privacy, so by a union bound over the two endpoints and both error sources
    the interval contains the identified interval with probability at least
    1 - alpha_samp - alpha_priv, provided the directions are fixed independently of
    the certification sample and noise.

    - ``"two_sided_radius"``: U = lambda^T b_tilde + nu + R_samp + R_priv with the
      two-sided Hoeffding radius and the two-sided privacy radius of the noise
      (Bernstein for Laplace, exact for Gaussian); the original certificate.
    - ``"one_sided_kl"``: one-sided bounds at the same levels. On the privacy event
      lambda^T Z >= -r, with r the one-sided privacy radius (exact-MGF Chernoff for
      Laplace, exact for Gaussian), lambda^T b_hat <= lambda^T b_tilde + r, and the
      KL bound for the mean lambda^T b_star of the i.i.d. values (A^T lambda)_{X_i}
      in [min A^T lambda, max A^T lambda] gives U = nu + K(lambda^T b_tilde + r).
      The lower endpoint is symmetric.
    - ``"one_sided_exact"``: as ``"one_sided_kl"``, with the Laplace privacy radius
      taken from the numerically certified exact tail of lambda^T Z instead of the
      Chernoff bound (Gaussian is unchanged: its tail is already exact), and, for a
      direction whose A^T lambda takes two values, the exact binomial sampling
      bound instead of the KL bound.

    With ``finite_population=True`` the release covers the whole population, so
    lambda^T b_hat = lambda^T b_star and only the privacy term remains:
    U = nu + min(lambda^T b_tilde + r, max A^T lambda). Use a budget with
    ``alpha_samp = 0`` (``JointSamplingPrivacyBudget.finite_population``).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    lam, mu = dual_pair.lambda_upper, dual_pair.mu_lower
    g_up, g_low = A_arr.T @ lam, A_arr.T @ mu
    return endpoints_from_ranges(
        dual_pair, (float(g_up.min()), float(g_up.max())),
        (float(g_low.min()), float(g_low.max())), noisy_workload, sample_size,
        privacy_scale, budget=budget, bound=bound, noise=noise,
        finite_population=finite_population,
        two_valued=(two_valued_split(g_up), two_valued_split(g_low)))


def endpoints_from_ranges(
    dual_pair: DualDirectionPair,
    range_upper: tuple[float, float],
    range_lower: tuple[float, float],
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    bound: DirectionalBound = "two_sided_radius",
    noise: NoiseDistribution = "laplace",
    finite_population: bool = False,
    two_valued: tuple[TwoValuedSplit | None, TwoValuedSplit | None] = (None, None),
) -> tuple[float, float]:
    """``directional_endpoints`` given the ranges of g = A^T lambda and A^T mu.

    ``two_valued`` gives, per direction, a split g = B + E with B two-valued and E
    in a known range (``TwoValuedSplit``); with ``bound="one_sided_exact"`` the
    sampling term is then the exact binomial (one-sided Clopper-Pearson) bound on
    B, shifted by the range of E, instead of the KL bound. A split must hold for
    every x; None is always safe.

    The certificate touches the domain only through (min_x g(x), max_x g(x)) for
    each direction, so callers that cannot form A (see ``factored``) pass these
    ranges directly. Upper bounds on the true ranges keep the certificate valid.
    """
    if budget is None:
        budget = (JointSamplingPrivacyBudget.finite_population(0.05) if finite_population
                  else JointSamplingPrivacyBudget.equal_split(0.05))
    if not finite_population and budget.alpha_samp <= 0:
        raise ValueError("A sampled release needs alpha_samp > 0; set finite_population=True.")
    if bound not in ("two_sided_radius", "one_sided_kl", "one_sided_exact"):
        raise ValueError(
            f"bound must be 'two_sided_radius', 'one_sided_kl' or 'one_sided_exact', got {bound!r}."
        )
    if sample_size < 1:
        raise ValueError(f"sample_size must be >= 1, got {sample_size}.")
    b_tilde = np.asarray(noisy_workload, dtype=np.float64).ravel()
    lam, mu = dual_pair.lambda_upper, dual_pair.mu_lower
    (up_min, up_max), (low_min, low_max) = range_upper, range_lower
    alpha_s, alpha_p = budget.alpha_samp / 2.0, budget.alpha_priv / 2.0
    r_priv_up = _directional_privacy_radius(lam, privacy_scale, alpha_p, noise, bound)
    r_priv_low = _directional_privacy_radius(mu, privacy_scale, alpha_p, noise, bound)

    if finite_population:
        upper = dual_pair.nu_upper + min(float(lam @ b_tilde) + r_priv_up, up_max)
        lower = dual_pair.eta_lower + max(float(mu @ b_tilde) - r_priv_low, low_min)
    elif bound == "two_sided_radius":
        if not (0.0 < alpha_s < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha_s}.")
        factor = np.sqrt(np.log(2.0 / alpha_s) / (2.0 * float(sample_size)))

        def hoeffding(span: float) -> float:
            return 0.0 if span < 1e-15 else float(span * factor)

        upper = float(lam @ b_tilde + dual_pair.nu_upper
                      + (hoeffding(up_max - up_min) + r_priv_up))
        lower = float(mu @ b_tilde + dual_pair.eta_lower
                      - (hoeffding(low_max - low_min) + r_priv_low))
    else:
        exact = bound == "one_sided_exact"
        observed_up = float(lam @ b_tilde) + r_priv_up
        observed_low = float(mu @ b_tilde) - r_priv_low
        split_up, split_low = two_valued if exact else (None, None)
        upper = dual_pair.nu_upper + (
            split_upper_confidence_bound(observed_up, split_up, sample_size, alpha_s)
            if split_up is not None else
            kl_upper_confidence_bound(observed_up, up_min, up_max, sample_size, alpha_s))
        lower = dual_pair.eta_lower + (
            split_lower_confidence_bound(observed_low, split_low, sample_size, alpha_s)
            if split_low is not None else
            kl_lower_confidence_bound(observed_low, low_min, low_max, sample_size, alpha_s))
    return float(lower), float(upper)


def intersected_endpoints(
    A: np.ndarray,
    dual_pairs: Sequence[DualDirectionPair],
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    bound: DirectionalBound = "one_sided_kl",
    noise: NoiseDistribution = "laplace",
    finite_population: bool = False,
) -> tuple[float, float]:
    """Raw endpoints (max_i L_i, min_i U_i) over K candidate direction pairs.

    Each candidate is certified by ``directional_endpoints`` with the budget divided
    by K. A union bound over the K candidates, both endpoints, and both error
    sources shows that, with probability at least 1 - alpha_samp - alpha_priv,
    every candidate interval contains the identified interval simultaneously, and
    hence so does their intersection. The candidates must be fixed before the
    certification release (see ``candidate_dual_directions``); the intersection
    itself may use the release.
    """
    if budget is None:
        budget = (JointSamplingPrivacyBudget.finite_population(0.05) if finite_population
                  else JointSamplingPrivacyBudget.equal_split(0.05))
    if len(dual_pairs) == 0:
        raise ValueError("dual_pairs must contain at least one candidate.")
    k = len(dual_pairs)
    share = JointSamplingPrivacyBudget(
        total_alpha=budget.total_alpha / k,
        alpha_samp=budget.alpha_samp / k,
        alpha_priv=budget.alpha_priv / k,
    )
    endpoints = [directional_endpoints(A, pair, noisy_workload, sample_size, privacy_scale,
                                       budget=share, bound=bound, noise=noise,
                                       finite_population=finite_population)
                 for pair in dual_pairs]
    return max(low for low, _ in endpoints), min(up for _, up in endpoints)


def find_canonical_dual_directions(
    A: np.ndarray,
    c: np.ndarray,
    domain: Domain | None = None,
    p_ref: np.ndarray | None = None,
    regularization: float = 1e-6,
) -> DualDirectionPair:
    """Find deterministic, non-adaptive dual directions by solving the dual LP on a fixed reference center.

    Solves for upper bound:
        min_{lambda, nu} lambda^T (A p_ref) + nu
        s.t.  A^T lambda + nu 1 >= c

    Solves for lower bound:
        max_{mu, eta} mu^T (A p_ref) + eta
        s.t.  A^T mu + eta 1 <= c

    Because p_ref is a fixed deterministic distribution (default: uniform distribution),
    the resulting dual directions are strictly non-adaptive and data-independent.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    if A_arr.ndim != 2 or min(A_arr.shape) == 0:
        raise ValueError("A must be a nonempty two-dimensional matrix.")
    k, d = A_arr.shape

    if len(c_arr) != d:
        raise ValueError(f"Functional dimension {len(c_arr)} does not match domain dimension {d}.")
    if not np.isfinite(A_arr).all() or not np.isfinite(c_arr).all():
        raise ValueError("A and c must contain only finite values.")

    if p_ref is None:
        p_ref = np.full(d, 1.0 / float(d), dtype=np.float64)
    else:
        p_ref = np.asarray(p_ref, dtype=np.float64).ravel()
    if (p_ref.shape != (d,) or not np.isfinite(p_ref).all()
            or np.any(p_ref < 0)
            or not np.isclose(p_ref.sum(), 1.0, atol=1e-10, rtol=0)):
        raise ValueError("p_ref must be a probability vector on the domain.")

    b_ref = A_arr @ p_ref

    # Check for exact affine row span first: A^T lambda + nu 1 = c
    # Augmented matrix: [A^T, 1] [lambda; nu] = c
    M = np.column_stack([A_arr.T, np.ones(d)])
    sol, _residuals, _rank, _s = np.linalg.lstsq(M, c_arr, rcond=None)
    recon = M @ sol
    is_exact = bool(np.allclose(recon, c_arr, atol=1e-8))

    if is_exact:
        lam_exact = sol[:k]
        nu_exact = float(sol[k])
        return DualDirectionPair(
            lambda_upper=lam_exact,
            nu_upper=nu_exact,
            mu_lower=lam_exact.copy(),
            eta_lower=nu_exact,
            is_exact_identification=True,
        )

    # Upper bound dual LP:
    # Variables: y = [lambda; nu] of dimension k + 1
    # Minimize: [b_ref; 1]^T y
    # Subject to: - [A^T, 1] y <= -c
    c_dual_upper = np.concatenate([b_ref, [1.0]])
    A_ub_upper = -M
    b_ub_upper = -c_arr

    res_upper = linprog(
        c=c_dual_upper,
        A_ub=A_ub_upper,
        b_ub=b_ub_upper,
        bounds=[(None, None)] * (k + 1),
        method="highs",
    )

    if not res_upper.success:
        raise RuntimeError(f"Failed to find canonical upper dual direction: {res_upper.message}")

    lam_upper = res_upper.x[:k]
    nu_upper = float(res_upper.x[k])

    # Lower bound dual LP:
    # Maximize: [b_ref; 1]^T [mu; eta] => Minimize: - [b_ref; 1]^T [mu; eta]
    # Subject to: [A^T, 1] [mu; eta] <= c
    c_dual_lower = -c_dual_upper
    A_ub_lower = M
    b_ub_lower = c_arr

    res_lower = linprog(
        c=c_dual_lower,
        A_ub=A_ub_lower,
        b_ub=b_ub_lower,
        bounds=[(None, None)] * (k + 1),
        method="highs",
    )

    if not res_lower.success:
        raise RuntimeError(f"Failed to find canonical lower dual direction: {res_lower.message}")

    mu_lower = res_lower.x[:k]
    eta_lower = float(res_lower.x[k])

    return DualDirectionPair(
        lambda_upper=lam_upper,
        nu_upper=nu_upper,
        mu_lower=mu_lower,
        eta_lower=eta_lower,
        is_exact_identification=False,
    )


@dataclass(frozen=True)
class TargetAwareCertificationResult:
    """Full outcome of target-aware structural certification.

    Attributes
    ----------
    lower:
        Certified population lower bound L_S^{TA}.
    upper:
        Certified population upper bound U_S^{TA}.
    ambiguity:
        Target-aware certificate width U_S^{TA} - L_S^{TA}.
    r_samp_upper:
        Directional sampling radius for upper direction.
    r_priv_upper:
        Directional privacy radius for upper direction.
    r_total_upper:
        Total directional radius for upper direction.
    r_samp_lower:
        Directional sampling radius for lower direction.
    r_priv_lower:
        Directional privacy radius for lower direction.
    r_total_lower:
        Total directional radius for lower direction.
    dual_pair:
        DualDirectionPair used for directional certification.
    is_covered:
        True if true population functional value S(P) in [L_S^{TA}, U_S^{TA}].
    true_structural_value:
        True population functional value S(P) = c^T P.
    """

    lower: float
    upper: float
    ambiguity: float
    r_samp_upper: float
    r_priv_upper: float
    r_total_upper: float
    r_samp_lower: float
    r_priv_lower: float
    r_total_lower: float
    dual_pair: DualDirectionPair
    is_covered: bool
    true_structural_value: float
    endpoint_intersection_empty: bool = False


def _validate_dual_pair(
    dual_pair: DualDirectionPair,
    A: np.ndarray,
    c: np.ndarray,
    tol: float,
) -> None:
    """Validate the feasibility assumptions required by directional coverage."""
    if not isinstance(dual_pair, DualDirectionPair):
        raise TypeError(
            "dual_pair must be a DualDirectionPair with feasible upper and lower certificates."
        )

    k, _ = A.shape
    upper = np.asarray(dual_pair.lambda_upper, dtype=np.float64)
    lower = np.asarray(dual_pair.mu_lower, dtype=np.float64)
    if (
        upper.shape != (k,)
        or lower.shape != (k,)
        or not np.isfinite(upper).all()
        or not np.isfinite(lower).all()
        or not np.isfinite(dual_pair.nu_upper)
        or not np.isfinite(dual_pair.eta_lower)
    ):
        raise ValueError("Dual directions and offsets must be finite with one multiplier per query.")

    upper_slack = A.T @ upper + dual_pair.nu_upper - c
    lower_slack = c - (A.T @ lower + dual_pair.eta_lower)
    if np.min(upper_slack) < -tol or np.min(lower_slack) < -tol:
        raise ValueError(
            "dual_pair is not dual feasible for the supplied A and c within the requested tolerance."
        )


def target_aware_structural_certificate(
    A: np.ndarray,
    P: np.ndarray,
    c: np.ndarray,
    sample_size: int,
    privacy_accounting: LaplacePrivacyAccounting,
    budget: JointSamplingPrivacyBudget | None = None,
    dual_pair: DualDirectionPair | None = None,
    domain: Domain | None = None,
    rng: np.random.Generator | None = None,
    tol: float = 1e-9,
) -> TargetAwareCertificationResult:
    """Compute rigorously valid target-aware structural certificate for S(P) = c^T P.

    Parameters
    ----------
    A:
        Linear measurement matrix of shape (k, d).
    P:
        True population distribution vector (d,).
    c:
        Linear functional coefficient vector (d,).
    sample_size:
        Dataset sample size n.
    privacy_accounting:
        LaplacePrivacyAccounting instance.
    budget:
        JointSamplingPrivacyBudget (default: equal split alpha=0.05).
    dual_pair:
        Optional pre-computed deterministic DualDirectionPair.
    domain:
        Optional Domain object.
    rng:
        Numpy random generator.
    tol:
        Numerical tolerance.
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

    true_s = float(np.dot(c_arr, P_arr))

    # 1. Obtain non-adaptive dual directions
    if dual_pair is None:
        dual_pair = find_canonical_dual_directions(A=A_arr, c=c_arr, domain=domain)
    _validate_dual_pair(dual_pair, A_arr, c_arr, tol)

    # 2. Draw sample and private release
    generator = rng if rng is not None else np.random.default_rng()
    P_hat = sample_empirical_distribution(P_arr, sample_size, rng=generator)
    b_hat = A_arr @ P_hat

    noise = generator.laplace(loc=0.0, scale=privacy_accounting.scale, size=k)
    b_tilde = b_hat + noise

    # 3. Compute directional radii for upper direction lambda
    # Allocate alpha/2 to upper bound (or equal split)
    alpha_s = budget.alpha_samp / 2.0
    alpha_p = budget.alpha_priv / 2.0

    r_s_up = directional_sampling_radius(A_arr, dual_pair.lambda_upper, sample_size, alpha=alpha_s)
    r_p_up = directional_laplace_radius(dual_pair.lambda_upper, privacy_accounting.scale, alpha=alpha_p)
    r_tot_up = r_s_up + r_p_up

    # 4. Compute directional radii for lower direction mu
    r_s_low = directional_sampling_radius(A_arr, dual_pair.mu_lower, sample_size, alpha=alpha_s)
    r_p_low = directional_laplace_radius(dual_pair.mu_lower, privacy_accounting.scale, alpha=alpha_p)
    r_tot_low = r_s_low + r_p_low

    # 5. Evaluate target-aware bounds
    # Upper bound: lambda^T b_tilde + nu + r_tot_up
    # Lower bound: mu^T b_tilde + eta - r_tot_low
    val_upper = float(np.dot(dual_pair.lambda_upper, b_tilde) + dual_pair.nu_upper + r_tot_up)
    val_lower = float(np.dot(dual_pair.mu_lower, b_tilde) + dual_pair.eta_lower - r_tot_low)

    # Clip to theoretical functional bounds on simplex [min_x c_x, max_x c_x]
    c_min = float(np.min(c_arr))
    c_max = float(np.max(c_arr))
    upper_clipped = min(c_max, val_upper)
    lower_clipped = max(c_min, val_lower)

    # An empty intersection signals that the two one-sided certificates do not
    # yield an ordered interval for this release. Preserve coverage by using
    # the known range of the target rather than inventing a point estimate.
    endpoint_intersection_empty = lower_clipped > upper_clipped
    if endpoint_intersection_empty:
        lower_clipped, upper_clipped = c_min, c_max

    ambiguity = upper_clipped - lower_clipped
    is_covered = bool(lower_clipped - tol <= true_s <= upper_clipped + tol)

    return TargetAwareCertificationResult(
        lower=lower_clipped,
        upper=upper_clipped,
        ambiguity=ambiguity,
        r_samp_upper=r_s_up,
        r_priv_upper=r_p_up,
        r_total_upper=r_tot_up,
        r_samp_lower=r_s_low,
        r_priv_lower=r_p_low,
        r_total_lower=r_tot_low,
        dual_pair=dual_pair,
        is_covered=is_covered,
        true_structural_value=true_s,
        endpoint_intersection_empty=endpoint_intersection_empty,
    )
