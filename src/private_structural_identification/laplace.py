"""Laplace differential privacy mechanisms, simultaneous uncertainty regions, and structural certification.

Theoretical Foundation
----------------------
Let D be a finite product domain with d = |D| states.
Let p* in Delta(D) be a fixed underlying data-generating distribution.
For sample size n, a normalized linear workload operator A_W in R^{k x d} evaluates to:
    b* = A_W p*

Under the replacement (swap) neighboring relation, changing one individual's record
alters the empirical histogram by at most 1 count in one state and -1 in another.
For a collection of M marginal query scopes, each individual participates in each
marginal table exactly once. Thus, the L1 sensitivity of count marginals is:
    Delta_1(counts) = 2 * M
For normalized frequency marginals (dividing by sample size n):
    Delta_1(freq) = 2 * M / n

Under the add/remove neighboring relation:
    Delta_1(freq) = M / n

For privacy budget epsilon > 0, the Laplace mechanism adds independent noise:
    Z_j ~ Laplace(0, s) where s = Delta_1 / epsilon
yielding released measurements:
    b_tilde = b* + Z

Simultaneous Confidence Region
------------------------------
For k independent Laplace(0, s) noise components and significance level alpha in (0, 1):
1. Bonferroni Region:
   r_bonf = s * ln(k / alpha)
   Guarantees Pr[ forall j: |Z_j| <= r_bonf ] >= 1 - alpha.

2. Exact IID Region (for equal scales s):
   Pr[ forall j: |Z_j| <= r ] = (1 - exp(-r / s))^k = 1 - alpha
   r_exact = -s * ln(1 - (1 - alpha)^{1/k})
   Guarantees Pr[ forall j: |Z_j| <= r_exact ] = 1 - alpha.

Coverage Propagation Theorem
----------------------------
Theorem (Simultaneous Workload to Structural Coverage):
Let C_{1-alpha}(b_tilde) = [b_tilde - r, b_tilde + r] be a simultaneous (1-alpha)
uncertainty region satisfying:
    Pr[ b* in C_{1-alpha}(b_tilde) ] >= 1 - alpha

Define the privacy-certified identified set:
    P_{W,alpha}^{priv}(b_tilde) = { p in Delta(D) : b_tilde - r <= A_W p <= b_tilde + r }

and the structural bounds:
    L_{S,alpha}^{priv} = inf_{p in P_{W,alpha}^{priv}(b_tilde)} c^T p
    U_{S,alpha}^{priv} = sup_{p in P_{W,alpha}^{priv}(b_tilde)} c^T p

Then:
    Pr[ S(p*) in [L_{S,alpha}^{priv}, U_{S,alpha}^{priv}] ] >= 1 - alpha.

Proof:
Whenever b* in C_{1-alpha}(b_tilde), p* is feasible in P_{W,alpha}^{priv}(b_tilde)
because p* in Delta(D) and A_W p* = b* in C_{1-alpha}(b_tilde).
Since p* in P_{W,alpha}^{priv}(b_tilde), by definition of infimum and supremum:
    L_{S,alpha}^{priv} <= c^T p* = S(p*) <= U_{S,alpha}^{priv}.
Hence the event { b* in C_{1-alpha}(b_tilde) } is a subset of { S(p*) in [L, U] }.
Taking probabilities yields the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import numpy as np

from private_structural_identification.domains import Domain
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.bounds import (
    IntervalStructuralResult,
    interval_structural_bounds,
)


@dataclass(frozen=True)
class LaplacePrivacyAccounting:
    """Explicit differential privacy accounting and sensitivity calculation.

    Attributes
    ----------
    epsilon:
        Total privacy budget epsilon > 0.
    sample_size:
        Dataset sample size n >= 1.
    num_scopes:
        Number of distinct marginal query scopes M >= 1.
    neighbor_definition:
        Neighboring relation: 'replacement' (swap) or 'add_remove'.
    """

    epsilon: float
    sample_size: int
    num_scopes: int
    neighbor_definition: Literal["replacement", "add_remove"] = "replacement"

    def __post_init__(self) -> None:
        if self.epsilon <= 0:
            raise ValueError(f"Epsilon must be positive, got {self.epsilon}.")
        if self.sample_size < 1:
            raise ValueError(f"Sample size n must be >= 1, got {self.sample_size}.")
        if self.num_scopes < 1:
            raise ValueError(f"Number of scopes must be >= 1, got {self.num_scopes}.")
        if self.neighbor_definition not in ("replacement", "add_remove"):
            raise ValueError(
                f"Unknown neighbor definition '{self.neighbor_definition}', expected 'replacement' or 'add_remove'."
            )

    @property
    def l1_sensitivity(self) -> float:
        """Total L1 sensitivity of normalized frequency workload."""
        if self.neighbor_definition == "replacement":
            # Changing 1 record changes 1 positive and 1 negative count per marginal table
            return (2.0 * self.num_scopes) / float(self.sample_size)
        else:
            # Adding or removing 1 record changes at most 1 count per marginal table
            return float(self.num_scopes) / float(self.sample_size)

    @property
    def scale(self) -> float:
        """Laplace mechanism scale parameter s = Delta_1 / epsilon."""
        return self.l1_sensitivity / self.epsilon


def laplace_simultaneous_radius(
    scale: float,
    num_queries: int,
    alpha: float = 0.05,
    method: Literal["bonferroni", "exact_iid"] = "exact_iid",
) -> float:
    """Calculate the simultaneous uncertainty radius r for k independent Laplace(0, scale) variables.

    Parameters
    ----------
    scale:
        Laplace scale parameter s > 0.
    num_queries:
        Number of queries k >= 1.
    alpha:
        Significance level alpha in (0, 1).
    method:
        'exact_iid' solves (1 - exp(-r/s))^k = 1 - alpha.
        'bonferroni' uses r = s * ln(k / alpha).

    Returns
    -------
    float
        Simultaneous radius r > 0 such that Pr[ max_j |Z_j| <= r ] >= 1 - alpha.
    """
    if scale <= 0:
        raise ValueError(f"Scale must be positive, got {scale}.")
    if num_queries < 1:
        raise ValueError(f"num_queries must be >= 1, got {num_queries}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")

    if method == "bonferroni":
        alpha_j = alpha / float(num_queries)
        return float(scale * np.log(1.0 / alpha_j))
    elif method == "exact_iid":
        # (1 - exp(-r/s))^k = 1 - alpha => exp(-r/s) = 1 - (1 - alpha)^{1/k}
        # r = -s * ln(1 - (1 - alpha)^{1/k})
        prob_inside_per_coord = (1.0 - alpha) ** (1.0 / float(num_queries))
        tail_prob_per_coord = 1.0 - prob_inside_per_coord
        return float(-scale * np.log(tail_prob_per_coord))
    else:
        raise ValueError(f"Unknown method '{method}', expected 'bonferroni' or 'exact_iid'.")


@dataclass(frozen=True)
class LaplaceWorkloadRelease:
    """Represents a single private Laplace release of a workload vector.

    Attributes
    ----------
    noisy_workload:
        Observed noisy measurements b_tilde = b* + Z.
    true_workload:
        Underlying exact workload answer b* = A_W p*.
    noise:
        Realized Laplace noise vector Z.
    scale:
        Noise scale parameter s.
    radius:
        Simultaneous uncertainty radius r.
    alpha:
        Significance level alpha.
    accounting:
        LaplacePrivacyAccounting instance documenting privacy guarantees.
    workload_covered:
        True if all coordinates of b* satisfy b_tilde_j - r <= b*_j <= b_tilde_j + r.
    """

    noisy_workload: np.ndarray
    true_workload: np.ndarray
    noise: np.ndarray
    scale: float
    radius: float
    alpha: float
    accounting: LaplacePrivacyAccounting
    workload_covered: bool

    @property
    def lower_bounds(self) -> np.ndarray:
        return self.noisy_workload - self.radius

    @property
    def upper_bounds(self) -> np.ndarray:
        return self.noisy_workload + self.radius


class LaplaceWorkloadMechanism:
    """Laplace mechanism for privatizing query workloads and constructing certified uncertainty regions."""

    def __init__(
        self,
        A: np.ndarray,
        accounting: LaplacePrivacyAccounting,
        alpha: float = 0.05,
        radius_method: Literal["bonferroni", "exact_iid"] = "exact_iid",
        domain: Domain | None = None,
    ) -> None:
        self._A = np.asarray(A, dtype=np.float64)
        if self._A.ndim != 2:
            raise ValueError(f"Matrix A must be 2D, got shape {self._A.shape}.")

        self._accounting = accounting
        self._alpha = alpha
        self._radius_method = radius_method
        self._domain = domain

        self._scale = accounting.scale
        self._radius = laplace_simultaneous_radius(
            scale=self._scale,
            num_queries=self._A.shape[0],
            alpha=self._alpha,
            method=self._radius_method,
        )

    @property
    def A(self) -> np.ndarray:
        return self._A

    @property
    def accounting(self) -> LaplacePrivacyAccounting:
        return self._accounting

    @property
    def scale(self) -> float:
        return self._scale

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def alpha(self) -> float:
        return self._alpha

    @property
    def domain(self) -> Domain | None:
        return self._domain

    def release(
        self,
        b_star: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> LaplaceWorkloadRelease:
        """Privatize true workload vector b* and compute simultaneous uncertainty region."""
        b_arr = np.asarray(b_star, dtype=np.float64).ravel()
        if b_arr.shape[0] != self._A.shape[0]:
            raise ValueError(
                f"True workload dimension {b_arr.shape[0]} does not match matrix rows {self._A.shape[0]}."
            )

        generator = rng if rng is not None else np.random.default_rng()
        noise = generator.laplace(loc=0.0, scale=self._scale, size=b_arr.shape)
        noisy_b = b_arr + noise

        # Check simultaneous coverage: forall j, |noisy_b[j] - b_arr[j]| <= radius
        workload_covered = bool(np.all(np.abs(noise) <= self._radius + 1e-14))

        return LaplaceWorkloadRelease(
            noisy_workload=noisy_b,
            true_workload=b_arr,
            noise=noise,
            scale=self._scale,
            radius=self._radius,
            alpha=self._alpha,
            accounting=self._accounting,
            workload_covered=workload_covered,
        )

    def to_interval_workload(self, release: LaplaceWorkloadRelease) -> IntervalWorkload:
        """Convert a private Laplace release into an IntervalWorkload."""
        return IntervalWorkload(
            A=self._A,
            lower=release.lower_bounds,
            upper=release.upper_bounds,
            domain=self._domain,
        )


@dataclass(frozen=True)
class LaplaceCertificationResult:
    """Full result of Laplace-private structural certification.

    Attributes
    ----------
    structural_result:
        IntervalStructuralResult from solving exact LP.
    release:
        LaplaceWorkloadRelease containing noise realization and uncertainty region.
    true_functional_value:
        True value S(p*) if provided.
    structural_covered:
        True if S(p*) in [L_{S,alpha}^{priv}, U_{S,alpha}^{priv}].
    """

    structural_result: IntervalStructuralResult
    release: LaplaceWorkloadRelease
    true_functional_value: float | None = None
    structural_covered: bool | None = None


def laplace_structural_certificate(
    mechanism: LaplaceWorkloadMechanism,
    b_star: np.ndarray,
    c: np.ndarray,
    p_star: np.ndarray | None = None,
    rng: np.random.Generator | None = None,
    tol: float = 1e-9,
) -> LaplaceCertificationResult:
    """Run end-to-end Laplace privatization, uncertainty region construction, and structural LP certification."""
    release = mechanism.release(b_star, rng=rng)
    interval_workload = mechanism.to_interval_workload(release)
    struct_res = interval_structural_bounds(interval_workload, c, tol=tol)

    true_s: float | None = None
    covered: bool | None = None
    if p_star is not None:
        true_s = float(np.dot(c, p_star))
        if struct_res.success:
            covered = bool(
                struct_res.lower - tol <= true_s <= struct_res.upper + tol
            )
        else:
            covered = False

    return LaplaceCertificationResult(
        structural_result=struct_res,
        release=release,
        true_functional_value=true_s,
        structural_covered=covered,
    )
