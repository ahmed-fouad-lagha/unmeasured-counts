"""Gaussian mechanism under zero-concentrated differential privacy (zCDP).

Theoretical Foundation
----------------------
Under the replacement neighboring relation, changing one record moves one count
up and one count down in each of the M marginal tables. For normalized
frequencies the workload therefore changes in 2M coordinates by 1/n each, so
    Delta_2 = sqrt(2 M) / n.

The Gaussian mechanism releases b_tilde = b_hat + Z with Z_j ~ N(0, sigma^2)
i.i.d. and satisfies rho-zCDP for rho = Delta_2^2 / (2 sigma^2) (Bun and
Steinke, 2016), i.e.
    sigma = Delta_2 / sqrt(2 rho) = sqrt(M / rho) / n.
rho-zCDP implies (rho + 2 sqrt(rho log(1 / delta)), delta)-DP for every delta in
(0, 1). Pure epsilon-DP implies (epsilon^2 / 2)-zCDP, but not conversely, so a
Gaussian release at rho = epsilon^2 / 2 is a weaker guarantee than a Laplace
release at epsilon.

Uncertainty Radii
-----------------
Simultaneous (BOX): Pr[max_j |Z_j| <= r] = (2 Phi(r / sigma) - 1)^k, so the
exact radius at level alpha is
    r = sigma * Phi^{-1}( (1 + (1 - alpha)^{1/k}) / 2 ).
Directional: lambda^T Z ~ N(0, sigma^2 ||lambda||_2^2) exactly, so
    Pr[lambda^T Z >= sigma ||lambda||_2 Phi^{-1}(1 - alpha)] = alpha.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.stats import norm

# Relative inflation absorbing floating-point rounding in the quantile evaluation.
_ROUNDING_MARGIN = 1e-12


@dataclass(frozen=True)
class GaussianPrivacyAccounting:
    """zCDP accounting for a normalized marginal workload released with Gaussian noise.

    Attributes
    ----------
    rho:
        zCDP parameter rho > 0.
    sample_size:
        Dataset sample size n >= 1.
    num_scopes:
        Number of distinct marginal query scopes M >= 1.
    neighbor_definition:
        Neighboring relation. Only 'replacement' (swap) is supported because the
        mechanism releases fixed-size normalized frequencies.
    """

    rho: float
    sample_size: int
    num_scopes: int
    neighbor_definition: Literal["replacement"] = "replacement"

    def __post_init__(self) -> None:
        if self.rho <= 0:
            raise ValueError(f"rho must be positive, got {self.rho}.")
        if self.sample_size < 1:
            raise ValueError(f"Sample size n must be >= 1, got {self.sample_size}.")
        if self.num_scopes < 1:
            raise ValueError(f"Number of scopes must be >= 1, got {self.num_scopes}.")
        if self.neighbor_definition != "replacement":
            raise ValueError(
                "Only replacement adjacency is supported for fixed-size normalized "
                f"frequency releases, got '{self.neighbor_definition}'."
            )

    @property
    def l2_sensitivity(self) -> float:
        """Total L2 sensitivity sqrt(2 M) / n of the normalized frequency workload."""
        return float(np.sqrt(2.0 * self.num_scopes)) / float(self.sample_size)

    @property
    def scale(self) -> float:
        """Gaussian noise standard deviation sigma = Delta_2 / sqrt(2 rho)."""
        return self.l2_sensitivity / float(np.sqrt(2.0 * self.rho))

    def approximate_dp_epsilon(self, delta: float) -> float:
        """epsilon such that the release is (epsilon, delta)-DP: rho + 2 sqrt(rho log(1 / delta))."""
        if not (0.0 < delta < 1.0):
            raise ValueError(f"delta must be in (0, 1), got {delta}.")
        return float(self.rho + 2.0 * np.sqrt(self.rho * np.log(1.0 / delta)))


def gaussian_simultaneous_radius(scale: float, num_queries: int, alpha: float) -> float:
    """Exact radius r with Pr[max_j |Z_j| <= r] = 1 - alpha for k i.i.d. N(0, scale^2)."""
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    if num_queries < 1:
        raise ValueError(f"num_queries must be >= 1, got {num_queries}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    # Per-coordinate two-sided tail 1 - (1 - alpha)^{1/k}, computed without cancellation.
    tail = -np.expm1(np.log1p(-alpha) / num_queries)
    return float(scale * norm.isf(tail / 2.0)) * (1.0 + _ROUNDING_MARGIN)


def directional_gaussian_radius(direction: np.ndarray, scale: float, alpha: float) -> float:
    """One-sided radius r with Pr[lambda^T Z >= r] = alpha for Z_j ~ N(0, scale^2) i.i.d.

    The same r bounds Pr[lambda^T Z <= -r] by symmetry; a two-sided radius at level
    alpha is ``directional_gaussian_radius(direction, scale, alpha / 2)``.
    """
    if scale <= 0:
        raise ValueError(f"scale must be positive, got {scale}.")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    norm_2 = float(np.linalg.norm(np.asarray(direction, dtype=np.float64).ravel()))
    return float(scale * norm_2 * norm.isf(alpha)) * (1.0 + _ROUNDING_MARGIN)
