from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from private_structural_identification.gaussian import (
    GaussianPrivacyAccounting,
    directional_gaussian_radius,
    gaussian_simultaneous_radius,
)


def test_accounting_sensitivity_and_scale():
    acc = GaussianPrivacyAccounting(rho=0.5, sample_size=2000, num_scopes=10)
    assert acc.l2_sensitivity == pytest.approx(np.sqrt(20) / 2000)
    # sigma = sqrt(M / rho) / n
    assert acc.scale == pytest.approx(np.sqrt(10 / 0.5) / 2000)


def test_accounting_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        GaussianPrivacyAccounting(rho=0.0, sample_size=10, num_scopes=1)
    with pytest.raises(ValueError):
        GaussianPrivacyAccounting(rho=1.0, sample_size=0, num_scopes=1)
    with pytest.raises(ValueError):
        GaussianPrivacyAccounting(rho=1.0, sample_size=10, num_scopes=0)
    with pytest.raises(ValueError):
        GaussianPrivacyAccounting(rho=1.0, sample_size=10, num_scopes=1).approximate_dp_epsilon(1.0)


def test_approximate_dp_conversion():
    acc = GaussianPrivacyAccounting(rho=0.5, sample_size=100, num_scopes=2)
    assert acc.approximate_dp_epsilon(1e-6) == pytest.approx(0.5 + 2 * np.sqrt(0.5 * np.log(1e6)))


def test_simultaneous_radius_single_query_is_two_sided_quantile():
    assert gaussian_simultaneous_radius(0.3, 1, 0.05) == pytest.approx(0.3 * norm.ppf(0.975))


def test_simultaneous_radius_is_exact():
    rng = np.random.default_rng(5)
    scale, k, alpha = 0.01, 50, 0.025
    radius = gaussian_simultaneous_radius(scale, k, alpha)
    noise = rng.normal(0.0, scale, size=(200_000, k))
    inside = np.mean(np.max(np.abs(noise), axis=1) <= radius)
    assert inside == pytest.approx(1 - alpha, abs=3 * np.sqrt(alpha * (1 - alpha) / 200_000))


def test_directional_radius_is_exact_and_one_sided():
    rng = np.random.default_rng(6)
    lam, scale, alpha = np.array([1.0, -2.0, 0.5, 0.0]), 0.05, 0.05
    radius = directional_gaussian_radius(lam, scale, alpha)
    assert radius == pytest.approx(scale * np.linalg.norm(lam) * norm.ppf(1 - alpha))
    sums = rng.normal(0.0, scale, size=(400_000, lam.size)) @ lam
    assert np.mean(sums >= radius) == pytest.approx(alpha, abs=3 * np.sqrt(alpha * (1 - alpha) / 400_000))


def test_directional_radius_zero_direction():
    assert directional_gaussian_radius(np.zeros(3), 0.1, 0.05) == 0.0
