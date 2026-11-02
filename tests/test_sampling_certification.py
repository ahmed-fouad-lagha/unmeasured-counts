from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.domains import Domain
from private_structural_identification.laplace import LaplacePrivacyAccounting
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    hoeffding_simultaneous_radius,
    population_structural_certificate,
    sample_empirical_distribution,
)
from private_structural_identification.workloads import (
    marginal_operator,
)


def test_hoeffding_radius_formula():
    k = 4
    n = 1000
    alpha = 0.025
    r = hoeffding_simultaneous_radius(num_queries=k, sample_size=n, alpha=alpha)

    # Analytical formula: sqrt(ln(2 * 4 / 0.025) / (2 * 1000)) = sqrt(ln(320) / 2000)
    expected = np.sqrt(np.log(320.0) / 2000.0)
    assert r == pytest.approx(expected)

    with pytest.raises(ValueError):
        hoeffding_simultaneous_radius(num_queries=0, sample_size=100)
    with pytest.raises(ValueError):
        hoeffding_simultaneous_radius(num_queries=4, sample_size=0)
    with pytest.raises(ValueError):
        hoeffding_simultaneous_radius(num_queries=4, sample_size=100, alpha=1.5)


def test_joint_budget_allocation():
    budget = JointSamplingPrivacyBudget(total_alpha=0.05, alpha_samp=0.02, alpha_priv=0.03)
    assert budget.total_alpha == 0.05
    assert budget.alpha_samp == 0.02
    assert budget.alpha_priv == 0.03

    eq_budget = JointSamplingPrivacyBudget.equal_split(0.05)
    assert eq_budget.alpha_samp == pytest.approx(0.025)
    assert eq_budget.alpha_priv == pytest.approx(0.025)

    with pytest.raises(ValueError):
        JointSamplingPrivacyBudget(total_alpha=0.05, alpha_samp=0.03, alpha_priv=0.03)


def test_sampling_radii_monotonicity():
    k = 4
    # 1. Radius decreases with sample size n
    r_n500 = hoeffding_simultaneous_radius(k, sample_size=500, alpha=0.025)
    r_n2000 = hoeffding_simultaneous_radius(k, sample_size=2000, alpha=0.025)
    r_n10000 = hoeffding_simultaneous_radius(k, sample_size=10000, alpha=0.025)
    assert r_n10000 < r_n2000 < r_n500

    # 2. Large n drives sampling radius toward 0
    assert r_n10000 < 0.02


def test_sample_empirical_distribution():
    P = np.array([0.4, 0.1, 0.2, 0.3])
    rng = np.random.default_rng(42)
    P_hat = sample_empirical_distribution(P, n=10000, rng=rng)

    assert P_hat.shape == (4,)
    assert np.isclose(np.sum(P_hat), 1.0)
    assert np.all(P_hat >= 0.0)
    np.testing.assert_allclose(P_hat, P, atol=0.02)


@pytest.mark.parametrize(
    "P, n",
    [
        (np.array([0.4, 0.1]), 100),
        (np.array([0.4, -0.1, 0.7]), 100),
        (np.array([0.4, np.nan, 0.6]), 100),
        (np.array([0.4, 0.6]), 0),
        (np.array([0.4, 0.6]), True),
    ],
)
def test_sample_empirical_distribution_rejects_invalid_inputs(P, n):
    with pytest.raises(ValueError):
        sample_empirical_distribution(P, n=n)


def test_population_structural_certificate_theorem():
    domain = Domain([2, 2], variable_names=["X", "Y"])
    P = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])  # S(P) = 0.70

    scopes = [(0,), (1,)]
    A = marginal_operator(domain, scopes)

    accounting = LaplacePrivacyAccounting(
        epsilon=1.0, sample_size=1000, num_scopes=2, neighbor_definition="replacement"
    )

    rng = np.random.default_rng(123)
    cert = population_structural_certificate(
        A=A,
        P=P,
        c=c,
        sample_size=1000,
        privacy_accounting=accounting,
        domain=domain,
        rng=rng,
    )

    assert cert.structural_result.success
    assert cert.true_structural_value == pytest.approx(0.70)
    assert cert.r_total == pytest.approx(cert.r_samp + cert.r_priv)

    # Mathematical implication theorem:
    # If population workload is covered, population structural value MUST be covered
    if cert.population_workload_covered:
        assert cert.population_structural_covered


def test_sampling_privacy_certification_reproducibility():
    """Verify that M3 benchmark runs on a fast mini-grid and satisfies all coverage criteria."""
    import sys
    from pathlib import Path

    exp_dir = Path(__file__).resolve().parent.parent / "experiments"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))

    import importlib
    exp03 = importlib.import_module("03_sampling_and_privacy_certification")

    # Fast mini-grid for continuous unit testing
    res = exp03.run_m3_benchmark(
        sample_sizes=[500],
        epsilons=[1.0, 4.0],
        num_repetitions=50,
        seed=42,
    )

    for item in res["summary"]:
        # Population workload coverage >= 90%
        assert item["population_workload_coverage"] >= 0.90
        # Population structural coverage >= population workload coverage
        assert item["population_structural_coverage"] >= item["population_workload_coverage"] - 1e-9
        # Decomposition relationship: A_ID <= A_ID_SAMP <= A_ID_SAMP_DP (up to sample noise)
        assert item["A_ID"] <= item["A_ID_SAMP"] + 1e-5
