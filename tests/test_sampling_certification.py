from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import binomtest

from private_structural_identification.domains import Domain
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    laplace_simultaneous_radius,
)
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    box_confidence_region,
    box_radii,
    ellipsoid_confidence_region,
    hoeffding_simultaneous_radius,
    population_structural_certificate,
    sample_empirical_distribution,
    simultaneous_privacy_radius,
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


def _three_variable_workload():
    domain = Domain([2, 3, 2])
    A = marginal_operator(domain, [(0,), (1,), (2,), (0, 1), (1, 2)])
    return domain, A


def test_box_region_hoeffding_matches_symmetric_radius():
    _, A = _three_variable_workload()
    k, n, scale = A.shape[0], 1000, 0.01
    budget = JointSamplingPrivacyBudget.equal_split(0.05)
    b_tilde = np.linspace(0.05, 0.6, k)
    region = box_confidence_region(A, b_tilde, n, scale, budget=budget)
    r_total = (hoeffding_simultaneous_radius(k, n, budget.alpha_samp)
               + laplace_simultaneous_radius(scale, k, budget.alpha_priv))
    np.testing.assert_array_equal(region.lower, b_tilde - r_total)
    np.testing.assert_array_equal(region.upper, b_tilde + r_total)


def test_box_region_clopper_pearson_matches_scipy_at_count_range_ends():
    _, A = _three_variable_workload()
    k, n, scale = A.shape[0], 400, 1e-5
    budget = JointSamplingPrivacyBudget.equal_split(0.05)
    counts = np.arange(k) * 7
    # Releases halfway between counts with n * r_priv < 1/2 admit exactly the
    # counts x and x + 1, so the bounds are CP_lower(x) and CP_upper(x + 1).
    assert n * laplace_simultaneous_radius(scale, k, budget.alpha_priv) < 0.5
    region = box_confidence_region(A, (counts + 0.5) / n, n, scale, budget=budget,
                                   sampling_bound="clopper_pearson")
    level = 1 - budget.alpha_samp / k
    for x, lo, hi in zip(counts, region.lower, region.upper):
        ci_low = binomtest(int(x), n).proportion_ci(confidence_level=level, method="exact")
        ci_high = binomtest(int(x) + 1, n).proportion_ci(confidence_level=level, method="exact")
        assert lo == pytest.approx(ci_low.low, abs=1e-10)
        assert hi == pytest.approx(ci_high.high, abs=1e-10)


def test_box_region_clopper_pearson_is_narrower_for_rare_cells():
    _, A = _three_variable_workload()
    k, n, scale = A.shape[0], 2000, 0.005
    b_tilde = np.full(k, 0.01)
    exact = box_confidence_region(A, b_tilde, n, scale, sampling_bound="clopper_pearson")
    hoeffding = box_confidence_region(A, b_tilde, n, scale)
    assert np.all(exact.upper - exact.lower < hoeffding.upper - hoeffding.lower)
    assert np.all(exact.lower >= 0.0) and np.all(exact.upper <= 1.0)


def test_box_region_rejects_unknown_sampling_bound():
    _, A = _three_variable_workload()
    with pytest.raises(ValueError):
        box_confidence_region(A, np.full(A.shape[0], 0.1), 100, 0.01, sampling_bound="normal")


@pytest.mark.parametrize("sampling_bound", ["hoeffding", "clopper_pearson"])
def test_box_region_simultaneous_coverage(sampling_bound):
    rng = np.random.default_rng(20261124)
    domain, A = _three_variable_workload()
    p = rng.dirichlet(np.full(domain.num_states, 0.5))
    b_star = A @ p
    k, n, scale = A.shape[0], 300, 2 * 5 / 300
    reps, covered = 2000, 0
    for _ in range(reps):
        release = A @ sample_empirical_distribution(p, n, rng=rng) + rng.laplace(0, scale, size=k)
        region = box_confidence_region(A, release, n, scale, sampling_bound=sampling_bound)
        covered += bool(np.all((region.lower <= b_star) & (b_star <= region.upper)))
    # Nominal level 0.95; allow three Monte Carlo standard errors.
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)


def test_box_radii_components():
    k, n, scale = 50, 2000, 0.01
    r_samp, r_priv = box_radii(k, n, scale, 0.02, 0.03)
    assert r_samp == hoeffding_simultaneous_radius(k, n, 0.02)
    assert r_priv == laplace_simultaneous_radius(scale, k, 0.03, method="exact_iid")


def test_simultaneous_privacy_radius_dispatches_by_noise():
    from private_structural_identification.gaussian import gaussian_simultaneous_radius
    assert simultaneous_privacy_radius(0.01, 20, 0.025) == laplace_simultaneous_radius(
        0.01, 20, 0.025, method="exact_iid")
    assert simultaneous_privacy_radius(0.01, 20, 0.025, "gaussian") == gaussian_simultaneous_radius(
        0.01, 20, 0.025)
    with pytest.raises(ValueError):
        simultaneous_privacy_radius(0.01, 20, 0.025, "poisson")


@pytest.mark.parametrize("sampling_bound", ["hoeffding", "clopper_pearson"])
def test_box_region_gaussian_simultaneous_coverage(sampling_bound):
    rng = np.random.default_rng(8)
    domain, A = _three_variable_workload()
    p = rng.dirichlet(np.full(domain.num_states, 0.5))
    b_star = A @ p
    k, n, sigma = A.shape[0], 300, 0.02
    reps, covered = 2000, 0
    for _ in range(reps):
        release = A @ sample_empirical_distribution(p, n, rng=rng) + rng.normal(0, sigma, size=k)
        region = box_confidence_region(A, release, n, sigma, sampling_bound=sampling_bound,
                                       noise="gaussian")
        covered += bool(np.all((region.lower <= b_star) & (b_star <= region.upper)))
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)


def test_ellipsoid_region_covers_population_workload_asymptotically():
    rng = np.random.default_rng(10)
    domain, A = _three_variable_workload()
    p = rng.dirichlet(np.full(domain.num_states, 2.0))
    b_star = A @ p
    k, n, sigma, reps, covered = A.shape[0], 2000, 0.005, 300, 0
    for _ in range(reps):
        release = A @ sample_empirical_distribution(p, n, rng=rng) + rng.normal(0, sigma, size=k)
        region = ellipsoid_confidence_region(A, release, n, sigma, noise="gaussian")
        gap = b_star - region.center
        covered += bool(gap @ np.linalg.solve(region.covariance, gap) <= region.threshold)
    # Asymptotic plug-in region: check approximate, not exact, nominal coverage.
    assert covered / reps >= 0.90


def test_finite_population_budget_rules():
    budget = JointSamplingPrivacyBudget.finite_population(0.05)
    assert budget.alpha_samp == 0.0 and budget.alpha_priv == 0.05
    with pytest.raises(ValueError):
        JointSamplingPrivacyBudget(total_alpha=0.05, alpha_samp=-0.01, alpha_priv=0.05)
    with pytest.raises(ValueError):
        JointSamplingPrivacyBudget(total_alpha=0.05, alpha_samp=0.05, alpha_priv=0.0)


def test_box_region_without_sampling_term():
    _, A = _three_variable_workload()
    k, scale = A.shape[0], 0.01
    budget = JointSamplingPrivacyBudget.finite_population(0.05)
    b_tilde = np.linspace(0.05, 0.6, k)
    region = box_confidence_region(A, b_tilde, 1000, scale, budget=budget, sampling_bound="none")
    r_priv = laplace_simultaneous_radius(scale, k, 0.05, method="exact_iid")
    np.testing.assert_array_equal(region.lower, b_tilde - r_priv)
    np.testing.assert_array_equal(region.upper, b_tilde + r_priv)
    with pytest.raises(ValueError):
        box_confidence_region(A, b_tilde, 1000, scale, budget=budget)


def test_finite_population_box_covers_population_workload():
    rng = np.random.default_rng(11)
    domain, A = _three_variable_workload()
    p = rng.dirichlet(np.full(domain.num_states, 0.5))
    b_star = A @ p
    k, scale, reps, covered = A.shape[0], 0.01, 2000, 0
    budget = JointSamplingPrivacyBudget.finite_population(0.05)
    for _ in range(reps):
        release = b_star + rng.laplace(0, scale, size=k)
        region = box_confidence_region(A, release, 1, scale, budget=budget, sampling_bound="none")
        covered += bool(np.all((region.lower <= b_star) & (b_star <= region.upper)))
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)
