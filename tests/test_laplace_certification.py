from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.bounds import (
    WorkloadPolytope,
    linear_structural_interval,
)
from private_structural_identification.domains import Domain
from private_structural_identification.laplace import (
    LaplacePrivacyAccounting,
    LaplaceWorkloadMechanism,
    laplace_simultaneous_radius,
    laplace_structural_certificate,
)
from private_structural_identification.sampling import population_structural_certificate
from private_structural_identification.workloads import (
    evaluate_workload,
    marginal_operator,
)


def test_laplace_privacy_accounting_sensitivity():
    # Replacement neighbor model: Delta_1 = 2 * M / n
    acc_rep = LaplacePrivacyAccounting(
        epsilon=1.0, sample_size=1000, num_scopes=3, neighbor_definition="replacement"
    )
    assert acc_rep.l1_sensitivity == pytest.approx(6.0 / 1000.0)
    assert acc_rep.scale == pytest.approx(0.006 / 1.0)

    # Add/remove neighbor model: Delta_1 = M / n
    acc_add = LaplacePrivacyAccounting(
        epsilon=2.0, sample_size=2000, num_scopes=4, neighbor_definition="add_remove"
    )
    assert acc_add.l1_sensitivity == pytest.approx(4.0 / 2000.0)
    assert acc_add.scale == pytest.approx(0.002 / 2.0)

    # Validation
    with pytest.raises(ValueError):
        LaplacePrivacyAccounting(epsilon=-0.5, sample_size=100, num_scopes=1)
    with pytest.raises(ValueError):
        LaplacePrivacyAccounting(epsilon=1.0, sample_size=0, num_scopes=1)
    with pytest.raises(ValueError):
        LaplacePrivacyAccounting(epsilon=1.0, sample_size=100, num_scopes=0)


def test_laplace_simultaneous_radius_formulas():
    scale = 0.1
    k = 4
    alpha = 0.05

    r_bonf = laplace_simultaneous_radius(scale, k, alpha, method="bonferroni")
    # Bonferroni: scale * ln(k / alpha) = 0.1 * ln(4 / 0.05) = 0.1 * ln(80)
    expected_bonf = 0.1 * np.log(80.0)
    assert r_bonf == pytest.approx(expected_bonf)

    r_exact = laplace_simultaneous_radius(scale, k, alpha, method="exact_iid")
    # Exact IID: -scale * ln(1 - (1 - 0.05)^{1/4})
    expected_exact = -0.1 * np.log(1.0 - (0.95 ** 0.25))
    assert r_exact == pytest.approx(expected_exact)

    # Exact radius is sharper (strictly smaller) than Bonferroni, while both are valid
    assert r_exact < r_bonf
    assert r_exact > 0.95 * r_bonf  # Very close to Bonferroni


def test_simultaneous_radius_monotonicities():
    scale_base = 0.05
    k = 4
    alpha_base = 0.05

    # 1. Radius decreases as epsilon increases (for fixed n, alpha)
    acc1 = LaplacePrivacyAccounting(epsilon=0.5, sample_size=1000, num_scopes=2)
    acc2 = LaplacePrivacyAccounting(epsilon=2.0, sample_size=1000, num_scopes=2)
    r1 = laplace_simultaneous_radius(acc1.scale, k, alpha_base)
    r2 = laplace_simultaneous_radius(acc2.scale, k, alpha_base)
    assert r2 < r1

    # 2. Radius decreases as sample size n increases (for fixed epsilon, alpha)
    acc_n1 = LaplacePrivacyAccounting(epsilon=1.0, sample_size=500, num_scopes=2)
    acc_n2 = LaplacePrivacyAccounting(epsilon=1.0, sample_size=2000, num_scopes=2)
    r_n1 = laplace_simultaneous_radius(acc_n1.scale, k, alpha_base)
    r_n2 = laplace_simultaneous_radius(acc_n2.scale, k, alpha_base)
    assert r_n2 < r_n1

    # 3. Radius increases as confidence level increases (alpha decreases)
    r_90 = laplace_simultaneous_radius(scale_base, k, alpha=0.10)
    r_95 = laplace_simultaneous_radius(scale_base, k, alpha=0.05)
    r_99 = laplace_simultaneous_radius(scale_base, k, alpha=0.01)
    assert r_90 < r_95 < r_99


def test_simultaneous_coverage_empirical_rate():
    """Verify that Laplace simultaneous region covers independent noise at nominal 1-alpha rate."""
    scale = 0.02
    k = 6
    alpha = 0.05
    r_exact = laplace_simultaneous_radius(scale, k, alpha=alpha, method="exact_iid")

    rng = np.random.default_rng(42)
    num_samples = 5000
    noise_matrix = rng.laplace(loc=0.0, scale=scale, size=(num_samples, k))

    # Simultaneous coverage event: max_j |Z_j| <= r
    covered_flags = np.all(np.abs(noise_matrix) <= r_exact, axis=1)
    empirical_coverage = float(np.mean(covered_flags))

    # 95% nominal: empirical coverage should be within 3 standard errors of 0.95
    se = np.sqrt(0.95 * 0.05 / num_samples)
    assert 0.95 - 3 * se <= empirical_coverage <= 0.95 + 3 * se


def test_laplace_structural_certificate_deterministic_and_theorem():
    domain = Domain([2, 2], variable_names=["X", "Y"])
    p_star = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])  # S(p) = P(X = Y), true = 0.70

    scopes = [(0,), (1,)]
    A = marginal_operator(domain, scopes)
    b_star = evaluate_workload(A, p_star)

    accounting = LaplacePrivacyAccounting(
        epsilon=1.0, sample_size=2000, num_scopes=2, neighbor_definition="replacement"
    )
    mechanism = LaplaceWorkloadMechanism(
        A=A, accounting=accounting, alpha=0.05, domain=domain
    )

    rng = np.random.default_rng(123)
    cert = laplace_structural_certificate(
        mechanism=mechanism, b_star=b_star, c=c, p_star=p_star, rng=rng
    )

    assert cert.structural_result.success
    assert cert.structural_result.is_valid
    assert cert.true_functional_value == pytest.approx(0.70)

    # If workload is covered, structural coverage MUST hold by theorem
    if cert.release.workload_covered:
        assert cert.structural_covered


def test_population_certificate_rejects_mismatched_sample_calibration():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,)])
    P = np.full(domain.num_states, 0.25)
    c = np.array([1.0, 0.0, 1.0, 0.0])
    accounting = LaplacePrivacyAccounting(
        epsilon=1.0, sample_size=999, num_scopes=1,
    )
    with pytest.raises(ValueError, match="sample_size"):
        population_structural_certificate(A, P, c, 1000, accounting, domain=domain)


def test_epsilon_infinity_numerical_recovery():
    """As epsilon -> infty (scale -> 0, radius -> 0), private bounds recover exact bounds."""
    domain = Domain([2, 2])
    p_star = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])

    scopes = [(0,), (1,)]
    A = marginal_operator(domain, scopes)
    b_star = evaluate_workload(A, p_star)

    # Exact baseline bounds
    poly_exact = WorkloadPolytope(A, b_star, domain=domain)
    res_exact = linear_structural_interval(poly_exact, c)

    # High epsilon (e.g. 1e6) => scale ~ 1e-9 => radius ~ 1e-8
    accounting = LaplacePrivacyAccounting(
        epsilon=1e6, sample_size=1000, num_scopes=2
    )
    mechanism = LaplaceWorkloadMechanism(
        A=A, accounting=accounting, alpha=0.05, domain=domain
    )

    cert = laplace_structural_certificate(
        mechanism=mechanism, b_star=b_star, c=c, p_star=p_star
    )

    assert cert.structural_result.lower == pytest.approx(res_exact.lower, abs=1e-5)
    assert cert.structural_result.upper == pytest.approx(res_exact.upper, abs=1e-5)
    assert cert.structural_result.ambiguity == pytest.approx(res_exact.width, abs=1e-5)


def test_laplace_certification_reproducibility():
    """Verify that M2 benchmark runs on a fast mini-grid and satisfies all coverage criteria."""
    import sys
    from pathlib import Path

    exp_dir = Path(__file__).resolve().parent.parent / "experiments"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))

    import importlib
    exp02 = importlib.import_module("02_laplace_certification")

    # Fast mini-grid for continuous unit testing
    res = exp02.run_m2_benchmark(
        epsilons=[1.0, 4.0],
        sample_sizes=[1000],
        num_repetitions=50,
        seed=42,
    )

    for item in res["frontier_summary"]:
        # Workload coverage should be roughly 95% (allowing for 50 trials binomial error)
        assert item["workload_coverage_rate"] >= 0.80
        # Structural coverage must be >= workload coverage
        assert item["structural_coverage_rate"] >= item["workload_coverage_rate"] - 1e-9
