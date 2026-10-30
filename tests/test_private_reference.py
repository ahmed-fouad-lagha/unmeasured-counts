"""Unit tests for Privately Adapted Target-Aware (PA-TA) Certification."""

import numpy as np
import pytest

from private_structural_identification.domains import Domain
from private_structural_identification.private_reference import (
    check_point_identification_dispatch,
    construct_product_reference,
    estimate_private_1way_marginals,
    privately_adapted_structural_certificate,
    project_to_simplex,
)
from private_structural_identification.workloads import marginal_operator


@pytest.fixture
def binary_domain():
    """Create a 3-variable binary domain (2 x 2 x 2 = 8 states)."""
    return Domain([2, 2, 2], variable_names=["X1", "X2", "X3"])


def test_simplex_projection_properties():
    """Test mathematical properties of Euclidean simplex projection."""
    # 1. Already on simplex
    v1 = np.array([0.2, 0.5, 0.3])
    p1 = project_to_simplex(v1)
    np.testing.assert_allclose(p1, v1, atol=1e-10)
    assert np.isclose(np.sum(p1), 1.0)
    assert np.all(p1 >= 0.0)

    # 2. Vector with negative and out-of-range elements
    v2 = np.array([-0.5, 1.2, -0.1, 0.8])
    p2 = project_to_simplex(v2)
    assert np.isclose(np.sum(p2), 1.0)
    assert np.all(p2 >= 0.0)

    # 3. Uniform vector
    v3 = np.array([5.0, 5.0, 5.0])
    p3 = project_to_simplex(v3)
    np.testing.assert_allclose(p3, [1/3, 1/3, 1/3], atol=1e-10)

    # 4. Single element
    v4 = np.array([-10.0])
    p4 = project_to_simplex(v4)
    np.testing.assert_allclose(p4, [1.0], atol=1e-10)


def test_product_reference_construction(binary_domain):
    """Test product reference normalization and shape."""
    q1 = np.array([0.7, 0.3])
    q2 = np.array([0.4, 0.6])
    q3 = np.array([0.5, 0.5])

    p_prod = construct_product_reference([q1, q2, q3])
    assert len(p_prod) == binary_domain.num_states
    assert np.isclose(np.sum(p_prod), 1.0)
    assert np.all(p_prod >= 0.0)

    # Marginal consistency
    op_x1 = marginal_operator(binary_domain, [(0,)])
    np.testing.assert_allclose(op_x1 @ p_prod, q1, atol=1e-10)


def test_privacy_budget_split_accounting(binary_domain):
    """Test exact privacy budget accounting: epsilon_ref + epsilon_cert == epsilon."""
    A = marginal_operator(binary_domain, [(0, 1)])
    d = binary_domain.num_states
    P = np.full(d, 1.0 / d)
    # Partially identified target
    c = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    epsilon_total = 2.0
    for rho in [0.05, 0.10, 0.20, 0.30]:
        res = privately_adapted_structural_certificate(
            A=A,
            P=P,
            c=c,
            domain=binary_domain,
            sample_size=1000,
            epsilon=epsilon_total,
            rho=rho,
            num_workload_scopes=1,
            rng=np.random.default_rng(42),
        )
        assert np.isclose(res.epsilon_total, epsilon_total)
        assert np.isclose(res.epsilon_ref, rho * epsilon_total)
        assert np.isclose(res.epsilon_cert, (1.0 - rho) * epsilon_total)
        assert np.isclose(res.epsilon_ref + res.epsilon_cert, epsilon_total)


def test_structural_dispatch_public_decision(binary_domain):
    """Test that structural dispatch depends only on public (A, c) and sets rho_eff=0 for point-ID."""
    A = marginal_operator(binary_domain, [(0, 1), (1, 2)])
    d = binary_domain.num_states
    P = np.full(d, 1.0 / d)

    # 1. Point-identified target: c = A[0]
    c_point = A[0].copy()
    is_point_id, r_span = check_point_identification_dispatch(A, c_point)
    assert is_point_id is True
    assert r_span < 1e-10

    res_point = privately_adapted_structural_certificate(
        A=A,
        P=P,
        c=c_point,
        domain=binary_domain,
        sample_size=1000,
        epsilon=1.0,
        rho=0.20,
        rng=np.random.default_rng(42),
    )
    assert res_point.is_point_identified is True
    assert res_point.rho_effective == 0.0
    assert res_point.epsilon_ref == 0.0
    assert res_point.epsilon_cert == 1.0

    # 2. Partially identified target: c = state (0, 0, 0)
    c_partial = np.zeros(d)
    c_partial[0] = 1.0
    is_point_id_p, r_span_p = check_point_identification_dispatch(A, c_partial)
    # Check if exactly in span
    if r_span_p > 1e-6:
        assert is_point_id_p is False
        res_partial = privately_adapted_structural_certificate(
            A=A,
            P=P,
            c=c_partial,
            domain=binary_domain,
            sample_size=1000,
            epsilon=1.0,
            rho=0.20,
            rng=np.random.default_rng(42),
        )
        assert res_partial.is_point_identified is False
        assert res_partial.rho_effective == 0.20
        assert res_partial.epsilon_ref == 0.20
        assert res_partial.epsilon_cert == 0.80


def test_private_reference_no_oracle_leakage(binary_domain):
    """Test that private reference relies strictly on empirical sample, not P_pop."""
    d = binary_domain.num_states
    P_pop = np.array([0.5, 0.2, 0.1, 0.1, 0.05, 0.03, 0.01, 0.01])
    P_pop = P_pop / np.sum(P_pop)

    P_hat = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])  # extreme empirical
    marginals = estimate_private_1way_marginals(
        P_hat=P_hat,
        domain=binary_domain,
        sample_size=100,
        epsilon_ref=1000.0,  # near zero noise to test empirical fidelity
        rng=np.random.default_rng(42),
    )
    p_ref = construct_product_reference(marginals)
    # Under near-zero noise, p_ref should reflect P_hat (concentrated at state 7), NOT P_pop
    assert p_ref[7] > 0.90
    assert p_ref[0] < 0.05


def test_private_reference_rejects_malformed_population_inputs(binary_domain):
    A = marginal_operator(binary_domain, [(0, 1)])
    c = np.zeros(binary_domain.num_states)
    c[0] = 1.0
    with pytest.raises(ValueError, match="P must sum"):
        privately_adapted_structural_certificate(
            A=A,
            P=np.ones(binary_domain.num_states),
            c=c,
            domain=binary_domain,
            sample_size=100,
            epsilon=1.0,
            rng=np.random.default_rng(1),
        )


def test_deterministic_reproducibility(binary_domain):
    """Test exact reproducibility under identical fixed RNG seeds."""
    A = marginal_operator(binary_domain, [(0, 1)])
    d = binary_domain.num_states
    P = np.full(d, 1.0 / d)
    c = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    res1 = privately_adapted_structural_certificate(
        A=A, P=P, c=c, domain=binary_domain, sample_size=500, epsilon=1.0, rho=0.10, rng=np.random.default_rng(12345)
    )
    res2 = privately_adapted_structural_certificate(
        A=A, P=P, c=c, domain=binary_domain, sample_size=500, epsilon=1.0, rho=0.10, rng=np.random.default_rng(12345)
    )
    assert np.isclose(res1.lower, res2.lower)
    assert np.isclose(res1.upper, res2.upper)
    assert np.isclose(res1.ambiguity, res2.ambiguity)


def test_pa_ta_bounds_ordering_and_validity(binary_domain):
    """Test that PA-TA always satisfies lower <= upper and valid clipping."""
    A = marginal_operator(binary_domain, [(0, 1)])
    d = binary_domain.num_states
    P = np.full(d, 1.0 / d)
    c = np.array([0.8, -0.2, 0.5, 0.1, 0.0, 0.0, 0.0, 0.0])

    for seed in range(20):
        res = privately_adapted_structural_certificate(
            A=A,
            P=P,
            c=c,
            domain=binary_domain,
            sample_size=200,
            epsilon=0.5,
            rho=0.15,
            rng=np.random.default_rng(seed),
        )
        assert res.lower <= res.upper + 1e-12
        assert res.lower >= np.min(c) - 1e-12
        assert res.upper <= np.max(c) + 1e-12


def test_tiny_synthetic_coverage_monte_carlo(binary_domain):
    """Test empirical coverage on a small Monte Carlo trial (N=100)."""
    A = marginal_operator(binary_domain, [(0, 1), (1, 2)])
    d = binary_domain.num_states
    P_true = np.array([0.3, 0.1, 0.1, 0.2, 0.05, 0.05, 0.1, 0.1])
    c = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    s_true = float(np.dot(c, P_true))

    covered_count = 0
    N = 100
    for i in range(N):
        res = privately_adapted_structural_certificate(
            A=A,
            P=P_true,
            c=c,
            domain=binary_domain,
            sample_size=500,
            epsilon=1.0,
            rho=0.10,
            num_workload_scopes=2,
            rng=np.random.default_rng(1000 + i),
        )
        if res.is_covered:
            covered_count += 1

    coverage = covered_count / N
    # Nominal is 95%, directional certificates are conservative so coverage should be high
    assert coverage >= 0.95


def test_public_structural_dispatch_zero_privacy_leakage(binary_domain):
    """Verify that structural dispatch depends strictly on (A_W, c) and assigns rho_eff=0."""
    # Point-identified target: 1-way marginal on variable 0
    A = marginal_operator(binary_domain, [(0,)])
    d = binary_domain.num_states
    c = np.zeros(d)
    c[:4] = 1.0  # Pr(X_0 = 0)

    # Check dispatch function
    is_pt_id, r_span = check_point_identification_dispatch(A, c)
    assert is_pt_id is True
    assert r_span < 1e-12

    # Check that privately_adapted_structural_certificate sets rho_eff=0 and eps_ref=0
    P_dummy = np.full(d, 1.0 / d)
    res = privately_adapted_structural_certificate(
        A=A,
        P=P_dummy,
        c=c,
        domain=binary_domain,
        sample_size=1000,
        epsilon=2.0,
        rho=0.30,  # requested 30%
        rng=np.random.default_rng(42),
    )
    assert res.is_point_identified is True
    assert res.rho_effective == 0.0
    assert res.epsilon_ref == 0.0
    assert res.epsilon_cert == 2.0


def test_point_id_rho_invariance(binary_domain):
    """Verify that point-ID targets produce identical results regardless of requested rho."""
    A = marginal_operator(binary_domain, [(0,), (1,)])
    d = binary_domain.num_states
    c = np.zeros(d)
    c[:4] = 1.0  # Pr(X_0 = 0)
    P = np.array([0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05])

    res_rho0 = privately_adapted_structural_certificate(
        A=A, P=P, c=c, domain=binary_domain, sample_size=500, epsilon=1.0, rho=0.0, rng=np.random.default_rng(123)
    )
    res_rho2 = privately_adapted_structural_certificate(
        A=A, P=P, c=c, domain=binary_domain, sample_size=500, epsilon=1.0, rho=0.20, rng=np.random.default_rng(123)
    )
    assert np.isclose(res_rho0.lower, res_rho2.lower)
    assert np.isclose(res_rho0.upper, res_rho2.upper)
    assert np.isclose(res_rho0.ambiguity, res_rho2.ambiguity)


def test_audit_credit_t2_reference_gap():
    """Regression test documenting exact G_REF calculation on Taiwanese Credit-T2."""
    from private_structural_identification.real_data import load_credit_benchmark
    from private_structural_identification.target_aware import find_canonical_dual_directions

    b = load_credit_benchmark()
    c = b.target_vectors["Credit-T2"]
    A_W = b.A_workload
    P_pop = b.P_pop
    b_pop = A_W @ P_pop
    d = b.domain.num_states
    A_ID = b.exact_id_ambiguity["Credit-T2"]

    # Uniform reference
    dual_unif = find_canonical_dual_directions(A=A_W, c=c, domain=b.domain, p_ref=np.full(d, 1.0 / d))
    u_unif = min(1.0, float(np.dot(dual_unif.lambda_upper, b_pop) + dual_unif.nu_upper))
    l_unif = max(0.0, float(np.dot(dual_unif.mu_lower, b_pop) + dual_unif.eta_lower))
    G_REF_unif = (u_unif - l_unif) - A_ID

    # Oracle reference
    dual_oracle = find_canonical_dual_directions(A=A_W, c=c, domain=b.domain, p_ref=P_pop)
    u_oracle = min(1.0, float(np.dot(dual_oracle.lambda_upper, b_pop) + dual_oracle.nu_upper))
    l_oracle = max(0.0, float(np.dot(dual_oracle.mu_lower, b_pop) + dual_oracle.eta_lower))
    G_REF_oracle = (u_oracle - l_oracle) - A_ID

    # Documented values: uniform ~ 0.0395, oracle ~ 0.0000
    assert np.isclose(G_REF_unif, 0.0395333, atol=1e-4)
    assert np.isclose(G_REF_oracle, 0.0, atol=1e-6)
