"""
Milestone M7 Unit and Regression Tests: Certificate Geometry, Decompositions, and Dominance Proofs.
"""

from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.domains import Domain
from private_structural_identification.geometry import (
    check_exact_point_identification,
    compute_point_id_directional_radius,
    compute_simultaneous_box_radius,
    construct_controlled_multifacet_witness,
    decompose_certificate_widths,
    evaluate_exact_box_width,
)
from private_structural_identification.target_aware import (
    DualDirectionPair,
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
)
from private_structural_identification.workloads import marginal_operator


def test_box_radius_respects_component_failure_budgets():
    """A 95% combined region must not silently spend 5% on each component."""
    k, n, scale = 6, 2000, 0.003
    alpha_samp, alpha_priv = 0.02, 0.03
    r_samp, r_priv, r_total = compute_simultaneous_box_radius(
        k, n, scale, alpha_samp, alpha_priv
    )
    assert r_samp == pytest.approx(np.sqrt(np.log(2 * k / alpha_samp) / (2 * n)))
    assert (1 - np.exp(-r_priv / scale)) ** k == pytest.approx(1 - alpha_priv)
    assert r_total == pytest.approx(r_samp + r_priv)


def test_reference_optimal_dual_representations_can_reverse_width_ordering():
    """Noiseless dual optimality alone does not minimize the noisy interval."""
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0,), (1,), (2,)])
    p = np.kron(np.kron([0.9, 0.1], [0.8, 0.2]), [0.7, 0.3])
    c = np.eye(8)[0]
    b = A @ p
    upper = np.array([0., 0., 1., 1., 0., -1.])
    lower = np.array([1., 0., 0., -1., 0., -1.])
    alternative_upper = np.array([0., 0., 0., 0., 1., 0.])
    alternative_lower = np.array([1., 0., 1., 0., 1., 0.])
    # Both representations give the same pointwise structural functions.
    assert np.allclose(A.T @ upper, A.T @ alternative_upper)
    assert np.allclose(A.T @ lower, A.T @ alternative_lower - 2.)
    assert np.all(A.T @ upper >= c)
    assert np.all(A.T @ lower <= c)
    assert upper @ b == pytest.approx(0.7)
    assert lower @ b == pytest.approx(0.4)

    def width(lam, mu):
        return 0.3 + sum(
            directional_sampling_radius(A, direction, 2000, 0.0125)
            + directional_laplace_radius(direction, 0.003, 0.0125)
            for direction in (lam, mu)
        )

    r_box = compute_simultaneous_box_radius(6, 2000, 0.003)[2]
    _, _, box_width = evaluate_exact_box_width(A, b, r_box, c, domain)
    assert box_width == pytest.approx(0.3 + 4 * r_box)
    assert width(upper, lower) == pytest.approx(0.5287861938581933)
    assert width(alternative_upper, alternative_lower) == pytest.approx(0.5212187045906579)
    assert width(alternative_upper, alternative_lower) < box_width < width(upper, lower)


@pytest.fixture
def binary_4state_domain():
    """Create a 2-variable binary domain (2 x 2 = 4 states)."""
    return Domain([2, 2], variable_names=["X1", "X2"])


@pytest.fixture
def binary_8state_domain():
    """Create a 3-variable binary domain (2 x 2 x 2 = 8 states)."""
    return Domain([2, 2, 2], variable_names=["X1", "X2", "X3"])


def test_point_id_affine_span_characterization(binary_4state_domain):
    """Test exact mathematical equivalence: A_ID == 0 iff c in rowspan([A; 1^T])."""
    domain = binary_4state_domain
    A = marginal_operator(domain, [(0,)])  # k=2, measuring X1=0, X1=1

    # Target 1: Pr(X1=0) -> in span of A
    c_pt = np.array([1.0, 1.0, 0.0, 0.0])
    is_pt, lam, nu, r_span = check_exact_point_identification(A, c_pt)
    assert is_pt is True
    assert r_span < 1e-12
    assert lam is not None and nu is not None
    # Verify reconstruction: A^T lam + nu 1 == c_pt
    assert np.allclose(A.T @ lam + nu, c_pt)

    # Target 2: Pr(X1=0, X2=0) -> not in span of 1-way marginal of X1
    c_part = np.array([1.0, 0.0, 0.0, 0.0])
    is_pt2, _, _, r_span2 = check_exact_point_identification(A, c_part)
    assert is_pt2 is False
    assert r_span2 > 0.1


def test_point_id_radius_fixed_scale_invariance(binary_8state_domain):
    """Test that zero-extending the dual direction lambda_ext = [lambda_0, 0]

    leaves the directional norm and directional radius strictly invariant under fixed privacy scale.
    """
    domain = binary_8state_domain
    d = domain.num_states
    
    # Target: Pr(X1=0)
    c = np.zeros(d)
    c[:4] = 1.0

    # Workload 1: 1-way marginal of X1 (k1=2)
    A1 = marginal_operator(domain, [(0,)])
    is_pt1, lam1, _nu1, _ = check_exact_point_identification(A1, c)
    assert is_pt1 is True

    # Workload 2: 1-way marginals of X1, X2, X3 (k2=6)
    A2 = marginal_operator(domain, [(0,), (1,), (2,)])
    
    # Embed lam1 into 6-dimensional workload by placing zeros on X2, X3 queries
    lam2 = np.zeros(A2.shape[0])
    lam2[:len(lam1)] = lam1

    # Under fixed sample_size n and privacy scale s_priv
    n = 2000
    s_priv = 0.005
    r_samp1, r_priv1, r_tot1 = compute_point_id_directional_radius(A1, lam1, n, s_priv)
    r_samp2, r_priv2, r_tot2 = compute_point_id_directional_radius(A2, lam2, n, s_priv)

    # Directional radii are strictly invariant under fixed privacy scale
    assert np.isclose(r_samp1, r_samp2, atol=1e-12)
    assert np.isclose(r_priv1, r_priv2, atol=1e-12)
    assert np.isclose(r_tot1, r_tot2, atol=1e-12)

    # In contrast, BOX radius strictly increases with total queries k
    _, _, r_box1 = compute_simultaneous_box_radius(k=A1.shape[0], sample_size=n, scale_priv=s_priv)
    _, _, r_box2 = compute_simultaneous_box_radius(k=A2.shape[0], sample_size=n, scale_priv=s_priv)
    assert r_box2 > r_box1


def test_width_decomposition_randomized_algebraic_identity(binary_8state_domain):
    """Verify the exact algebraic identity: W_TA_raw = A_ID + G_REF + R_dir_tot + (lambda - mu)^T Delta b

    across randomized noise realizations.
    """
    domain = binary_8state_domain
    d = domain.num_states
    q1 = np.array([0.9, 0.1])
    q2 = np.array([0.8, 0.2])
    q3 = np.array([0.7, 0.3])
    P_pop = np.kron(np.kron(q1, q2), q3)
    A = marginal_operator(domain, [(0,), (1,), (2,)])
    c = np.zeros(d)
    c[0] = 1.0  # Partially identified state (0, 0, 0)

    # Uniform reference creates large G_REF > 0
    p_unif = np.full(d, 1.0 / d)
    
    rng = np.random.default_rng(42)
    for trial in range(10):
        # Generate random noise vector Delta b
        delta_b = rng.normal(scale=0.01, size=A.shape[0])
        b_noisy = (A @ P_pop) + delta_b

        decomp = decompose_certificate_widths(
            A=A,
            P_pop=P_pop,
            c=c,
            sample_size=1000,
            epsilon=1.0,
            p_ref=p_unif,
            b_noisy=b_noisy,
            domain=domain,
        )

        expected_raw = decomp.A_ID + decomp.G_REF + decomp.R_dir_total + decomp.noise_residual
        assert np.isclose(decomp.W_TA_raw, expected_raw, atol=1e-10)
        assert decomp.G_REF > 0.1


def test_oracle_reference_zero_duality_gap(binary_8state_domain):
    """Verify that using P_pop as reference strictly eliminates G_REF."""
    domain = binary_8state_domain
    d = domain.num_states
    q1 = np.array([0.9, 0.1])
    q2 = np.array([0.8, 0.2])
    q3 = np.array([0.7, 0.3])
    P_pop = np.kron(np.kron(q1, q2), q3)
    A = marginal_operator(domain, [(0,), (1,), (2,)])
    c = np.zeros(d)
    c[0] = 1.0

    decomp = decompose_certificate_widths(
        A=A,
        P_pop=P_pop,
        c=c,
        sample_size=1000,
        epsilon=1.0,
        p_ref=P_pop,  # Oracle reference
        domain=domain,
    )

    assert np.isclose(decomp.G_REF, 0.0, atol=1e-12)


def test_no_universal_dominance_synthetic_witnesses():
    """Prove Theorem (No Universal Dominance) using self-contained synthetic finite-domain instances

    under identical sample size n=2000, epsilon=1.0, and alpha=0.05.
    """
    n = 2000
    eps = 1.0

    # -------------------------------------------------------------------------
    # Synthetic Witness 1: W_TA < W_BOX (point-identified directional advantage)
    # -------------------------------------------------------------------------
    dom_syn1 = Domain([2, 8], variable_names=["X0", "X1"]) # d=16
    d_syn1 = 16
    P_syn1 = np.full(d_syn1, 1.0 / d_syn1)
    c_syn1 = np.zeros(d_syn1)
    c_syn1[:8] = 1.0 # Pr(X0 = 0)
    A_syn1 = marginal_operator(dom_syn1, [(0,), (1,)]) # k=10
    d_s1 = decompose_certificate_widths(
        A=A_syn1, P_pop=P_syn1, c=c_syn1, sample_size=n, epsilon=eps, num_scopes=2, domain=dom_syn1
    )
    assert d_s1.W_TA_clipped < d_s1.W_BOX
    assert d_s1.is_point_identified is True
    assert np.isclose(d_s1.W_TA_clipped, 0.1034296995, atol=1e-9)
    assert np.isclose(d_s1.W_BOX, 0.1056798667, atol=1e-9)

    # -------------------------------------------------------------------------
    # Synthetic Witness 2: W_BOX < W_TA (Partially identified multi-facet intersection)
    # -------------------------------------------------------------------------
    dom_syn2 = Domain([2, 2, 2], variable_names=["X0", "X1", "X2"]) # d=8
    d_syn2 = 8
    q1 = np.array([0.9, 0.1])
    q2 = np.array([0.8, 0.2])
    q3 = np.array([0.7, 0.3])
    P_syn2 = np.kron(np.kron(q1, q2), q3)
    c_syn2 = np.zeros(d_syn2)
    c_syn2[0] = 1.0 # Pr(0, 0, 0)
    A_syn2 = marginal_operator(dom_syn2, [(0,), (1,), (2,)]) # k=6
    d_s2 = decompose_certificate_widths(
        A=A_syn2, P_pop=P_syn2, c=c_syn2, sample_size=n, epsilon=eps, num_scopes=3, p_ref=P_syn2, domain=dom_syn2
    )
    assert d_s2.W_BOX < d_s2.W_TA_clipped
    assert d_s2.is_point_identified is False

    # -------------------------------------------------------------------------
    # Synthetic Witness 3: W_TA == W_BOX (Single-query exact structural equivalence)
    # -------------------------------------------------------------------------
    dom_syn3 = Domain([2], variable_names=["X0"])
    A_syn3 = np.array([[1.0, 0.0]])
    c_syn3 = np.array([1.0, 0.0])
    P_syn3 = np.array([0.5, 0.5])
    dual_s3 = find_canonical_dual_directions(A_syn3, c_syn3, domain=dom_syn3, p_ref=P_syn3)
    fixed_r = 0.03
    u_ta_s3 = float(np.dot(dual_s3.lambda_upper, A_syn3 @ P_syn3) + dual_s3.nu_upper + fixed_r)
    l_ta_s3 = float(np.dot(dual_s3.mu_lower, A_syn3 @ P_syn3) + dual_s3.eta_lower - fixed_r)
    _, _, w_box_s3 = evaluate_exact_box_width(A_syn3, A_syn3 @ P_syn3, fixed_r, c_syn3, domain=dom_syn3)
    assert np.isclose(u_ta_s3 - l_ta_s3, w_box_s3, atol=1e-12)
    assert np.isclose(w_box_s3, 2.0 * fixed_r, atol=1e-12)


def test_multifacet_structural_width_reduction_witness():
    """Verify controlled witness: adding independent facets reduces projected structural width

    while holding target-aware directional structure and radius fixed.
    """
    witness = construct_controlled_multifacet_witness(sample_size=2000, epsilon=1.0, radius_override=0.02)

    # BOX width MUST strictly decrease when adding the 2 extra marginals (from 0.92 to 0.38)
    assert witness["W2_BOX"] < witness["W1_BOX"]
    assert witness["delta_BOX_shrinkage"] > 0.50

    # Under fixed radius r, TA on W1 has width 0.94, while on W2 with full oracle directions it is 0.34
    assert witness["W1_TA"] > 0.90
    assert witness["W2_TA"] < 0.40


def _current_widths(A, p, c, pair, n, scale, domain):
    """BOX-CP and one-sided KL target-aware widths at the population release."""
    from private_structural_identification.bounds import interval_structural_bounds
    from private_structural_identification.sampling import box_confidence_region
    from private_structural_identification.target_aware import directional_endpoints

    b = A @ p
    box = interval_structural_bounds(
        box_confidence_region(A, b, n, scale, sampling_bound="clopper_pearson", domain=domain), c)
    lower, upper = directional_endpoints(A, pair, b, n, scale, bound="one_sided_kl")
    return box.upper - box.lower, min(c.max(), upper) - max(c.min(), lower)


def test_opposite_orderings_under_current_certificates():
    """Witnesses for the appendix proposition: neither family dominates."""
    # Item 1: directional advantage with the minimum-norm affine representation.
    d1 = Domain([2, 8])
    A1 = marginal_operator(d1, [(0,), (1,)])
    c1 = np.zeros(16)
    c1[:8] = 1.0
    solution = np.linalg.lstsq(np.column_stack((A1.T, np.ones(16))), c1, rcond=None)[0]
    pair1 = DualDirectionPair(solution[:-1], float(solution[-1]), solution[:-1],
                              float(solution[-1]), True)
    box1, ta1 = _current_widths(A1, np.full(16, 1 / 16), c1, pair1, 2000, 2 * 2 / 2000, d1)
    assert ta1 == pytest.approx(0.0842, abs=5e-5) and box1 == pytest.approx(0.0919, abs=5e-5)
    assert ta1 < box1

    # Item 2: simultaneous advantage where sampling error dominates (n = 10000, epsilon = 4).
    d2 = Domain([2, 2, 2])
    A2 = marginal_operator(d2, [(0,), (1,), (2,)])
    p2 = np.kron(np.kron([0.9, 0.1], [0.8, 0.2]), [0.7, 0.3])
    c2 = np.eye(8)[0]
    pair2 = DualDirectionPair(np.array([0, 0, 1, 1, 0, -1.0]), 0.0,
                              np.array([1, 0, 0, -1, 0, -1.0]), 0.0, False)
    box2, ta2 = _current_widths(A2, p2, c2, pair2, 10000, 2 * 3 / (10000 * 4), d2)
    assert box2 == pytest.approx(0.3506, abs=5e-5) and ta2 == pytest.approx(0.3522, abs=5e-5)
    assert box2 < ta2


def test_running_example_values():
    """Numbers quoted by the manuscript's running example (Sections 3, 4, and 6.3)."""
    from private_structural_identification.bounds import (
        WorkloadPolytope,
        interval_structural_bounds,
    )
    from private_structural_identification.noise_aware import (
        candidate_dual_directions,
        find_noise_aware_dual_directions,
    )
    from private_structural_identification.sampling import box_confidence_region
    from private_structural_identification.seeding import stable_seed
    from private_structural_identification.target_aware import (
        directional_endpoints,
        intersected_endpoints,
    )

    pytest.importorskip("cvxpy")
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0,), (1,), (2,)])
    p = np.kron(np.kron([0.9, 0.1], [0.8, 0.2]), [0.7, 0.3])
    c = np.eye(8)[0]
    b = A @ p
    n, scale = 2000, 2 * 3 / 2000
    identified = WorkloadPolytope(A, b)
    assert c @ p == pytest.approx(0.504, abs=1e-12)
    assert scale == pytest.approx(0.003)
    assert identified.minimize(c).fun == pytest.approx(0.4, abs=1e-9)
    assert identified.maximize(c).fun == pytest.approx(0.7, abs=1e-9)

    def width(lower, upper):
        return min(1.0, upper) - max(0.0, lower)

    def noiseless_bounds(pair):
        return pair.mu_lower @ b + pair.eta_lower, pair.lambda_upper @ b + pair.nu_upper

    widths = {}
    endpoints = {}
    for name, bound in (("BOX", "hoeffding"), ("BOX-CP", "clopper_pearson")):
        r = interval_structural_bounds(
            box_confidence_region(A, b, n, scale, sampling_bound=bound, domain=domain), c)
        widths[name] = r.upper - r.lower
        endpoints[name] = (r.lower, r.upper)
    pairs = {}
    for name, reference in (("FACE-KL uniform", np.full(8, 1 / 8)), ("FACE-KL population", p)):
        pairs[name] = find_noise_aware_dual_directions(A, c, n, scale, reference).dual_pair
        widths[name] = width(*directional_endpoints(A, pairs[name], b, n, scale,
                                                    bound="one_sided_kl"))
    candidates = candidate_dual_directions(
        A, c, n, scale, domain, np.random.default_rng(stable_seed("running-example-v1")),
        num_references=300)
    widths["FACE-JOINT-KL"] = width(*intersected_endpoints(A, candidates, b, n, scale))

    expected = {"BOX": 0.5228, "BOX-CP": 0.4744, "FACE-KL uniform": 0.8311,
                "FACE-KL population": 0.4418, "FACE-JOINT-KL": 0.4731}
    for name, value in expected.items():
        assert widths[name] == pytest.approx(value, abs=5e-5), name
    assert endpoints["BOX"] == pytest.approx((0.233, 0.756), abs=5e-4)
    assert endpoints["BOX-CP"] == pytest.approx((0.271, 0.745), abs=5e-4)
    # The uniform reference's FACE pair is poorly matched; one candidate attains I_ID.
    assert noiseless_bounds(pairs["FACE-KL uniform"]) == pytest.approx((0.0, 0.8), abs=1e-6)
    assert len(candidates) == 7
    assert any(noiseless_bounds(pair) == pytest.approx((0.4, 0.7), abs=1e-6)
               for pair in candidates)
