from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.bounds import (
    IntervalWorkloadPolytope,
    WorkloadPolytope,
    interval_structural_bounds,
    linear_structural_interval,
)
from private_structural_identification.domains import Domain
from private_structural_identification.functionals import (
    finite_group_integrity_functional,
    state_indicator_functional,
)
from private_structural_identification.uncertainty import IntervalWorkload
from private_structural_identification.workloads import (
    canonical_workload_scopes,
    evaluate_workload,
    marginal_operator,
)


def test_exact_optimization_linear_functional_tiny_domain():
    # Tiny domain: 2 binary variables -> 4 states
    domain = Domain([2, 2], variable_names=["x0", "x1"])
    A = marginal_operator(domain, [(0,), (1,)])
    b = np.array([0.5, 0.5, 0.5, 0.5])

    poly = WorkloadPolytope(A, b, domain=domain, tol=1e-9)
    assert poly.feasible()

    c = state_indicator_functional(domain, (0, 0))
    res = linear_structural_interval(poly, c)

    assert res.is_valid
    assert res.lower == pytest.approx(0.0, abs=1e-7)
    assert res.upper == pytest.approx(0.5, abs=1e-7)
    assert res.width == pytest.approx(0.5, abs=1e-7)
    assert poly.verify_pmf(res.p_min)[0]
    assert poly.verify_pmf(res.p_max)[0]


def test_parity_structural_interval_ambiguity():
    domain = Domain([2, 2, 2], variable_names=["x0", "x1", "y"])
    scopes = canonical_workload_scopes(domain.num_variables, max_order=2)
    A = marginal_operator(domain, scopes)
    p_unif = domain.uniform_pmf()
    b = evaluate_workload(A, p_unif)

    poly = WorkloadPolytope(A, b, domain=domain, tol=1e-9)
    c_parity = finite_group_integrity_functional(domain, shift=0)
    res = linear_structural_interval(poly, c_parity)

    assert res.is_valid
    assert res.lower == pytest.approx(0.0, abs=1e-7)
    assert res.upper == pytest.approx(1.0, abs=1e-7)
    assert res.width == pytest.approx(1.0, abs=1e-7)


def test_exact_solver_recovery():
    """Verify that IntervalWorkload.from_exact exactly reproduces WorkloadPolytope bounds."""
    rng = np.random.default_rng(42)
    domain = Domain([2, 3])  # 6 states
    scopes = canonical_workload_scopes(domain.num_variables, max_order=1)
    A = marginal_operator(domain, scopes)

    for _ in range(5):
        raw_p = rng.uniform(0.1, 1.0, size=domain.num_states)
        p_star = domain.normalize_pmf(raw_p)
        b = evaluate_workload(A, p_star)

        c = rng.uniform(-2.0, 2.0, size=domain.num_states)

        poly_exact = WorkloadPolytope(A, b, domain=domain)
        res_exact = linear_structural_interval(poly_exact, c)

        workload_int = IntervalWorkload.from_exact(A, b, domain=domain)
        res_int = interval_structural_bounds(workload_int, c)

        assert res_exact.is_valid
        assert res_int.is_valid
        assert res_int.lower == pytest.approx(res_exact.lower, abs=1e-8)
        assert res_int.upper == pytest.approx(res_exact.upper, abs=1e-8)
        assert res_int.ambiguity == pytest.approx(res_exact.width, abs=1e-8)
        assert np.isclose(np.dot(c, res_int.lower_witness), res_int.lower, atol=1e-8)
        assert np.isclose(np.dot(c, res_int.upper_witness), res_int.upper, atol=1e-8)


def test_nesting_monotonicity_deterministic():
    """Verify L2 <= L1 <= U1 <= U2 and A1 <= A2 for nested intervals [l1, u1] subset [l2, u2]."""
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    p_star = np.array([0.4, 0.1, 0.2, 0.3])
    b = evaluate_workload(A, p_star)

    c = np.array([1.0, 0.0, 0.0, 1.0])  # P(X = Y)

    # 3 nested intervals: exact -> narrow -> wide
    w_exact = IntervalWorkload.from_exact(A, b, domain=domain)
    w_narrow = IntervalWorkload(A=A, lower=b - 0.02, upper=b + 0.02, domain=domain)
    w_wide = IntervalWorkload(A=A, lower=b - 0.08, upper=b + 0.08, domain=domain)

    assert w_exact.is_nested_in(w_narrow)
    assert w_narrow.is_nested_in(w_wide)

    res_exact = interval_structural_bounds(w_exact, c)
    res_narrow = interval_structural_bounds(w_narrow, c)
    res_wide = interval_structural_bounds(w_wide, c)

    assert res_exact.is_valid and res_narrow.is_valid and res_wide.is_valid

    # Monotonicity: L_wide <= L_narrow <= L_exact <= U_exact <= U_narrow <= U_wide
    assert res_wide.lower <= res_narrow.lower + 1e-9
    assert res_narrow.lower <= res_exact.lower + 1e-9
    assert res_exact.upper <= res_narrow.upper + 1e-9
    assert res_narrow.upper <= res_wide.upper + 1e-9

    assert res_exact.ambiguity <= res_narrow.ambiguity + 1e-9
    assert res_narrow.ambiguity <= res_wide.ambiguity + 1e-9


def test_nesting_monotonicity_randomized():
    rng = np.random.default_rng(123)
    domain = Domain([2, 2, 2])
    scopes = canonical_workload_scopes(domain.num_variables, max_order=2)
    A = marginal_operator(domain, scopes)

    for _ in range(5):
        p_star = domain.normalize_pmf(rng.uniform(0.1, 1.0, size=domain.num_states))
        b = evaluate_workload(A, p_star)
        c = rng.uniform(-1.0, 1.0, size=domain.num_states)

        r1 = rng.uniform(0.01, 0.03, size=len(b))
        r2 = r1 + rng.uniform(0.02, 0.05, size=len(b))

        w1 = IntervalWorkload(A=A, lower=np.clip(b - r1, 0.0, 1.0), upper=np.clip(b + r1, 0.0, 1.0), domain=domain)
        w2 = IntervalWorkload(A=A, lower=np.clip(b - r2, 0.0, 1.0), upper=np.clip(b + r2, 0.0, 1.0), domain=domain)

        assert w1.is_nested_in(w2)

        res1 = interval_structural_bounds(w1, c)
        res2 = interval_structural_bounds(w2, c)

        assert res1.is_valid and res2.is_valid
        assert res2.lower <= res1.lower + 1e-9
        assert res1.upper <= res2.upper + 1e-9
        assert res1.ambiguity <= res2.ambiguity + 1e-9


def test_infeasible_interval_systems():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])

    # Impossible lower bounds summing to > 1.0 on disjoint partition
    lower_infeas = np.array([0.8, 0.8, 0.5, 0.5])
    upper_infeas = np.array([1.0, 1.0, 1.0, 1.0])
    w_infeas = IntervalWorkload(A=A, lower=lower_infeas, upper=upper_infeas, domain=domain)

    poly = IntervalWorkloadPolytope(w_infeas)
    assert not poly.feasible()

    res = interval_structural_bounds(w_infeas, np.ones(domain.num_states))
    assert not res.success
    assert not res.is_valid
    assert np.isnan(res.lower)
    assert np.isnan(res.upper)
    assert np.isnan(res.ambiguity)


def test_zero_width_and_boundary_intervals():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0, 1)])  # Full joint identity
    # Boundary distribution with zero probabilities
    p_corner = np.array([1.0, 0.0, 0.0, 0.0])
    w = IntervalWorkload(A=A, lower=p_corner, upper=p_corner, domain=domain)

    c = np.array([2.5, 1.0, 0.0, -1.0])
    res = interval_structural_bounds(w, c)

    assert res.is_valid
    assert res.lower == pytest.approx(2.5)
    assert res.upper == pytest.approx(2.5)
    assert res.ambiguity == pytest.approx(0.0)


def test_redundant_workload_rows():
    domain = Domain([2, 2])
    A_base = marginal_operator(domain, [(0,)])
    # Duplicate row
    A_redundant = np.vstack([A_base, A_base[0:1]])
    p_star = np.array([0.3, 0.2, 0.3, 0.2])
    b = A_redundant @ p_star

    w = IntervalWorkload.from_exact(A_redundant, b, domain=domain)
    c = np.array([1.0, 1.0, 0.0, 0.0])  # P(X0 = 0)
    res = interval_structural_bounds(w, c)

    assert res.is_valid
    assert res.lower == pytest.approx(0.5)
    assert res.upper == pytest.approx(0.5)
    assert res.ambiguity == pytest.approx(0.0)


def test_asymmetric_intervals():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    p_star = np.array([0.25, 0.25, 0.25, 0.25])
    b = evaluate_workload(A, p_star)

    lower = b - np.array([0.01, 0.05, 0.02, 0.04])
    upper = b + np.array([0.06, 0.01, 0.03, 0.02])

    w = IntervalWorkload(A=A, lower=lower, upper=upper, domain=domain)
    c = state_indicator_functional(domain, (0, 0))
    res = interval_structural_bounds(w, c)

    assert res.is_valid
    assert res.ambiguity > 0.0


def test_constant_structural_functional():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,)])
    p_star = domain.uniform_pmf()
    b = evaluate_workload(A, p_star)

    w = IntervalWorkload.from_exact(A, b, domain=domain)

    # Constant functional: c = 3.5 * 1
    c_const = np.full(domain.num_states, 3.5)
    res = interval_structural_bounds(w, c_const)

    assert res.is_valid
    assert res.lower == pytest.approx(3.5)
    assert res.upper == pytest.approx(3.5)
    assert res.ambiguity == pytest.approx(0.0)


def test_already_identified_functional():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,)])  # Observes P(X0=0), P(X0=1)
    p_star = np.array([0.4, 0.2, 0.1, 0.3])
    b = evaluate_workload(A, p_star)

    w = IntervalWorkload.from_exact(A, b, domain=domain)

    # Functional in the row span of A: S(p) = P(X0 = 0) = p(0,0) + p(0,1)
    c = np.array([1.0, 1.0, 0.0, 0.0])
    res = interval_structural_bounds(w, c)

    assert res.is_valid
    assert res.lower == pytest.approx(0.6)
    assert res.upper == pytest.approx(0.6)
    assert res.ambiguity == pytest.approx(0.0)


def test_three_case_benchmark_reproducibility():
    """Verify that Experiment 01 executes and passes all mathematical verifications."""
    import sys
    from pathlib import Path

    exp_dir = Path(__file__).resolve().parent.parent / "experiments"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))

    import importlib
    exp01 = importlib.import_module("01_interval_identification")
    results = exp01.run_benchmark()

    verifs = results["verifications"]
    assert verifs["case_a_positive_structural_ambiguity"]
    assert verifs["case_b_exact_zero_ambiguity"]
    assert verifs["case_b_interval_positive_ambiguity"]
    assert verifs["case_c_monotonic_widening"]
    assert verifs["case_c_strictly_greater_ambiguity"]
    assert verifs["all_witnesses_valid"]



def _ellipsoid_witness():
    from private_structural_identification.workloads import marginal_operator as _marginal
    domain = Domain([2, 2, 2])
    A = _marginal(domain, [(0, 1), (1, 2)])
    p = np.array([0.2, 0.05, 0.1, 0.15, 0.05, 0.2, 0.1, 0.15])
    return domain, A, p, np.eye(8)[0]


def test_least_squares_projection_recovers_attainable_workload():
    from private_structural_identification.bounds import workload_least_squares_projection
    _, A, p, _ = _ellipsoid_witness()
    projected = workload_least_squares_projection(A, A @ p)
    assert projected.min() >= 0 and projected.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(A @ projected, A @ p, atol=1e-6)


def test_ellipsoid_bounds_shrink_to_identified_interval():
    from private_structural_identification.bounds import ellipsoid_structural_bounds
    from private_structural_identification.uncertainty import EllipsoidWorkload
    domain, A, p, c = _ellipsoid_witness()
    exact = linear_structural_interval(WorkloadPolytope(A, A @ p, domain=domain), c)
    tight = ellipsoid_structural_bounds(EllipsoidWorkload(A, A @ p, 1e-10 * np.eye(A.shape[0]), 1.0), c)
    assert tight.success
    assert tight.lower == pytest.approx(exact.lower, abs=1e-4)
    assert tight.upper == pytest.approx(exact.upper, abs=1e-4)
    wide = ellipsoid_structural_bounds(EllipsoidWorkload(A, A @ p, 1e-4 * np.eye(A.shape[0]), 9.0), c)
    assert wide.lower <= tight.lower + 1e-7 and wide.upper >= tight.upper - 1e-7


def test_ellipsoid_workload_rejects_invalid_shape_matrix():
    from private_structural_identification.uncertainty import EllipsoidWorkload
    _, A, p, _ = _ellipsoid_witness()
    k = A.shape[0]
    with pytest.raises(ValueError):
        EllipsoidWorkload(A, A @ p, -np.eye(k), 1.0)
    with pytest.raises(ValueError):
        EllipsoidWorkload(A, A @ p, np.eye(k + 1), 1.0)
    with pytest.raises(ValueError):
        EllipsoidWorkload(A, A @ p, np.eye(k), 0.0)


def test_plugin_identified_interval_matches_exact_interval_when_feasible():
    from private_structural_identification.bounds import plugin_identified_interval
    domain, A, p, c = _ellipsoid_witness()
    exact = linear_structural_interval(WorkloadPolytope(A, A @ p, domain=domain), c)
    lower, upper, fitted = plugin_identified_interval(A, A @ p, c)
    assert lower == pytest.approx(exact.lower, abs=1e-7)
    assert upper == pytest.approx(exact.upper, abs=1e-7)
    assert fitted.min() >= 0 and fitted.sum() == pytest.approx(1.0)


def test_plugin_identified_interval_handles_infeasible_workload():
    from private_structural_identification.bounds import plugin_identified_interval
    _, A, p, c = _ellipsoid_witness()
    noisy = A @ p + np.array([0.03, -0.02, 0.01, 0.0, -0.04, 0.02, 0.0, 0.01])
    lower, upper, fitted = plugin_identified_interval(A, noisy, c)
    assert 0.0 <= lower <= upper <= 1.0
    assert np.isclose(fitted.sum(), 1.0)
