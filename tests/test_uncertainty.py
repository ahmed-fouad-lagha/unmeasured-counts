from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.domains import Domain
from private_structural_identification.uncertainty import IntervalWorkload


def test_interval_workload_construction_and_validation():
    A = np.array([[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0]])
    lower = np.array([0.2, 0.3])
    upper = np.array([0.5, 0.7])
    domain = Domain([2, 2])

    workload = IntervalWorkload(A=A, lower=lower, upper=upper, domain=domain)
    assert workload.num_queries == 2
    assert workload.num_variables == 4
    assert not workload.is_exact

    # Exact constructor
    exact_w = IntervalWorkload.from_exact(A, np.array([0.4, 0.6]), domain=domain)
    assert exact_w.is_exact
    np.testing.assert_allclose(exact_w.lower, exact_w.upper)

    # Symmetric constructor
    sym_w = IntervalWorkload.from_symmetric_margin(A, np.array([0.5, 0.5]), radius=0.1, domain=domain)
    np.testing.assert_allclose(sym_w.lower, np.array([0.4, 0.4]))
    np.testing.assert_allclose(sym_w.upper, np.array([0.6, 0.6]))


def test_interval_workload_invalid_inputs():
    A = np.eye(3)
    # lower > upper
    with pytest.raises(ValueError, match="exceeds upper bound"):
        IntervalWorkload(A=A, lower=np.array([0.5, 0.1, 0.0]), upper=np.array([0.4, 0.2, 0.1]))

    # dimension mismatch
    with pytest.raises(ValueError, match="shape"):
        IntervalWorkload(A=A, lower=np.array([0.1, 0.2]), upper=np.array([0.3, 0.4]))

    # NaN / Inf in lower
    with pytest.raises(ValueError, match="non-finite"):
        IntervalWorkload(A=A, lower=np.array([np.nan, 0.1, 0.1]), upper=np.array([0.5, 0.5, 0.5]))

    # NaN / Inf in upper
    with pytest.raises(ValueError, match="non-finite"):
        IntervalWorkload(A=A, lower=np.array([0.1, 0.1, 0.1]), upper=np.array([np.inf, 0.5, 0.5]))

    # Domain mismatch
    domain = Domain([2, 2])  # 4 states
    with pytest.raises(ValueError, match="domain states"):
        IntervalWorkload(A=A, lower=np.zeros(3), upper=np.ones(3), domain=domain)


def test_interval_nesting_predicate():
    A = np.eye(4)
    w_inner = IntervalWorkload(A=A, lower=np.array([0.2, 0.2, 0.2, 0.2]), upper=np.array([0.3, 0.3, 0.3, 0.3]))
    w_outer = IntervalWorkload(A=A, lower=np.array([0.1, 0.1, 0.1, 0.1]), upper=np.array([0.4, 0.4, 0.4, 0.4]))
    w_disjoint = IntervalWorkload(A=A, lower=np.array([0.35, 0.35, 0.35, 0.35]), upper=np.array([0.5, 0.5, 0.5, 0.5]))

    assert w_inner.is_nested_in(w_outer)
    assert not w_outer.is_nested_in(w_inner)
    assert not w_inner.is_nested_in(w_disjoint)


def test_verify_state():
    A = np.array([[1.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 1.0]])
    workload = IntervalWorkload(A=A, lower=np.array([0.4, 0.4]), upper=np.array([0.6, 0.6]))

    # Valid PMF
    p_valid = np.array([0.25, 0.25, 0.25, 0.25])
    is_valid, w_viol, n_res, min_p = workload.verify_state(p_valid)
    assert is_valid
    assert w_viol == pytest.approx(0.0)
    assert n_res == pytest.approx(0.0)
    assert min_p == pytest.approx(0.25)

    # Violating upper bound on query 0
    p_viol = np.array([0.7, 0.1, 0.1, 0.1])
    is_valid_bad, w_viol_bad, _, _ = workload.verify_state(p_viol)
    assert not is_valid_bad
    assert w_viol_bad == pytest.approx(0.2)
