from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.domains import Domain
from private_structural_identification.workloads import (
    canonical_workload_scopes,
    evaluate_workload,
    marginal_operator,
)


def test_canonical_workload_scopes():
    scopes_int = canonical_workload_scopes(3, max_order=2)
    assert scopes_int == [(0,), (1,), (2,), (0, 1), (0, 2), (1, 2)]

    scopes_str = canonical_workload_scopes(["a", "b"], max_order=2)
    assert scopes_str == [("a",), ("b",), ("a", "b")]

    with pytest.raises(ValueError):
        canonical_workload_scopes(2, max_order=0)
    with pytest.raises(ValueError):
        canonical_workload_scopes(2, max_order=3)


def test_marginal_operator_correctness_and_evaluation():
    # 3 binary variables: 8 states
    domain = Domain([2, 2, 2], variable_names=["x0", "x1", "x2"])
    scopes = [(0,), (1,), (0, 1)]

    A = marginal_operator(domain, scopes)
    # Shapes: (2 + 2 + 4, 8) = (8, 8)
    assert A.shape == (8, 8)

    # Uniform PMF: each state has probability 1/8
    p_unif = domain.uniform_pmf()
    b = evaluate_workload(A, p_unif)

    # Marginals for uniform distribution:
    # 1-way marginals: [0.5, 0.5, 0.5, 0.5]
    # 2-way marginals: [0.25, 0.25, 0.25, 0.25]
    expected_b = np.array([0.5, 0.5, 0.5, 0.5, 0.25, 0.25, 0.25, 0.25])
    assert np.allclose(b, expected_b)


def test_marginal_operator_exact_joint_decomposition():
    # Domain with cardinalities 2, 3
    domain = Domain([2, 3], variable_names=["X", "Y"])
    # Full joint scope
    A_joint = marginal_operator(domain, [(0, 1)])
    # The joint marginal operator on full scope is the identity matrix
    assert A_joint.shape == (6, 6)
    assert np.array_equal(A_joint, np.eye(6))

    # A custom PMF
    p_custom = domain.normalize_pmf(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]))
    b_joint = evaluate_workload(A_joint, p_custom)
    assert np.allclose(b_joint, p_custom)


def test_workload_error_handling():
    domain = Domain([2, 2])
    with pytest.raises(ValueError):
        marginal_operator(domain, [])
    with pytest.raises(ValueError):
        marginal_operator(domain, [()])
    with pytest.raises(ValueError):
        marginal_operator(domain, [(0, 0)])

    A = np.eye(4)
    with pytest.raises(ValueError):
        evaluate_workload(A, np.ones(5))
