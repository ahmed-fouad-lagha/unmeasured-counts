from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.domains import Domain


def test_deterministic_domain_enumeration():
    cardinalities = [2, 2, 2, 2]
    domain = Domain(cardinalities=cardinalities, variable_names=["x0", "x1", "x2", "y"])

    assert domain.num_states == 16
    assert domain.num_variables == 4
    assert domain.states.shape == (16, 4)

    # First and last states in deterministic lexicographical order
    assert tuple(domain.states[0]) == (0, 0, 0, 0)
    assert tuple(domain.states[-1]) == (1, 1, 1, 1)

    # Bidirectional state-index mappings
    for idx, state in enumerate(domain.states):
        t_state = tuple(state)
        assert domain.state_to_index(t_state) == idx
        assert domain.index_to_state(idx) == t_state


def test_heterogeneous_domain_enumeration():
    cardinalities = [2, 3, 4]
    domain = Domain(cardinalities=cardinalities)

    assert domain.num_states == 24
    assert domain.num_variables == 3
    assert domain.cardinalities == (2, 3, 4)

    for idx, state in enumerate(domain.states):
        t_state = tuple(state)
        assert domain.state_to_index(t_state) == idx
        assert domain.index_to_state(idx) == t_state


def test_pmf_normalization_and_validation():
    domain = Domain([2, 2])
    assert domain.num_states == 4

    p_unif = domain.uniform_pmf()
    assert np.allclose(p_unif, 0.25)
    assert domain.validate_pmf(p_unif)

    # Invalid: negative entry
    p_neg = np.array([0.5, 0.6, -0.1, 0.0])
    assert not domain.validate_pmf(p_neg)

    # Invalid: sum != 1
    p_unnormalized = np.array([1.0, 2.0, 3.0, 4.0])
    assert not domain.validate_pmf(p_unnormalized)

    # Normalization produces valid PMF
    p_norm = domain.normalize_pmf(p_unnormalized)
    assert domain.validate_pmf(p_norm)
    assert np.isclose(np.sum(p_norm), 1.0)
    assert np.all(p_norm >= 0.0)


def test_domain_error_handling():
    with pytest.raises(ValueError):
        Domain([])
    with pytest.raises(ValueError):
        Domain([2, 0])
    with pytest.raises(ValueError):
        Domain([2, 2], variable_names=["a"])
    with pytest.raises(ValueError):
        Domain([2, 2], variable_names=["a", "a"])
    with pytest.raises(ValueError):
        Domain([2, 2]).normalize_pmf(np.array([-1.0, -1.0, 0.0, 0.0]))
