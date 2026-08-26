from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.domains import Domain
from private_structural_identification.functionals import (
    finite_group_integrity_functional,
    state_indicator_functional,
    total_variation_distance,
)


def test_finite_group_integrity_functional_xor():
    # 2 binary inputs + 1 target = 3 variables
    domain = Domain([2, 2, 2], variable_names=["x0", "x1", "y"])
    # c is indicator for y == (x0 + x1) % 2
    c = finite_group_integrity_functional(domain, shift=0)
    assert c.shape == (8,)

    # Exactly 4 states satisfy XOR
    # (0,0,0), (0,1,1), (1,0,1), (1,1,0)
    expected_indices = [
        domain.state_to_index((0, 0, 0)),
        domain.state_to_index((0, 1, 1)),
        domain.state_to_index((1, 0, 1)),
        domain.state_to_index((1, 1, 0)),
    ]
    expected_c = np.zeros(8)
    for idx in expected_indices:
        expected_c[idx] = 1.0

    assert np.array_equal(c, expected_c)


def test_state_indicator_functional():
    domain = Domain([2, 3])
    c = state_indicator_functional(domain, (1, 2))
    assert c.shape == (6,)
    idx = domain.state_to_index((1, 2))
    assert c[idx] == 1.0
    assert np.sum(c) == 1.0


def test_total_variation_distance():
    p1 = np.array([0.5, 0.5])
    p2 = np.array([1.0, 0.0])
    assert total_variation_distance(p1, p2) == pytest.approx(0.5)
    assert total_variation_distance(p1, p1) == pytest.approx(0.0)
