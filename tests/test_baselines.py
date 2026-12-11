from __future__ import annotations

import numpy as np

from private_structural_identification.baselines import (
    cell_interval,
    local_box_interval,
    local_scopes,
    release_rows,
)
from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.domains import Domain
from private_structural_identification.sampling import box_confidence_region
from private_structural_identification.workloads import marginal_operator


def test_cell_interval_covers_at_the_nominal_level():
    rng = np.random.default_rng(0)
    n, scale, truth, reps = 400, 0.02, 0.13, 4000
    counts = rng.binomial(n, truth, size=reps)
    misses = 0
    for count in counts:
        lo, up = cell_interval(count / n + rng.laplace(0, scale), n, scale)
        misses += not (lo <= truth <= up)
    assert misses / reps <= 0.05 + 3 * np.sqrt(0.05 * 0.95 / reps)


def test_local_scopes_and_rows():
    scopes = [(0,), (1,), (2,), (0, 1), (1, 2), (0, 2)]
    assert local_scopes(scopes, (2, 0)) == [0, 2, 5]
    assert release_rows((2, 3, 2), scopes)[4] == slice(2 + 3 + 2 + 6, 2 + 3 + 2 + 6 + 6)


def test_local_box_equals_box_cp_when_every_scope_is_local():
    cards, scopes = (2, 3, 2), [(0,), (1,), (2,), (1, 0), (2, 1)]
    domain = Domain(cards)
    A = marginal_operator(domain, scopes)
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(domain.num_states))
    release = A @ p + rng.laplace(0, 0.01, A.shape[0])
    table = rng.random((3, 2, 2))  # target over (1, 2, 0), deliberately unsorted
    c = np.transpose(table, (2, 0, 1)).ravel()
    box = interval_structural_bounds(box_confidence_region(
        A, release, 1000, 0.01, sampling_bound="clopper_pearson", domain=domain), c)
    lo, up, failed = local_box_interval(cards, scopes, release, (1, 2, 0), table, 1000, 0.01)
    assert not failed
    assert np.isclose(lo, box.lower, atol=1e-9) and np.isclose(up, box.upper, atol=1e-9)


def test_local_box_contains_the_identified_interval_of_the_full_workload():
    cards, scopes = (2, 3, 2, 2), [(0,), (1,), (2,), (3,), (0, 1), (1, 2), (2, 3), (0, 3)]
    domain = Domain(cards)
    A = marginal_operator(domain, scopes)
    rng = np.random.default_rng(2)
    p = rng.dirichlet(np.ones(domain.num_states))
    table = np.zeros((2, 3, 2))
    table[1, 2, 0] = 1.0  # target over (0, 1, 2)
    c = np.broadcast_to(table[..., None], (2, 3, 2, 2)).ravel()
    from scipy.optimize import linprog
    A_eq, b_eq = np.vstack((A, np.ones((1, A.shape[1])))), np.r_[A @ p, 1.0]
    id_low = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    id_up = -linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    lo, up, failed = local_box_interval(cards, scopes, A @ p, (0, 1, 2), table, 10**9, 1e-9)
    assert not failed and lo <= id_low + 1e-6 and up >= id_up - 1e-6
