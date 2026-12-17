"""Certificates: exact dual feasibility, optimality of the direction, and coverage."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from private_structural_identification.certificates import (
    Directions,
    box_interval,
    certify,
    fission,
    fold,
    project_to_cone,
    shortest_optimal_direction,
)
from private_structural_identification.junction_tree import CountLP

CARDS = (2, 3, 2, 3)
TREE = [(0, 1), (1, 2), (2, 3)]
TARGET_SCOPE = (0, 2, 3)  # unmeasured: no released scope contains it


def _setup(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(int(np.prod(CARDS)), 0.8))
    records = np.stack(np.unravel_index(rng.choice(p.size, size=n, p=p), CARDS), axis=1)
    target = np.zeros((2, 2, 3))
    target[1, 0, 2] = 1.0
    model = CountLP(CARDS, TREE, TARGET_SCOPE, target)
    counts = model.clique_counts(records)
    return model, counts, model.A @ counts


def _on_every_cell(model, w):
    """(A^T w)(x) - c(x) for every full-domain cell x, by enumeration."""
    values = []
    for x in itertools.product(*(range(c) for c in CARDS)):
        point = np.zeros(CARDS)
        point[x] = 1.0
        mu = model.clique_tables_of_joint(point)
        values.append(w @ (model.A @ mu) - model.c @ mu)
    return np.array(values)


def test_fold_makes_any_direction_exactly_dual_feasible():
    model, _, _ = _setup()
    rng = np.random.default_rng(1)
    for _ in range(5):
        w = rng.normal(size=model.k)
        assert _on_every_cell(model, fold(model, w, upper=True)).min() >= -1e-12
        assert _on_every_cell(model, fold(model, w, upper=False)).max() <= 1e-12


def test_shortest_optimal_direction_matches_the_full_table_problem():
    """Junction-tree answer vs the same problem written over every cell of the full table."""
    import cvxpy as cp

    model, counts, b = _setup()
    low, up = model.identified_interval(b)
    d = shortest_optimal_direction(model, counts)
    scale = float(b.max())
    assert d.upper @ b == pytest.approx(up, abs=1e-6 * scale)
    assert d.lower @ b == pytest.approx(low, abs=1e-6 * scale)
    cells = list(itertools.product(*(range(c) for c in CARDS)))
    rows, target = [], []
    for x in cells:
        point = np.zeros(CARDS)
        point[x] = 1.0
        mu = model.clique_tables_of_joint(point)
        rows.append(model.A @ mu)
        target.append(model.c @ mu)
    rows, target = np.array(rows), np.array(target)
    for direction, sign, value in ((d.upper, 1.0, up), (d.lower, -1.0, low)):
        w = cp.Variable(model.k)
        cp.Problem(cp.Minimize(cp.sum_squares(w)),
                   [sign * (rows @ w - target) >= 0, sign * (b @ w - value) <= 1e-7 * scale]).solve(
            solver="CLARABEL")
        assert np.linalg.norm(direction) == pytest.approx(np.linalg.norm(w.value), rel=1e-4, abs=1e-6)


@pytest.mark.parametrize("method", ["oracle", "data-free", "fission"])
def test_certificates_cover_the_identified_interval(method):
    model, counts, b = _setup()
    low_id, up_id = model.identified_interval(b)
    sigma, reps, rng = 40.0, 400, np.random.default_rng(3)
    fixed = {"oracle": shortest_optimal_direction(model, counts),
             "data-free": shortest_optimal_direction(model, model.uniform_tables())}
    covered = 0
    for _ in range(reps):
        y = b + rng.normal(0.0, sigma, b.size)
        if method == "fission":
            f, g, _, sd_g = fission(y, sigma, 3.0, rng)
            d = shortest_optimal_direction(model, project_to_cone(model, f))
            low, high = certify(d, g, sd_g)
        else:
            low, high = certify(fixed[method], y, sigma)
        covered += low <= low_id + 1e-6 and high >= up_id - 1e-6
    # Nominal >= 0.95; allow 4 binomial standard errors.
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)


def test_box_covers_and_certify_uses_alpha_over_two():
    model, _, b = _setup()
    low_id, up_id = model.identified_interval(b)
    low, high = box_interval(model, b, 1e-9)
    assert low <= low_id + 1e-4 and high >= up_id - 1e-4
    d = Directions(np.ones(model.k), np.ones(model.k))
    low, high = certify(d, np.zeros(model.k), 1.0, alpha=0.05)
    assert high == pytest.approx(1.959964 * np.sqrt(model.k), rel=1e-5)
