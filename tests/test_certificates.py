"""Certificates: exact dual feasibility, optimality of the direction, and coverage."""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from unmeasured_counts.certificates import (
    Directions,
    box_interval,
    certify,
    endpoint_modulus,
    fission,
    fold,
    frechet_interval,
    intersect,
    project_to_cone,
    shortest_optimal_direction,
    shrink_reference,
    simultaneous_interval,
)
from unmeasured_counts.junction_tree import CountLP, prune_scopes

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


def test_endpoint_modulus_is_a_supremum_of_the_value_function():
    """kappa* times the radius when it is small; below that, and above U on random points
    of the ball, when it is large or when a released cell is zero."""
    model, counts, _ = _setup()
    kappa = np.linalg.norm(shortest_optimal_direction(model, counts).upper)
    assert endpoint_modulus(model, counts, 0.01) == pytest.approx(0.01 * kappa, rel=1e-3)
    rng = np.random.default_rng(3)
    joint = rng.dirichlet(np.full(int(np.prod(CARDS)), 0.8)) * 300
    joint = joint.reshape(CARDS)
    joint[0, 1] = 0.0  # a zero cell of the released scope (0, 1)
    for tables, radius in ((counts, 400.0), (model.clique_tables_of_joint(joint), 60.0)):
        b0, up = model.A @ tables, model.identified_interval_at(tables)[1]
        kappa = np.linalg.norm(shortest_optimal_direction(model, tables).upper)
        omega = endpoint_modulus(model, tables, radius)
        assert 0 < omega <= radius * kappa * (1 + 1e-6)
        for _ in range(20):
            other = model.clique_tables_of_joint(rng.dirichlet(np.full(joint.size, 0.5)) * tables[:6].sum())
            step = other - tables
            near = tables + step * min(1.0, radius / np.linalg.norm(model.A @ step))
            assert model.identified_interval_at(near)[1] - up <= omega + 1e-4
            assert np.linalg.norm(model.A @ near - b0) <= radius * (1 + 1e-9)


def test_simultaneous_interval_matches_its_primal_and_covers():
    import cvxpy as cp
    from scipy.stats import chi2

    model, _, b = _setup()
    cells = np.array(list(itertools.product(*(range(c) for c in CARDS))))
    full = np.array([[float(all(x[v] == q for v, q in zip(s, cell))) for x in cells]
                     for s in TREE for cell in np.ndindex(*(CARDS[v] for v in s))])
    normal = model.tree_constraints()
    rank = np.linalg.matrix_rank(full)
    assert model.k - len(normal) == rank and np.abs(normal @ full).max() < 1e-9
    low, up = model.identified_interval(b)
    rng = np.random.default_rng(4)
    sigma, covered = 10.0, 0
    for _ in range(40):
        y = b + sigma * rng.standard_normal(model.k)
        lo, hi = simultaneous_interval(model, y, sigma)
        covered += lo <= low + 1e-6 and hi >= up - 1e-6
    assert covered >= 38
    center = y - normal.T @ (normal @ y)
    mu = cp.Variable(model.N, nonneg=True)
    ball = [cp.norm(model.A @ mu - center) <= sigma * np.sqrt(chi2.isf(0.05, rank)), model.M @ mu == 0]
    assert hi == pytest.approx(cp.Problem(cp.Maximize(model.c @ mu), ball).solve(solver="CLARABEL"), rel=1e-4)


def test_shrink_reference_follows_the_product_or_the_split_and_keeps_coverage():
    model, _, b = _setup()
    pairs = [b[model.scope_rows(j)].reshape([CARDS[v] for v in s]) for j, s in enumerate(TREE)]
    oneway = [pairs[0].sum(1)] + [table.sum(0) for table in pairs]
    product = model.A @ model.product_tables(oneway)
    near = model.A @ shrink_reference(model, product, 1.0, 1.0, oneway)
    np.testing.assert_allclose(near, product, atol=1e-2)  # theta = 0: stays at the product
    far = model.A @ shrink_reference(model, b, 0.01, 0.01, oneway)
    np.testing.assert_allclose(far, b, atol=0.1)  # dependent table, precise f: stays at f
    low, up = model.identified_interval(b)
    rng = np.random.default_rng(6)
    sigma, covered = 10.0, 0
    for _ in range(200):
        noisy = [m + sigma * rng.standard_normal(m.size) for m in oneway]
        f, g, sd_f, sd_g = fission(b + sigma * rng.standard_normal(model.k), sigma, 3.0, rng)
        lo, hi = certify(shortest_optimal_direction(model, shrink_reference(model, f, sd_f, sigma, noisy)), g, sd_g)
        covered += lo <= low + 1e-6 and hi >= up - 1e-6
    assert covered / 200 > 0.95 - 3 * np.sqrt(0.95 * 0.05 / 200)


def test_product_tables_are_the_cliques_of_the_product():
    model, _, _ = _setup()
    rng = np.random.default_rng(5)
    shares = [rng.dirichlet(np.ones(c)) for c in CARDS]
    joint = 50 * np.einsum("a,b,c,d->abcd", *shares)
    np.testing.assert_allclose(model.product_tables([50 * p for p in shares]), model.clique_tables_of_joint(joint))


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


@pytest.mark.parametrize("scope", [(0, 2), (1, 3)])
def test_scopes_outside_the_subtree_shorten_the_direction_and_keep_the_interval(scope):
    _, _, b = _setup()
    target = np.zeros(tuple(CARDS[v] for v in scope))
    target[(0,) * len(scope)] = 1.0
    kept = prune_scopes(TREE, scope)
    assert len(kept) < len(TREE)
    full, subtree = CountLP(CARDS, TREE, scope, target), CountLP(CARDS, [TREE[i] for i in kept], scope, target)
    rows = np.concatenate([full.scope_rows(i) for i in kept])
    low, up = full.identified_interval(b)
    assert (low, up) == pytest.approx(subtree.identified_interval(b[rows]), abs=1e-6)
    joint = np.random.default_rng(7).dirichlet(np.full(int(np.prod(CARDS)), 0.8))
    shorter = shortest_optimal_direction(full, full.clique_tables_of_joint(joint))
    longer = shortest_optimal_direction(subtree, subtree.clique_tables_of_joint(joint))
    assert np.linalg.norm(shorter.upper) < 0.99 * np.linalg.norm(longer.upper)
    assert np.linalg.norm(shorter.lower) <= np.linalg.norm(longer.lower) * (1 + 1e-6)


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


@pytest.mark.parametrize("scopes, scope, cell", [
    ([(v,) for v in range(len(CARDS))], (0, 2), (1, 0)),  # one-way counts
    (TREE, (0, 2), (1, 0)),  # no released pair inside the target
    (TREE, (0, 2, 3), (1, 0, 1)),  # one, and an attribute on its own
    (TREE, (0, 1, 2), (1, 1, 0)),  # two that share an attribute
])
def test_frechet_interval_is_the_sharp_bound_of_the_parts_and_covers(scopes, scope, cell):
    joint = np.random.default_rng(8).dirichlet(np.full(int(np.prod(CARDS)), 0.8)).reshape(CARDS)
    joint[1, 1, 0, 1] += 2 * joint.sum()  # so that the lower bound of the target cell is positive
    joint *= 3000 / joint.sum()

    def margin(kept):
        return joint.sum(axis=tuple(v for v in range(len(CARDS)) if v not in kept)).ravel()

    b = np.concatenate([margin(s) for s in scopes])
    table = np.zeros([CARDS[v] for v in scope])
    table[cell] = 1.0
    inside = [s for s in scopes if set(s) <= set(scope)]
    parts = inside + [(v,) for v in scope if not any(v in s for s in inside)]
    model = CountLP(CARDS, parts, scope, table)  # the released tables outside the target are left out
    low, up = model.identified_interval(np.concatenate([margin(s) for s in parts]))
    assert low > 0
    assert frechet_interval(scopes, CARDS, scope, cell, b, 1e-9) == pytest.approx((low, up), abs=1e-4)
    rng, reps, sigma = np.random.default_rng(9), 2000, 30.0
    ends = np.array([frechet_interval(scopes, CARDS, scope, cell, b + sigma * rng.standard_normal(b.size), sigma)
                     for _ in range(reps)])
    covered = np.mean((ends[:, 0] <= low) & (ends[:, 1] >= up))
    assert covered >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)
    slack = low - ends[:, 0]  # the lower end is one Gaussian bound, exact at alpha / 2
    assert np.mean(slack < 0) == pytest.approx(0.025, abs=4 * np.sqrt(0.025 * 0.975 / reps))


def test_intersection_at_half_the_level_covers():
    model, tables, b = _setup()
    low_id, up_id = model.identified_interval(b)
    scope, cell = TARGET_SCOPE, (1, 0, 2)  # as in _setup
    rng, reps, sigma, covered = np.random.default_rng(12), 2000, 15.0, 0
    direction = shortest_optimal_direction(model, tables)
    for _ in range(reps):
        y = b + sigma * rng.standard_normal(model.k)
        parts = (certify(direction, y, sigma, 0.025), frechet_interval(TREE, CARDS, scope, cell, y, sigma, 0.025))
        low, high = intersect(*parts)
        assert (low, high) == (max(p[0] for p in parts), min(p[1] for p in parts))
        covered += low <= low_id + 1e-6 and high >= up_id - 1e-6
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)


def test_box_covers_and_certify_uses_alpha_over_two():
    model, _, b = _setup()
    low_id, up_id = model.identified_interval(b)
    low, high = box_interval(model, b, 1e-9)
    assert low <= low_id + 1e-4 and high >= up_id - 1e-4
    d = Directions(np.ones(model.k), np.ones(model.k))
    low, high = certify(d, np.zeros(model.k), 1.0, alpha=0.05)
    assert high == pytest.approx(1.959964 * np.sqrt(model.k), rel=1e-5)
