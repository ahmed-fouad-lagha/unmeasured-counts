"""The identification LP: release layout, and an independent closed form.

Dobra and Fienberg (PNAS 2000; Stat. J. UN ECE 2001, Theorem 1): when the released
marginals are the minimal sufficient statistics of a decomposable model, the sharp bounds
on a full-table cell are min over released marginals of the cell's margin (upper) and
max(0, sum of clique margins - sum of separator margins) (lower). An MST release is a
spanning tree of two-way marginals, which is decomposable; in a tree the separators are
the vertices, each counted (degree - 1) times. The bounds follow from x >= 0 alone, so
they also hold for real-valued histograms and must equal the LP.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from unmeasured_counts import junction_tree
from unmeasured_counts.junction_tree import CountLP, prune_scopes

CARDS = (2, 3, 2, 3, 2)
TREES = {
    "chain": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "star": [(0, 1), (0, 2), (0, 3), (0, 4)],
    "mixed": [(0, 1), (1, 2), (1, 3), (3, 4)],
}


def _table(seed, kind):
    """'smooth' and 'sparse' Dirichlet tables; 'concentrated' ones with 85% of the
    counts in one cell, whose lower bound is then positive (0.85 - 0.15 * 3 > 0 for a
    five-vertex tree), so the lower-bound half of the check is not vacuous; and
    'wide-range' ones like the cone projections of the experiments: counts up to 1e5
    next to cells of 1e-12 to 1e-8."""
    rng = np.random.default_rng(seed)
    size = int(np.prod(CARDS))
    if kind == "wide-range":
        t = 1e5 * rng.dirichlet(np.full(size, 0.5))
        tiny = rng.random(size) < 0.4
        t[tiny] = 10.0 ** rng.uniform(-12, -8, tiny.sum())
        return t.reshape(CARDS)
    if kind == "concentrated":
        p = 0.15 * rng.dirichlet(np.ones(size))
        p[rng.integers(size)] += 0.85
    else:
        p = rng.dirichlet(np.full(size, 0.3 if kind == "sparse" else 2.0))
    return 1000.0 * p.reshape(CARDS)


def _margin(t, scope):
    return t.sum(axis=tuple(v for v in range(t.ndim) if v not in scope))


def _closed_form(t, tree, cell):
    degree = np.bincount(np.ravel(tree), minlength=len(CARDS))
    edges = [_margin(t, e)[tuple(cell[v] for v in e)] for e in tree]
    vertices = [(degree[v] - 1) * _margin(t, (v,))[cell[v]] for v in range(len(CARDS))]
    return max(0.0, sum(edges) - sum(vertices)), min(edges)


@pytest.mark.parametrize("tree_name", list(TREES))
@pytest.mark.parametrize("seed,kind", [(0, "smooth"), (1, "sparse"), (2, "concentrated"),
                                       (3, "concentrated"), (4, "wide-range"), (5, "wide-range")])
def test_identified_interval_matches_dobra_fienberg(tree_name, seed, kind):
    """Both forms of the LP: from the marginals b, and shifted by the tables."""
    tree, t = TREES[tree_name], _table(seed, kind)
    positive = 0
    for cell in itertools.product(*(range(c) for c in CARDS)):
        target = np.zeros(CARDS)
        target[cell] = 1.0
        model = CountLP(CARDS, tree, tuple(range(len(CARDS))), target)
        tables = model.clique_tables_of_joint(t)
        expected = _closed_form(t, tree, cell)
        for low, high in (model.identified_interval(model.A @ tables), model.identified_interval_at(tables)):
            assert low == pytest.approx(expected[0], rel=1e-9, abs=1e-6), (tree_name, cell)
            assert high == pytest.approx(expected[1], rel=1e-9, abs=1e-6), (tree_name, cell)
        positive += expected[0] > 1e-3
    if kind == "concentrated":
        assert positive >= 1


def test_release_rows_are_the_marginal_counts_in_release_order():
    rng = np.random.default_rng(0)
    records = np.stack([rng.integers(c, size=500) for c in CARDS], axis=1)
    tree = TREES["mixed"]
    model = CountLP(CARDS, tree, (0, 4), np.ones((2, 2)))
    expected = np.concatenate([
        np.bincount(np.ravel_multi_index((records[:, a], records[:, b]), (CARDS[a], CARDS[b])),
                    minlength=CARDS[a] * CARDS[b]) for a, b in tree])
    assert np.array_equal(model.A @ model.clique_counts(records), expected)


def test_box_without_noise_is_the_identified_interval_and_empty_box_is_trivial():
    t = _table(0, "smooth")
    target = np.zeros((2, 2))
    target[1, 0] = 1.0
    model = CountLP(CARDS, TREES["chain"], (0, 4), target)
    b = model.A @ model.clique_tables_of_joint(t)
    assert model.interval_over_box(b, b) == pytest.approx(model.identified_interval(b), abs=1e-6)
    assert model.interval_over_box(b + 10, b - 10) == (0.0, np.inf)


def test_consistent_tables_repairs_small_inconsistency_and_keeps_consistent_tables():
    rng = np.random.default_rng(3)
    cards, scopes = (3, 2, 4, 3), [(0, 1), (1, 2), (2, 3), (0, 3)]
    model = CountLP(cards, scopes, (0, 2), np.ones((3, 4)))
    joint = rng.gamma(1.0, size=cards) * 100
    exact = model.clique_tables_of_joint(joint)
    assert np.allclose(model.consistent_tables(exact), exact, rtol=1e-12, atol=1e-9)
    noisy = exact * (1 + 1e-4 * rng.standard_normal(exact.size))
    fixed = model.consistent_tables(noisy)
    assert np.abs(model.M @ fixed).max() < 1e-9 * exact.max()
    assert fixed.min() >= 0
    assert np.abs(fixed - exact).max() < 1e-2 * exact.max()


@pytest.mark.parametrize("seed,kind", [(0, "smooth"), (4, "wide-range"), (5, "wide-range")])
def test_an_lp_that_reaches_the_time_limit_is_solved_without_crossover(monkeypatch, seed, kind):
    """Same values, and the same infeasible and unbounded cases, for every LP of CountLP."""
    t = _table(seed, kind)
    target = np.zeros((2, 3))
    target[1, 2] = 1.0
    model = CountLP(CARDS, TREES["chain"], (0, 3), target)
    tables = model.clique_tables_of_joint(t)
    b, some = model.A @ tables, model.scope_rows(0)

    def intervals():
        return [model.identified_interval(b), model.identified_interval_at(tables),
                model.identified_interval_at(model.uniform_tables()),
                model.interval_over_box(b - 5, b + 5), model.interval_over_box(b[some] - 5, b[some] + 5, some),
                model.interval_over_box(-b - 2, -b - 1),  # no table has negative cells
                model.interval_over_box(b[:0], b[:0], np.arange(0))]  # nothing is released

    expected = intervals()
    calls = []

    def stalled(*args, **kwargs):
        calls.append(kwargs["options"]["time_limit"])
        return junction_tree.OptimizeResult(status=1, success=False, fun=None, message="Time limit reached")

    monkeypatch.setattr(junction_tree, "linprog", stalled)
    for got, want in zip(intervals(), expected, strict=True):
        assert got == pytest.approx(want, rel=1e-7, abs=1e-5)
    assert len(calls) == 2 * len(expected)  # one attempt per end, then no crossover
    assert expected[-1][1] == np.inf and expected[-2] == (0.0, np.inf)
    presolves = []
    without_crossover = junction_tree._without_crossover

    def called_infeasible(*args, options, **kwargs):  # as presolve does for wide-ranging tables
        presolves.append(options["presolve"])
        result = without_crossover(*args, options=options, **kwargs)
        return junction_tree.OptimizeResult(status=2, success=False) if options["presolve"] else result

    monkeypatch.setattr(junction_tree, "_without_crossover", called_infeasible)
    assert model.identified_interval_at(tables) == pytest.approx(expected[1], rel=1e-7, abs=1e-5)
    assert presolves == [False, False]
    monkeypatch.setattr(junction_tree, "LP_TIME_LIMIT", 0.0)
    with pytest.raises(RuntimeError, match="Identification LP failed"):
        model.identified_interval(b)


@pytest.mark.parametrize("scopes, target, kept", [
    (TREES["chain"], (0, 2), [0, 1]),
    (TREES["chain"], (2,), [2]),  # one attribute: a table that contains it stays
    (TREES["star"], (0,), [3]),
    ([(0, 1), (1, 2), (0, 3, 4)], (0, 3), [2]),  # the target lies inside a released triple
    ([(0, 1, 2), (2, 3)], (0, 1, 3), [0, 1]),
    ([(0, 1, 3), (1, 2)], (0, 1, 2), [0, 1]),  # only the leaf (0, 1, 3) relates 0 and 1
    ([(0, 1), (2, 3)], (0, 2), [0, 1]),  # two components
    ([(0, 1), (2, 3)], (0, 1), [0]),
])
def test_pruning_keeps_every_table_that_bears_on_the_target(scopes, target, kept):
    assert prune_scopes(scopes, target) == kept
    counts = _table(3, "smooth")
    table = np.zeros(tuple(CARDS[v] for v in target))
    table[(1,) * len(target)] = 1.0
    ends = []
    for released in (scopes, [scopes[i] for i in kept]):
        model = CountLP(CARDS, released, target, table)
        ends.append(model.identified_interval(np.concatenate([_margin(counts, s).ravel() for s in released])))
    assert ends[0] == pytest.approx(ends[1], abs=1e-6)
