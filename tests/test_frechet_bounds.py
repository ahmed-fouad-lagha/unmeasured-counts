"""Independent check of the identification LP against a closed form.

Dobra and Fienberg (PNAS 2000; Stat. J. UN ECE 2001, Theorem 1): when the released
marginals are the minimal sufficient statistics of a decomposable model, the sharp
bounds on a full-table cell are
    upper = min over released marginals of the cell's margin,
    lower = max(0, sum of the cell's clique margins - sum of its separator margins).
An MST release is a spanning tree of two-way marginals, which is decomposable; in a tree
the separators are the vertices, each counted (degree - 1) times. The bounds are linear
consequences of x >= 0, so they also bound the LP relaxation and must equal our LP.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from private_structural_identification.factored import FactoredWorkload

CARDS = (2, 3, 2, 3, 2)
TREES = {
    "chain": [(0, 1), (1, 2), (2, 3), (3, 4)],
    "star": [(0, 1), (0, 2), (0, 3), (0, 4)],
    "mixed": [(0, 1), (1, 2), (1, 3), (3, 4)],
}


def _proportions(seed, kind):
    """'smooth' and 'sparse' Dirichlet tables, and 'concentrated' tables with 0.85 of the
    mass on one cell. Its lower bound is then at least 0.85 - 0.15 * 3 > 0 (a five-vertex
    tree has sum(degree - 1) = 3), so the lower-bound half of the check is not vacuous."""
    rng = np.random.default_rng(seed)
    size = int(np.prod(CARDS))
    if kind == "concentrated":
        p = 0.15 * rng.dirichlet(np.full(size, 1.0))
        p[rng.integers(size)] += 0.85
    else:
        p = rng.dirichlet(np.full(size, 0.3 if kind == "sparse" else 2.0))
    return p.reshape(CARDS)


def _margin(p, scope):
    return p.sum(axis=tuple(v for v in range(p.ndim) if v not in scope))


def _closed_form(p, tree, cell):
    degree = np.bincount(np.ravel(tree), minlength=len(CARDS))
    edges = [_margin(p, e)[tuple(cell[v] for v in e)] for e in tree]
    vertices = [(degree[v] - 1) * _margin(p, (v,))[cell[v]] for v in range(len(CARDS))]
    return max(0.0, sum(edges) - sum(vertices)), min(edges)


@pytest.mark.parametrize("tree_name", list(TREES))
@pytest.mark.parametrize("seed,kind", [(0, "smooth"), (1, "sparse"), (2, "concentrated"),
                                       (3, "concentrated")])
def test_lp_matches_dobra_fienberg_on_every_cell(tree_name, seed, kind):
    tree, p = TREES[tree_name], _proportions(seed, kind)
    positive = 0
    for cell in itertools.product(*(range(c) for c in CARDS)):
        table = np.zeros(CARDS)
        table[cell] = 1.0
        model = FactoredWorkload(CARDS, tree, tuple(range(len(CARDS))), table)
        b = model.workload(model.clique_marginals_of_joint(p.ravel()))
        low, high = model.identified_interval(b)
        expected = _closed_form(p, tree, cell)
        assert low == pytest.approx(expected[0], abs=1e-7), (tree_name, cell)
        assert high == pytest.approx(expected[1], abs=1e-7), (tree_name, cell)
        positive += expected[0] > 1e-6
    if kind == "concentrated":  # the lower-bound half of the check is not vacuous
        assert positive >= 1
