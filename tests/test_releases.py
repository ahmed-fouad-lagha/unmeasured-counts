"""MST as distributed with Private-PGM: privacy conversion and output structure."""
from __future__ import annotations

import numpy as np
import pytest

from unmeasured_counts.releases import cdp_delta, cdp_rho, random_tree, run_mst, run_tree

CARDS = (2, 3, 2, 3)


def test_cdp_conversion_is_valid_and_tighter_than_the_standard_bound():
    for eps in (0.1, 1.0, 10.0):
        rho = cdp_rho(eps, 1e-9)
        assert cdp_delta(rho, eps) <= 1e-9 * (1 + 1e-9)
        # Standard bound: eps = rho + 2 sqrt(rho log(1/delta)).
        root = (-2 * np.sqrt(np.log(1e9)) + np.sqrt(4 * np.log(1e9) + 4 * eps)) / 2
        assert rho >= root ** 2


def test_run_mst_returns_a_spanning_tree_on_the_compressed_domain():
    rng = np.random.default_rng(0)
    records = np.stack([rng.integers(c, size=5000) for c in CARDS], axis=1)
    release = run_mst(records, CARDS, epsilon=5.0, delta=1e-9, rng=np.random.default_rng(0),
                      selection_iterations=200)
    assert len(release.edges) == len(CARDS) - 1
    seen = {release.edges[0][0]}
    for _ in range(len(CARDS)):
        for a, b in release.edges:
            if a in seen or b in seen:
                seen |= {a, b}
    assert seen == set(range(len(CARDS)))
    cc = release.compression.cardinalities
    assert [y.size for y in release.twoway] == [cc[a] * cc[b] for a, b in release.edges]


def test_random_tree_spans_the_attributes():
    for seed in range(50):
        d = 2 + seed % 9
        edges = random_tree(d, np.random.default_rng(seed))
        component = list(range(d))
        for a, b in edges:
            assert a < b and component[a] != component[b]  # no cycle
            component = [component[a] if c == component[b] else c for c in component]
        assert len(edges) == d - 1 and len(set(component)) == 1


@pytest.mark.parametrize("cards, edges", [
    ((60, 80, 60), ((0, 1), (1, 2))),  # 9,600 noise draws
    ((20, 20, 20, 60), ((0, 1, 2), (2, 3))),  # a larger scope; 9,200
])
def test_run_tree_adds_noise_of_the_full_budget_to_the_given_tables(cards, edges):
    rng = np.random.default_rng(0)
    records = np.stack([rng.integers(c, size=500) for c in cards], axis=1)
    release = run_tree(records, cards, edges, 1.0, 1e-9, rng)
    exact = np.concatenate([np.histogramdd(records[:, e], [range(cards[v] + 1) for v in e])[0].ravel()
                            for e in edges])
    noise = release.twoway_vector - exact
    sigma = release.twoway_stddev
    assert sigma == np.sqrt(2 / (2 * release.rho)) and release.rho == cdp_rho(1.0, 1e-9)
    assert abs(noise.std() / sigma - 1) < 0.05 and abs(noise.mean()) < 0.05 * sigma
