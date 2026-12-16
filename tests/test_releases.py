"""MST as distributed with Private-PGM: privacy conversion and output structure."""
from __future__ import annotations

import numpy as np

from private_structural_identification.releases import cdp_delta, cdp_rho, run_mst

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
