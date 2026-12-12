from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.count_certificates import (
    box_count_interval,
    count_endpoints,
    smallest_scope_rows,
)
from private_structural_identification.factored import (
    FactoredWorkload,
    factored_noise_aware_directions,
)
from private_structural_identification.releases import cdp_delta, cdp_rho, run_mst
from private_structural_identification.sampling import JointSamplingPrivacyBudget

CARDS = (2, 3, 2, 3)
TREE = [(0, 1), (1, 2), (2, 3)]
PRIVACY_ONLY = JointSamplingPrivacyBudget.finite_population(0.05)


def _records(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(int(np.prod(CARDS)), 0.8))
    cells = rng.choice(p.size, size=n, p=p)
    return np.stack(np.unravel_index(cells, CARDS), axis=1)


def _counts(records, scope):
    shape = tuple(CARDS[v] for v in scope)
    return np.bincount(np.ravel_multi_index(tuple(records[:, v] for v in scope), shape),
                       minlength=int(np.prod(shape))).astype(float)


def _model():
    table = np.zeros((2, 2, 3))
    table[1, 0, 2] = 1.0
    return FactoredWorkload(CARDS, TREE, (0, 2, 3), table)


def test_release_rows_line_up_with_model_rows():
    records = _records()
    model = _model()
    exact = np.concatenate([_counts(records, e) for e in TREE])
    assert np.allclose(model.workload(model.clique_marginals_of_records(records)) * len(records), exact)


def test_cdp_conversion_is_valid_and_tighter_than_the_standard_bound():
    for eps in (0.1, 1.0, 10.0):
        rho = cdp_rho(eps, 1e-9)
        assert cdp_delta(rho, eps) <= 1e-9 * (1 + 1e-9)
        root = (-2 * np.sqrt(np.log(1e9)) + np.sqrt(4 * np.log(1e9) + 4 * eps)) / 2
        assert rho >= root ** 2


@pytest.mark.parametrize("reference", ["oracle", "uniform"])
def test_count_certificate_covers(reference):
    records = _records()
    n = len(records)
    model = _model()
    truth = model.clique_marginals_of_records(records)
    low_id, up_id = model.identified_interval(model.workload(truth))
    low_id, up_id = n * low_id, n * up_id
    sigma = 40.0
    fold = smallest_scope_rows(model)
    ref = truth if reference == "oracle" else model.clique_marginals_of_product(
        [np.full(c, 1.0 / c) for c in CARDS])
    pair = factored_noise_aware_directions(model, n, sigma / n, ref, budget=PRIVACY_ONLY,
                                           noise="gaussian", fold_rows=fold).dual_pair
    exact = np.concatenate([_counts(records, e) for e in TREE])
    rng = np.random.default_rng(1)
    covered = 0
    reps = 600
    for _ in range(reps):
        y = exact + rng.normal(0, sigma, exact.size)
        low, high = count_endpoints([pair], fold, y, sigma)
        covered += (low <= low_id + 1e-6) and (high >= up_id - 1e-6)
    # Expected >= 0.95; 4 standard errors of slack.
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)


def test_box_count_interval_contains_identified_interval_without_noise():
    records = _records()
    model = _model()
    truth = model.clique_marginals_of_records(records)
    low_id, up_id = (len(records) * v for v in model.identified_interval(model.workload(truth)))
    exact = np.concatenate([_counts(records, e) for e in TREE])
    low, high, failed = box_count_interval(model, exact, 1e-9)
    assert not failed
    assert low <= low_id + 1e-6 and high >= up_id - 1e-6
    assert high - low == pytest.approx(up_id - low_id, abs=1e-4)


def test_run_mst_returns_a_spanning_tree_on_the_compressed_domain():
    records = _records(5000)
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


def test_empty_count_box_returns_the_trivial_count_range():
    model = _model()
    k = model.k
    low, high, failed = model.interval_over_box(np.full(k, 10.0), np.full(k, 5.0), total=None)
    assert failed and low == 0.0 and high == np.inf
