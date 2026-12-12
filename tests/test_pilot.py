from __future__ import annotations

import numpy as np
import pytest

from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.domains import Domain
from private_structural_identification.factored import FactoredWorkload
from private_structural_identification.pilot import (
    pilot_certificate,
    pilot_split,
    reference_from_release,
)
from private_structural_identification.sampling import box_bounds, box_confidence_region
from private_structural_identification.workloads import marginal_operator

CARDS = (2, 3, 2, 3)
SCOPES = [(0,), (1,), (2,), (3,), (1, 0), (2, 1), (3, 2), (0, 3)]
TARGET_SCOPE = (0, 2, 3)


@pytest.fixture
def instance():
    rng = np.random.default_rng(0)
    table = np.zeros((2, 2, 3))
    table[1, 0, 2] = 1.0
    model = FactoredWorkload(CARDS, SCOPES, TARGET_SCOPE, table)
    p = rng.dirichlet(np.full(int(np.prod(CARDS)), 0.7))
    return model, p


def test_pilot_split():
    assert pilot_split(1000, 0.1) == (100, 900)
    with pytest.raises(ValueError):
        pilot_split(5, 0.1)


def test_factored_box_matches_the_joint_box(instance):
    model, p = instance
    domain = Domain(CARDS)
    A = marginal_operator(domain, SCOPES)
    c = np.zeros(CARDS)
    c[1, :, 0, 2] = 1.0
    release = A @ p + np.random.default_rng(1).laplace(0, 0.01, A.shape[0])
    joint = interval_structural_bounds(box_confidence_region(
        A, release, 2000, 0.01, sampling_bound="clopper_pearson", domain=domain), c.ravel())
    lower, upper = box_bounds(release, 2000, 0.01, sampling_bound="clopper_pearson")
    lo, up, failed = model.interval_over_box(lower, upper)
    assert not failed
    assert lo == pytest.approx(joint.lower, abs=1e-8) and up == pytest.approx(joint.upper, abs=1e-8)


def test_reference_from_release_is_consistent(instance):
    model, p = instance
    mu = model.clique_marginals_of_joint(p)
    release = model.workload(mu) + np.random.default_rng(2).laplace(0, 0.02, model.k)
    reference = reference_from_release(model, release, np.sqrt(2) * 0.02, iterations=500)
    assert np.all(reference >= 0)
    for table in model.tables(reference):
        assert table.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.max(np.abs(model.M @ reference)) < 1e-6


def test_pilot_certificate_covers(instance):
    model, p = instance
    lo, up = model.identified_interval(model.workload(model.clique_marginals_of_joint(p)))
    n_pilot, n_cert = pilot_split(2000, 0.1)
    s_pilot, s_cert = 2 * len(SCOPES) / (n_pilot * 1.0), 2 * len(SCOPES) / (n_cert * 1.0)
    rng = np.random.default_rng(3)
    grid = np.indices(CARDS).reshape(len(CARDS), -1).T
    misses, reps = 0, 40
    for _ in range(reps):
        pilot = grid[rng.choice(len(p), size=n_pilot, p=p)]
        cert = grid[rng.choice(len(p), size=n_cert, p=p)]
        pilot_release = model.workload(model.clique_marginals_of_records(pilot)) + rng.laplace(
            0, s_pilot, model.k)
        cert_release = model.workload(model.clique_marginals_of_records(cert)) + rng.laplace(
            0, s_cert, model.k)
        low, high = pilot_certificate(model, pilot_release, cert_release, s_pilot, n_cert, s_cert)
        misses += not (low <= lo + 1e-8 and high >= up - 1e-8)
    assert misses <= 6  # nominal 5% of 40 is 2; allow binomial slack


def test_combined_certificate_covers_and_is_inside_both_parts(instance):
    from private_structural_identification.factored import (
        factored_intersected_endpoints,
        factored_noise_aware_directions,
    )
    from private_structural_identification.pilot import combined_certificate, half_budget

    model, p = instance
    n, scale = 4000, 0.004
    mu = model.clique_marginals_of_joint(p)
    pair = factored_noise_aware_directions(model, n, scale, mu).dual_pair
    id_low, id_up = model.identified_interval(model.workload(mu))
    rng = np.random.default_rng(3)
    for _ in range(30):
        counts = rng.multinomial(n, p) / n
        release = model.workload(model.clique_marginals_of_joint(counts)) + rng.laplace(0, scale, model.k)
        low, high = combined_certificate(model, [pair], release, n, scale)
        d_low, d_high = factored_intersected_endpoints(model, [pair], release, n, scale,
                                                       budget=half_budget(None))
        assert d_low - 1e-12 <= low and high <= d_high + 1e-12
        assert low <= id_low + 1e-9 and high >= id_up - 1e-9
