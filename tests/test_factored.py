from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from private_structural_identification.domains import Domain
from private_structural_identification.factored import (
    FactoredWorkload,
    factored_candidate_directions,
    factored_endpoints,
    factored_intersected_endpoints,
    factored_noise_aware_directions,
    target_factor,
)
from private_structural_identification.noise_aware import (
    candidate_dual_directions,
    find_noise_aware_dual_directions,
)
from private_structural_identification.target_aware import (
    directional_endpoints,
    directional_laplace_radius,
    directional_sampling_radius,
    intersected_endpoints,
)
from private_structural_identification.workloads import marginal_operator

# A 4-cycle of two-way marginals (needs a fill edge), scopes in unsorted order,
# and a three-way target that is not released.
CARDS = (2, 3, 2, 3)
SCOPES = [(1, 0), (2, 1), (3, 2), (0, 3), (2,)]
TARGET_SCOPE = (3, 0, 1)


def joint_lp(A, c, b):
    m = A.shape[1]
    A_eq, b_eq = np.vstack((A, np.ones((1, m)))), np.r_[b, 1.0]
    lo = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    up = linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")
    return lo.fun, -up.fun


def joint_vector(model: FactoredWorkload, clique_vector: np.ndarray) -> np.ndarray:
    grid = np.indices(model.cardinalities).reshape(len(model.cardinalities), -1)
    out = np.zeros(grid.shape[1])
    for j, clique in enumerate(model.cliques):
        index = np.ravel_multi_index(tuple(grid[v] for v in clique),
                                     tuple(model.cardinalities[v] for v in clique))
        out += clique_vector[model.offsets[j]:model.offsets[j + 1]][index]
    return out


@pytest.fixture
def instance():
    rng = np.random.default_rng(0)
    domain = Domain(CARDS)
    A = marginal_operator(domain, SCOPES)
    table = (rng.random(tuple(CARDS[v] for v in TARGET_SCOPE)) < 0.4).astype(float)
    c = np.broadcast_to(
        np.transpose(table, np.argsort(TARGET_SCOPE)).reshape(
            [CARDS[v] if v in TARGET_SCOPE else 1 for v in range(len(CARDS))]), CARDS).ravel()
    model = FactoredWorkload(CARDS, SCOPES, TARGET_SCOPE, table)
    p = rng.dirichlet(np.ones(domain.num_states))
    return domain, A, c, model, p


def test_layout_reproduces_the_joint_operator_and_target(instance):
    _, A, c, model, p = instance
    mu = model.clique_marginals_of_joint(p)
    np.testing.assert_allclose(model.workload(mu), A @ p, atol=1e-14)
    assert model.target_value(mu) == pytest.approx(c @ p, abs=1e-14)
    np.testing.assert_array_equal(joint_vector(model, model.A_f.T @ np.arange(A.shape[0])),
                                  A.T @ np.arange(A.shape[0]))
    np.testing.assert_array_equal(joint_vector(model, model.c_f), c)
    assert max(len(clique) for clique in model.cliques) == 3  # the 4-cycle got a fill edge


def test_identified_interval_equals_the_joint_lp(instance):
    _, A, c, model, p = instance
    lo, up = model.identified_interval(A @ p)
    joint = joint_lp(A, c, A @ p)
    assert lo == pytest.approx(joint[0], abs=1e-9) and up == pytest.approx(joint[1], abs=1e-9)
    assert up - lo > 1e-3  # the target is genuinely partially identified


def test_max_value_is_the_exact_maximum(instance):
    *_, model, _ = instance
    rng = np.random.default_rng(1)
    for _ in range(5):
        vector = rng.normal(size=model.N)
        assert model.max_value(vector) == pytest.approx(joint_vector(model, vector).max(), abs=1e-12)


def test_selected_directions_are_dual_feasible_and_radius_optimal(instance):
    domain, A, c, model, _ = instance
    n, scale = 1000, 0.02
    uniform = np.full(domain.num_states, 1 / domain.num_states)
    factored = factored_noise_aware_directions(
        model, n, scale, model.clique_marginals_of_joint(uniform)).dual_pair
    joint = find_noise_aware_dual_directions(A, c, n, scale, uniform).dual_pair
    assert np.all(A.T @ factored.lambda_upper + factored.nu_upper >= c)
    assert np.all(A.T @ factored.mu_lower + factored.eta_lower <= c)

    def radius(v):
        return directional_sampling_radius(A, v, n, .0125) + directional_laplace_radius(v, scale, .0125)

    for f_dir, j_dir in ((factored.lambda_upper, joint.lambda_upper),
                         (factored.mu_lower, joint.mu_lower)):
        assert radius(f_dir) == pytest.approx(radius(j_dir), rel=1e-5, abs=1e-8)


def test_endpoints_match_the_joint_certificate(instance):
    domain, A, c, model, p = instance
    n, scale = 1000, 0.02
    rng = np.random.default_rng(2)
    pairs = candidate_dual_directions(A, c, n, scale, domain, rng, num_references=5)
    release = A @ p + np.random.default_rng(3).laplace(0, scale, A.shape[0])
    for bound in ("two_sided_radius", "one_sided_kl"):
        for pair in pairs:
            np.testing.assert_allclose(
                factored_endpoints(model, pair, release, n, scale, bound=bound),
                directional_endpoints(A, pair, release, n, scale, bound=bound), atol=1e-12)
        np.testing.assert_allclose(
            factored_intersected_endpoints(model, pairs, release, n, scale, bound=bound),
            intersected_endpoints(A, pairs, release, n, scale, bound=bound), atol=1e-12)
    # The factored form detects two-valued directions only for exact representations,
    # so with exact tails it is never narrower than the joint form.
    for pair in pairs:
        f_low, f_up = factored_endpoints(model, pair, release, n, scale, bound="one_sided_exact")
        j_low, j_up = directional_endpoints(A, pair, release, n, scale, bound="one_sided_exact")
        assert f_low <= j_low + 1e-12 and f_up >= j_up - 1e-12


def test_candidates_are_valid_on_the_joint_domain(instance):
    _, A, c, model, _ = instance
    pairs = factored_candidate_directions(model, 1000, 0.02, np.random.default_rng(4),
                                          num_references=5)
    assert 1 <= len(pairs) <= 6
    for pair in pairs:
        assert np.all(A.T @ pair.lambda_upper + pair.nu_upper >= c)
        assert np.all(A.T @ pair.mu_lower + pair.eta_lower <= c)


def test_point_identified_target_uses_one_exact_representation():
    domain = Domain((2, 3, 2))
    scopes = [(0, 1), (1, 2)]
    table = np.zeros((2, 3))
    table[1, 2] = 1.0  # a released two-way cell
    model = FactoredWorkload(domain.cardinalities, scopes, (0, 1), table)
    assert model.point_identified
    pair = factored_noise_aware_directions(
        model, 500, 0.05, model.clique_marginals_of_product([np.full(q, 1 / q) for q in (2, 3, 2)])
    ).dual_pair
    assert pair.is_exact_identification
    np.testing.assert_array_equal(pair.lambda_upper, pair.mu_lower)
    unreleased = FactoredWorkload(domain.cardinalities, scopes, (0, 2), np.eye(2))
    assert not unreleased.point_identified


def test_target_factor_recovers_scope_and_table(instance):
    _, _, c, model, _ = instance
    scope, table = target_factor(c, CARDS)
    assert scope == tuple(sorted(TARGET_SCOPE))
    np.testing.assert_array_equal(table, np.transpose(model.target_table, np.argsort(TARGET_SCOPE)))
