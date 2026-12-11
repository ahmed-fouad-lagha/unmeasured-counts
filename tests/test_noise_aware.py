"""Coverage-preserving offline direction selection and optimization invariants."""

import numpy as np
import pytest

pytest.importorskip("cvxpy")

from private_structural_identification.domains import Domain
from private_structural_identification.gaussian import directional_gaussian_radius
from private_structural_identification.noise_aware import (
    candidate_dual_directions,
    find_noise_aware_dual_directions,
)
from private_structural_identification.target_aware import (
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
)
from private_structural_identification.workloads import marginal_operator


def witness():
    A = marginal_operator(Domain([2, 2, 2]), [(0,), (1,), (2,)])
    p = np.kron(np.kron([0.9, 0.1], [0.8, 0.2]), [0.7, 0.3])
    return A, p, np.eye(8)[0]


def test_face_baseline_removes_tie_breaking_artifact():
    A, p, c = witness()
    fitted = find_noise_aware_dual_directions(A, c, 2000, .003, p)
    pair = fitted.dual_pair
    assert np.min(A.T @ pair.lambda_upper + pair.nu_upper - c) >= 0
    assert np.min(c - A.T @ pair.mu_lower - pair.eta_lower) >= 0
    assert fitted.reference_upper == pytest.approx(.7, abs=2e-7)
    assert fitted.reference_lower == pytest.approx(.4, abs=2e-7)
    assert fitted.raw_reference_width < .521218705
    assert fitted.max_violation_before_repair < 2e-7


@pytest.mark.parametrize("selection", ["reference_optimal", "reference_radius"])
def test_constant_target_has_no_artificial_noise(selection):
    fitted = find_noise_aware_dual_directions(
        np.zeros((2, 3)), np.full(3, -2.5), 50, .2, selection=selection
    )
    assert fitted.raw_reference_width == 0
    assert fitted.radius_upper == fitted.radius_lower == 0
    assert fitted.reference_upper == fitted.reference_lower == -2.5
    assert not np.any(fitted.dual_pair.lambda_upper)
    assert not np.any(fitted.dual_pair.mu_lower)


def test_exact_target_optimizes_privacy_representation():
    A = marginal_operator(Domain([2, 8]), [(0,), (1,)])
    c = np.r_[np.ones(8), np.zeros(8)]
    old = find_canonical_dual_directions(A, c)
    fitted = find_noise_aware_dual_directions(A, c, 2000, .002)
    pair = fitted.dual_pair
    assert pair.is_exact_identification
    assert np.allclose(A.T @ pair.lambda_upper + pair.nu_upper, c, atol=2e-8)
    assert np.allclose(pair.lambda_upper, pair.mu_lower)
    old_radius = (directional_sampling_radius(A, old.lambda_upper, 2000, .0125)
                  + directional_laplace_radius(old.lambda_upper, .002, .0125))
    assert fitted.radius_upper < old_radius


def test_full_reference_objective_nests_face_interval_at_reference():
    A, p, c = witness()
    face = find_noise_aware_dual_directions(A, c, 50, .15, p)
    full = find_noise_aware_dual_directions(A, c, 50, .15, p,
                                          selection="reference_radius")
    assert full.reference_upper + full.radius_upper <= face.reference_upper + face.radius_upper + 2e-7
    assert full.reference_lower - full.radius_lower >= face.reference_lower - face.radius_lower - 2e-7
    assert full.raw_reference_width <= face.raw_reference_width
    assert max(full.upper_reference_slack, full.lower_reference_slack) > 1e-3


@pytest.mark.parametrize("selection", ["reference_optimal", "reference_radius"])
def test_query_permutation_preserves_optimum_and_linear_targets(selection):
    A, p, indicator = witness()
    c = 4 * indicator - 1.5
    fitted = find_noise_aware_dual_directions(A, c, 2000, .003, p, selection=selection)
    reordered = find_noise_aware_dual_directions(A[::-1], c, 2000, .003, p,
                                               selection=selection)
    assert fitted.raw_reference_width == pytest.approx(reordered.raw_reference_width, abs=2e-7)
    pair = fitted.dual_pair
    assert np.min(A.T @ pair.lambda_upper + pair.nu_upper - c) >= 0
    assert np.min(c - A.T @ pair.mu_lower - pair.eta_lower) >= 0


@pytest.mark.parametrize("selection", ["reference_optimal", "reference_radius"])
def test_zero_workload_returns_structural_support(selection):
    fitted = find_noise_aware_dual_directions(
        np.zeros((3, 4)), np.array([-2., 0., 1., 3.]), 100, .02,
        selection=selection,
    )
    assert fitted.reference_lower == pytest.approx(-2., abs=2e-7)
    assert fitted.reference_upper == pytest.approx(3., abs=2e-7)
    assert fitted.radius_upper + fitted.radius_lower < 2e-7


@pytest.mark.parametrize("selection", ["reference_optimal", "reference_radius"])
def test_boundary_reference_and_repaired_center_objective(selection):
    A, _, c = witness()
    p = np.array([.5, 0., 0., 0., 0., 0., 0., .5])
    fitted = find_noise_aware_dual_directions(A, c, 2000, .003, p,
                                           selection=selection)
    pair = fitted.dual_pair
    assert np.min(A.T @ pair.lambda_upper + pair.nu_upper - c) >= 0
    assert np.min(c - A.T @ pair.mu_lower - pair.eta_lower) >= 0
    r_up = (directional_sampling_radius(A, pair.lambda_upper, 2000, .0125)
            + directional_laplace_radius(pair.lambda_upper, .003, .0125))
    r_low = (directional_sampling_radius(A, pair.mu_lower, 2000, .0125)
             + directional_laplace_radius(pair.mu_lower, .003, .0125))
    independent_width = ((pair.lambda_upper - pair.mu_lower) @ (A @ p)
                         + pair.nu_upper - pair.eta_lower + r_up + r_low)
    assert fitted.raw_reference_width == pytest.approx(independent_width, abs=1e-10)


def test_positive_rescaling_preserves_radius_optimum():
    A, p, c = witness()
    fitted = find_noise_aware_dual_directions(A, c, 2000, .003, p)
    scaled = find_noise_aware_dual_directions(A, 10 * c - 3, 2000, .003, p)
    assert scaled.raw_reference_width == pytest.approx(10 * fitted.raw_reference_width, abs=2e-6)


@pytest.mark.parametrize("kwargs", [
    {"sample_size": 0}, {"scale_priv": 0}, {"selection": "unknown"},
    {"p_ref": np.array([1., -1., 1., 0., 0., 0., 0., 0.])},
])
def test_invalid_inputs_are_rejected(kwargs):
    A, p, c = witness()
    arguments = {"A": A, "c": c, "sample_size": 2000, "scale_priv": .003, "p_ref": p}
    arguments.update(kwargs)
    with pytest.raises(ValueError):
        find_noise_aware_dual_directions(**arguments)


@pytest.mark.parametrize("selection", ["reference_optimal", "reference_radius"])
def test_gaussian_selection_reports_exact_gaussian_radius(selection):
    A, p, c = witness()
    n, sigma, alpha_s, alpha_p = 2000, 0.003, 0.0125, 0.0125
    result = find_noise_aware_dual_directions(A, c, n, sigma, p, selection=selection, noise="gaussian")
    for v, radius in ((result.dual_pair.lambda_upper, result.radius_upper),
                      (result.dual_pair.mu_lower, result.radius_lower)):
        expected = (directional_sampling_radius(A, v, n, alpha_s)
                    + directional_gaussian_radius(v, sigma, alpha_p / 2))
        assert radius == pytest.approx(expected, rel=1e-12)
    # Returned certificates remain dual feasible.
    assert np.all(A.T @ result.dual_pair.lambda_upper + result.dual_pair.nu_upper >= c - 1e-12)
    assert np.all(A.T @ result.dual_pair.mu_lower + result.dual_pair.eta_lower <= c + 1e-12)


def test_gaussian_selection_is_optimal_for_its_own_radius():
    A, p, c = witness()
    n, sigma = 2000, 0.003
    gaussian = find_noise_aware_dual_directions(A, c, n, sigma, p, noise="gaussian")
    laplace = find_noise_aware_dual_directions(A, c, n, sigma, p, noise="laplace")

    def gaussian_radius(v):
        return directional_sampling_radius(A, v, n, 0.0125) + directional_gaussian_radius(v, sigma, 0.00625)

    # Both lie on the same reference-optimal face; the Gaussian selector cannot
    # do worse on the Gaussian radius than the Laplace-selected direction.
    for g_vec, l_vec in ((gaussian.dual_pair.lambda_upper, laplace.dual_pair.lambda_upper),
                         (gaussian.dual_pair.mu_lower, laplace.dual_pair.mu_lower)):
        assert gaussian_radius(g_vec) <= gaussian_radius(l_vec) + 1e-7


def test_selection_rejects_unknown_noise():
    A, p, c = witness()
    with pytest.raises(ValueError):
        find_noise_aware_dual_directions(A, c, 2000, 0.003, p, noise="poisson")


def candidate_witness():
    domain = Domain([2, 3, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    c = np.zeros(domain.num_states)
    c[0] = 1.0
    return domain, A, c


def test_candidates_start_with_uniform_face_and_are_distinct_and_feasible():
    domain, A, c = candidate_witness()
    n, scale = 2000, 0.004
    candidates = candidate_dual_directions(A, c, n, scale, domain, np.random.default_rng(1),
                                           num_references=60)
    uniform = find_noise_aware_dual_directions(A, c, n, scale, np.full(12, 1 / 12)).dual_pair
    assert np.array_equal(candidates[0].lambda_upper, uniform.lambda_upper)
    assert np.array_equal(candidates[0].mu_lower, uniform.mu_lower)
    assert len(candidates) >= 2
    for i, pair in enumerate(candidates):
        assert np.all(A.T @ pair.lambda_upper + pair.nu_upper >= c - 1e-12)
        assert np.all(A.T @ pair.mu_lower + pair.eta_lower <= c + 1e-12)
        for other in candidates[:i]:
            assert not (np.allclose(pair.lambda_upper, other.lambda_upper, atol=1e-9)
                        and np.allclose(pair.mu_lower, other.mu_lower, atol=1e-9))


def test_candidates_are_reproducible_from_the_seed():
    domain, A, c = candidate_witness()
    first = candidate_dual_directions(A, c, 2000, 0.004, domain, np.random.default_rng(2), 30)
    second = candidate_dual_directions(A, c, 2000, 0.004, domain, np.random.default_rng(2), 30)
    assert len(first) == len(second)
    for a, b in zip(first, second):
        assert np.array_equal(a.lambda_upper, b.lambda_upper)
        assert np.array_equal(a.mu_lower, b.mu_lower)


def test_candidates_without_random_references_is_uniform_only():
    domain, A, c = candidate_witness()
    assert len(candidate_dual_directions(A, c, 2000, 0.004, domain,
                                         np.random.default_rng(3), num_references=0)) == 1


@pytest.mark.parametrize("selection", ["reference_optimal", "reference_radius"])
def test_allow_inaccurate_keeps_accurate_solutions_and_feasibility(selection):
    """Accepting reduced-accuracy solves changes nothing when the solve is accurate,
    and every returned pair is still exactly dual feasible."""
    A, p, c = witness()
    strict = find_noise_aware_dual_directions(A, c, 2000, .003, p, selection=selection)
    relaxed = find_noise_aware_dual_directions(A, c, 2000, .003, p, selection=selection,
                                               allow_inaccurate=True)
    np.testing.assert_allclose(strict.dual_pair.lambda_upper, relaxed.dual_pair.lambda_upper,
                               atol=1e-12)
    np.testing.assert_allclose(strict.dual_pair.mu_lower, relaxed.dual_pair.mu_lower, atol=1e-12)
    pair = relaxed.dual_pair
    assert np.all(A.T @ pair.lambda_upper + pair.nu_upper >= c)
    assert np.all(A.T @ pair.mu_lower + pair.eta_lower <= c)
    candidates = candidate_dual_directions(A, c, 2000, .003, Domain([2, 2, 2]),
                                           np.random.default_rng(0), num_references=3,
                                           allow_inaccurate=True)
    assert len(candidates) >= 1
