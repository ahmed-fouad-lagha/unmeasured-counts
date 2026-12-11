from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from private_structural_identification.domains import Domain
from private_structural_identification.laplace import LaplacePrivacyAccounting
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    sample_empirical_distribution,
)
from private_structural_identification.target_aware import (
    DualDirectionPair,
    directional_endpoints,
    directional_laplace_chernoff_radius,
    directional_laplace_exact_radius,
    directional_laplace_radius,
    directional_sampling_radius,
    find_canonical_dual_directions,
    intersected_endpoints,
    kl_lower_confidence_bound,
    kl_upper_confidence_bound,
    target_aware_structural_certificate,
)
from private_structural_identification.workloads import (
    evaluate_workload,
    marginal_operator,
)


def test_primal_dual_equality_tiny_domain():
    # 2x2 binary domain
    domain = Domain([2, 2])
    P = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])  # S(P) = P(X = Y)

    # 1-way marginals
    A = marginal_operator(domain, [(0,), (1,)])
    b = evaluate_workload(A, P)

    # Primal max: max c^T p s.t. A p = b, 1^T p = 1, p >= 0
    res_primal_max = linprog(
        c=-c,
        A_eq=np.vstack([A, np.ones((1, 4))]),
        b_eq=np.concatenate([b, [1.0]]),
        bounds=[(0, 1)] * 4,
        method="highs",
    )
    primal_upper = -res_primal_max.fun

    # Primal min: min c^T p s.t. A p = b, 1^T p = 1, p >= 0
    res_primal_min = linprog(
        c=c,
        A_eq=np.vstack([A, np.ones((1, 4))]),
        b_eq=np.concatenate([b, [1.0]]),
        bounds=[(0, 1)] * 4,
        method="highs",
    )
    primal_lower = res_primal_min.fun

    # Dual directions via canonical solver at P
    dual_pair = find_canonical_dual_directions(A=A, c=c, domain=domain, p_ref=P)

    dual_upper = float(np.dot(dual_pair.lambda_upper, b) + dual_pair.nu_upper)
    dual_lower = float(np.dot(dual_pair.mu_lower, b) + dual_pair.eta_lower)

    # Strong duality holds: primal upper == dual upper, primal lower == dual lower
    assert dual_upper == pytest.approx(primal_upper, abs=1e-7)
    assert dual_lower == pytest.approx(primal_lower, abs=1e-7)


def test_directional_sampling_radius():
    A = np.array([
        [1.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 1.0],
    ])
    direction = np.array([1.0, -1.0])
    # A^T direction = [1, 1, -1, -1]
    # Span is 1 - (-1) = 2.0
    r = directional_sampling_radius(A, direction, sample_size=1000, alpha=0.025)
    expected = 2.0 * np.sqrt(np.log(2.0 / 0.025) / 2000.0)
    assert r == pytest.approx(expected)

    # Zero direction has zero radius
    assert directional_sampling_radius(A, np.zeros(2), sample_size=1000) == 0.0


def test_directional_laplace_radius_subexponential():
    direction = np.array([1.0, -0.5, 0.0])
    scale = 0.05
    alpha = 0.025

    r = directional_laplace_radius(direction, scale=scale, alpha=alpha)
    assert r > 0.0

    # Sparsity check: Adding zero-weight coordinates does not change radius
    direction_padded = np.array([1.0, -0.5, 0.0, 0.0, 0.0])
    r_padded = directional_laplace_radius(direction_padded, scale=scale, alpha=alpha)
    assert r == pytest.approx(r_padded)


def test_target_aware_certificate_coverage_theorem():
    domain = Domain([2, 2])
    P = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])

    scopes = [(0, 1)]  # Exact joint marginal
    A = marginal_operator(domain, scopes)

    accounting = LaplacePrivacyAccounting(
        epsilon=1.0, sample_size=1000, num_scopes=1, neighbor_definition="replacement"
    )

    rng = np.random.default_rng(123)
    cert = target_aware_structural_certificate(
        A=A,
        P=P,
        c=c,
        sample_size=1000,
        privacy_accounting=accounting,
        domain=domain,
        rng=rng,
    )

    assert cert.is_covered
    assert cert.true_structural_value == pytest.approx(0.70)
    assert cert.lower <= cert.true_structural_value <= cert.upper


def test_dual_directions_release_independence():
    """Verify that canonical dual directions depend strictly on (A, c, p_ref) and NOT on private release."""
    domain = Domain([2, 2])
    P = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])
    A = marginal_operator(domain, [(0,), (1,)])

    dual_base = find_canonical_dual_directions(A=A, c=c, domain=domain)

    # Change private noisy draw arbitrarily
    rng1 = np.random.default_rng(111)
    rng2 = np.random.default_rng(999)

    accounting = LaplacePrivacyAccounting(epsilon=1.0, sample_size=1000, num_scopes=2)

    cert1 = target_aware_structural_certificate(A, P, c, 1000, accounting, dual_pair=dual_base, rng=rng1)
    cert2 = target_aware_structural_certificate(A, P, c, 1000, accounting, dual_pair=dual_base, rng=rng2)

    np.testing.assert_array_equal(cert1.dual_pair.lambda_upper, dual_base.lambda_upper)
    np.testing.assert_array_equal(cert2.dual_pair.lambda_upper, dual_base.lambda_upper)
    np.testing.assert_array_equal(cert1.dual_pair.mu_lower, dual_base.mu_lower)
    np.testing.assert_array_equal(cert2.dual_pair.mu_lower, dual_base.mu_lower)


def test_directional_laplace_scale_equivariance():
    """Verify R_priv(lambda; c * s) = c * R_priv(lambda; s)."""
    lam = np.array([1.0, -2.0, 0.5])
    s1 = 0.02
    s2 = 0.08
    r1 = directional_laplace_radius(lam, s1, alpha=0.025)
    r2 = directional_laplace_radius(lam, s2, alpha=0.025)
    assert r2 == pytest.approx(4.0 * r1)


def test_directional_laplace_zero_vector():
    lam_zero = np.zeros(5)
    assert directional_laplace_radius(lam_zero, scale=0.1, alpha=0.025) == 0.0


def test_canonical_directions_reject_invalid_reference():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    c = np.array([1.0, 0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match="p_ref"):
        find_canonical_dual_directions(A, c, p_ref=np.array([1.0, 0.0, 0.0, 1.0]))


def test_certificate_rejects_mismatched_privacy_sample_size():
    domain = Domain([2, 2])
    P = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])
    A = marginal_operator(domain, [(0, 1)])
    accounting = LaplacePrivacyAccounting(
        epsilon=1.0, sample_size=999, num_scopes=1,
        neighbor_definition="replacement",
    )
    with pytest.raises(ValueError, match="sample_size"):
        target_aware_structural_certificate(A, P, c, 1000, accounting, domain=domain)


def test_certificate_rejects_infeasible_custom_dual_pair():
    domain = Domain([2, 2])
    P = np.array([0.4, 0.1, 0.2, 0.3])
    c = np.array([1.0, 0.0, 0.0, 1.0])
    A = marginal_operator(domain, [(0, 1)])
    accounting = LaplacePrivacyAccounting(epsilon=1.0, sample_size=1000, num_scopes=1)
    pair = DualDirectionPair(
        lambda_upper=np.zeros(A.shape[0]),
        nu_upper=-1.0,
        mu_lower=np.zeros(A.shape[0]),
        eta_lower=2.0,
        is_exact_identification=False,
    )

    with pytest.raises(ValueError, match="not dual feasible"):
        target_aware_structural_certificate(
            A, P, c, 1000, accounting, dual_pair=pair, domain=domain
        )


def test_directional_laplace_empirical_tail_sanity():
    """Verify empirical tail probability is strictly <= nominal alpha for diverse vectors."""
    scale = 0.05
    alpha = 0.025
    rng = np.random.default_rng(42)

    test_vectors = [
        np.array([1.0, 0.0, 0.0, 0.0]),
        np.array([0.5, 0.5, 0.5, 0.5]),
        np.array([1.0, -1.0, 0.0, 0.0]),
        np.array([2.0, -1.5, 0.5, -3.0]),
        np.array([10.0, 0.01, -0.05, 0.1]),
    ]

    N = 100_000
    for lam in test_vectors:
        r_priv = directional_laplace_radius(lam, scale, alpha)
        noise = rng.laplace(loc=0.0, scale=scale, size=(N, len(lam)))
        V = noise @ lam
        emp_viol = np.mean(np.abs(V) > r_priv)
        assert emp_viol <= alpha + 1e-3


def test_target_aware_benchmark_reproducibility():
    """Verify that Experiment 04 executes on a fast mini-grid and satisfies all coverage criteria."""
    import sys
    from pathlib import Path

    exp_dir = Path(__file__).resolve().parent.parent / "experiments"
    if str(exp_dir) not in sys.path:
        sys.path.insert(0, str(exp_dir))

    import importlib
    exp04 = importlib.import_module("04_target_aware_certification")

    res = exp04.run_m4_benchmark(
        sample_sizes=[1000],
        epsilons=[1.0],
        num_repetitions=50,
        seed=42,
    )

    for item in res["summary"]:
        assert item["box_coverage"] >= 0.90
        assert item["ta_coverage"] >= 0.90


def test_chernoff_radius_never_exceeds_bernstein_at_matching_level():
    rng = np.random.default_rng(1)
    for _ in range(20):
        lam = rng.normal(size=12) * rng.choice([0.1, 1.0, 5.0])
        for scale, alpha in ((0.001, 0.0125), (0.02, 0.05)):
            # One-sided level alpha / 2 matches the two-sided Bernstein level alpha.
            chernoff = directional_laplace_chernoff_radius(lam, scale, alpha / 2)
            assert chernoff <= directional_laplace_radius(lam, scale, alpha)


def test_chernoff_radius_tail_probability_is_valid():
    rng = np.random.default_rng(2)
    lam, scale, alpha = np.array([1.0, -0.5, 0.25, 2.0, 0.0]), 0.1, 0.05
    radius = directional_laplace_chernoff_radius(lam, scale, alpha)
    sums = rng.laplace(0.0, scale, size=(400_000, lam.size)) @ lam
    assert np.mean(sums >= radius) <= alpha
    # A Chernoff bound must sit above the true one-sided quantile.
    assert radius >= np.quantile(sums, 1 - alpha)


def test_chernoff_radius_zero_direction():
    assert directional_laplace_chernoff_radius(np.zeros(4), 0.1, 0.05) == 0.0


def test_exact_laplace_radius_matches_closed_forms_from_above():
    from scipy.optimize import brentq
    alpha = 0.0125
    # One term: Pr[sZ >= r] = exp(-r/s)/2, so r = -s log(2 alpha).
    for scale in (0.003, 1.0):
        exact = -scale * np.log(2 * alpha)
        radius = directional_laplace_exact_radius(np.array([1.0]), scale, alpha)
        assert exact <= radius <= exact * (1 + 1e-3)
    # Two equal terms: Pr[S >= r] = (2 + r/s) exp(-r/s) / 4.
    exact = brentq(lambda r: (2 + r) * np.exp(-r) / 4 - alpha, 0.1, 50.0)
    radius = directional_laplace_exact_radius(np.array([1.0, -1.0]), 1.0, alpha)
    assert exact <= radius <= exact * (1 + 1e-3)


def test_exact_laplace_radius_is_valid_and_below_chernoff():
    rng = np.random.default_rng(3)
    for _ in range(5):
        lam = rng.normal(size=20) * (rng.random(20) < 0.7)
        scale, alpha = 0.05, 0.0125
        radius = directional_laplace_exact_radius(lam, scale, alpha)
        assert radius <= directional_laplace_chernoff_radius(lam, scale, alpha)
        sums = rng.laplace(0.0, scale, size=(400_000, lam.size)) @ lam
        hits = int(np.sum(sums >= radius))
        # Binomial upper tail: miss rate must not significantly exceed alpha.
        assert hits <= 400_000 * alpha + 4 * np.sqrt(400_000 * alpha)
        # The radius is close to the simulated quantile, not merely valid.
        assert radius <= np.quantile(sums, 1 - alpha) * 1.02


def test_exact_laplace_radius_zero_direction_and_symmetry():
    assert directional_laplace_exact_radius(np.zeros(4), 0.1, 0.05) == 0.0
    lam = np.array([0.3, -0.7, 0.0, 1.1])
    assert directional_laplace_exact_radius(lam, 0.1, 0.05) == directional_laplace_exact_radius(
        -lam, 0.1, 0.05)


def test_one_sided_exact_endpoints_nest_inside_chernoff_endpoints():
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0,), (1,), (2,)])
    p = np.kron(np.kron([0.9, 0.1], [0.8, 0.2]), [0.7, 0.3])
    c = np.eye(8)[0]
    pair = find_canonical_dual_directions(A=A, c=c, domain=domain, p_ref=p)
    release = A @ p + np.random.default_rng(4).laplace(0.0, 0.003, size=A.shape[0])
    kl = directional_endpoints(A, pair, release, 2000, 0.003, bound="one_sided_kl")
    exact = directional_endpoints(A, pair, release, 2000, 0.003, bound="one_sided_exact")
    assert kl[0] <= exact[0] <= exact[1] <= kl[1]
    gaussian = [directional_endpoints(A, pair, release, 2000, 0.003, bound=b, noise="gaussian")
                for b in ("one_sided_kl", "one_sided_exact")]
    # Gaussian noise is already exact; only the two-valued sampling term can tighten.
    assert gaussian[0][0] <= gaussian[1][0] <= gaussian[1][1] <= gaussian[0][1]


def test_binomial_bound_is_exact_and_never_wider_than_kl():
    from scipy.stats import binom

    from private_structural_identification.target_aware import (
        binomial_lower_confidence_bound,
        binomial_upper_confidence_bound,
        two_valued_split,
    )
    n, alpha = 300, 0.0125
    for count in (0, 7, 150, 299):
        y = count / n
        upper = binomial_upper_confidence_bound(y, 0.0, 1.0, n, alpha)
        assert upper <= kl_upper_confidence_bound(y, 0.0, 1.0, n, alpha)
        # Exactness: at the bound, observing <= count has probability about alpha.
        assert binom.cdf(count, n, upper) == pytest.approx(alpha, rel=1e-6)
        lower = binomial_lower_confidence_bound(y, 0.0, 1.0, n, alpha)
        assert lower >= kl_lower_confidence_bound(y, 0.0, 1.0, n, alpha)
    # Affine rescaling to {low, high}.
    assert binomial_upper_confidence_bound(-1 + 2 * 0.1, -1.0, 1.0, n, alpha) == pytest.approx(
        -1 + 2 * binomial_upper_confidence_bound(0.1, 0.0, 1.0, n, alpha), abs=1e-12)
    split = two_valued_split(np.array([0.2, 0.7 + 1e-9, 0.2 - 1e-9]))
    assert split is not None and split.error_low == 0.0
    assert split.error_high == pytest.approx(1e-9, abs=1e-15)
    assert two_valued_split(np.array([0, .5, 1])) is None


def test_binomial_bound_covers_by_simulation():
    from private_structural_identification.target_aware import binomial_upper_confidence_bound
    rng = np.random.default_rng(5)
    n, alpha, mean, reps = 200, 0.05, 0.08, 20000
    means = rng.binomial(n, mean, size=reps) / n
    misses = sum(binomial_upper_confidence_bound(m, 0.0, 1.0, n, alpha) < mean for m in means)
    assert misses / reps <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


def test_kl_bound_dominates_hoeffding_and_brackets_observation():
    n, alpha = 500, 0.0125
    hoeffding = np.sqrt(np.log(1 / alpha) / (2 * n))
    for y in np.linspace(0.0, 1.0, 21):
        upper = kl_upper_confidence_bound(y, 0.0, 1.0, n, alpha)
        lower = kl_lower_confidence_bound(y, 0.0, 1.0, n, alpha)
        assert y <= upper <= min(1.0, y + hoeffding) + 1e-12
        assert max(0.0, y - hoeffding) - 1e-12 <= lower <= y


def test_kl_bound_rescales_with_range():
    n, alpha = 300, 0.05
    unit = kl_upper_confidence_bound(0.2, 0.0, 1.0, n, alpha)
    assert kl_upper_confidence_bound(-1.0 + 4 * 0.2, -1.0, 3.0, n, alpha) == pytest.approx(
        -1.0 + 4 * unit, abs=1e-12)


@pytest.mark.parametrize("mean", [0.02, 0.3, 0.9])
def test_kl_bound_coverage_for_bernoulli_means(mean):
    rng = np.random.default_rng(3)
    n, alpha, reps = 200, 0.05, 4000
    means = rng.binomial(n, mean, size=reps) / n
    misses = sum(kl_upper_confidence_bound(y, 0.0, 1.0, n, alpha) < mean for y in means)
    assert misses / reps <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / reps)


def test_directional_endpoints_hoeffding_matches_radius_formula():
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    c = np.zeros(domain.num_states)
    c[0] = 1.0
    pair = find_canonical_dual_directions(A, c, domain=domain)
    budget = JointSamplingPrivacyBudget.equal_split(0.05)
    release, n, scale = A @ np.full(8, 1 / 8), 1000, 0.004
    lower, upper = directional_endpoints(A, pair, release, n, scale, budget=budget)
    a_s, a_p = budget.alpha_samp / 2, budget.alpha_priv / 2
    assert upper == float(pair.lambda_upper @ release + pair.nu_upper
                          + directional_sampling_radius(A, pair.lambda_upper, n, a_s)
                          + directional_laplace_radius(pair.lambda_upper, scale, a_p))
    assert lower == float(pair.mu_lower @ release + pair.eta_lower
                          - directional_sampling_radius(A, pair.mu_lower, n, a_s)
                          - directional_laplace_radius(pair.mu_lower, scale, a_p))


def test_directional_endpoints_rejects_unknown_bound():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    pair = find_canonical_dual_directions(A, np.array([1.0, 0, 0, 0]), domain=domain)
    with pytest.raises(ValueError):
        directional_endpoints(A, pair, A @ np.full(4, 0.25), 100, 0.01, bound="normal")


def test_one_sided_kl_endpoints_are_narrower_and_cover_identified_interval():
    rng = np.random.default_rng(4)
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    p = rng.dirichlet(np.ones(domain.num_states))
    c = np.zeros(domain.num_states)
    c[0] = 1.0
    pair = find_canonical_dual_directions(A, c, domain=domain, p_ref=np.full(8, 1 / 8))
    b_star = A @ p
    id_upper = linprog(-c, A_eq=np.vstack([A, np.ones(8)]), b_eq=np.append(b_star, 1),
                       bounds=(0, None), method="highs")
    id_lower = linprog(c, A_eq=np.vstack([A, np.ones(8)]), b_eq=np.append(b_star, 1),
                       bounds=(0, None), method="highs")
    id_low, id_up = id_lower.fun, -id_upper.fun
    n, scale, reps, covered = 400, 2 * 2 / 400, 2000, 0
    for _ in range(reps):
        release = A @ sample_empirical_distribution(p, n, rng=rng) + rng.laplace(0, scale, size=A.shape[0])
        old_low, old_up = directional_endpoints(A, pair, release, n, scale)
        low, up = directional_endpoints(A, pair, release, n, scale, bound="one_sided_kl")
        assert old_low - 1e-12 <= low and up <= old_up + 1e-12
        covered += bool(low <= id_low + 1e-9 and up >= id_up - 1e-9)
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)


@pytest.mark.parametrize("bound", ["two_sided_radius", "one_sided_kl"])
def test_gaussian_endpoints_cover_identified_interval(bound):
    rng = np.random.default_rng(7)
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    p = rng.dirichlet(np.ones(domain.num_states))
    c = np.zeros(domain.num_states)
    c[0] = 1.0
    pair = find_canonical_dual_directions(A, c, domain=domain, p_ref=np.full(8, 1 / 8))
    A_eq, b_eq = np.vstack([A, np.ones(8)]), np.append(A @ p, 1)
    id_low = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    id_up = -linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    n, sigma, reps, covered = 400, 0.01, 2000, 0
    for _ in range(reps):
        release = A @ sample_empirical_distribution(p, n, rng=rng) + rng.normal(0, sigma, size=A.shape[0])
        low, up = directional_endpoints(A, pair, release, n, sigma, bound=bound, noise="gaussian")
        covered += bool(low <= id_low + 1e-9 and up >= id_up - 1e-9)
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)


def test_directional_endpoints_rejects_unknown_noise():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    pair = find_canonical_dual_directions(A, np.array([1.0, 0, 0, 0]), domain=domain)
    with pytest.raises(ValueError):
        directional_endpoints(A, pair, A @ np.full(4, 0.25), 100, 0.01, noise="poisson")


def test_intersection_of_one_candidate_equals_its_endpoints():
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    c = np.eye(8)[0]
    pair = find_canonical_dual_directions(A, c, domain=domain)
    release = A @ np.full(8, 1 / 8)
    for bound in ("two_sided_radius", "one_sided_kl"):
        assert intersected_endpoints(A, [pair], release, 1000, 0.004, bound=bound) == (
            directional_endpoints(A, pair, release, 1000, 0.004, bound=bound))


def test_intersection_rejects_empty_candidates():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    with pytest.raises(ValueError):
        intersected_endpoints(A, [], A @ np.full(4, 0.25), 100, 0.01)


def test_intersection_covers_identified_interval():
    rng = np.random.default_rng(9)
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    p = rng.dirichlet(np.ones(8))
    c = np.eye(8)[0]
    pairs = [find_canonical_dual_directions(A, c, domain=domain, p_ref=ref)
             for ref in (np.full(8, 1 / 8), rng.dirichlet(np.ones(8)), rng.dirichlet(np.ones(8)))]
    A_eq, b_eq = np.vstack([A, np.ones(8)]), np.append(A @ p, 1)
    id_low = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    id_up = -linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    n, scale, reps, covered = 400, 0.01, 2000, 0
    for _ in range(reps):
        release = A @ sample_empirical_distribution(p, n, rng=rng) + rng.laplace(0, scale, size=A.shape[0])
        low, up = intersected_endpoints(A, pairs, release, n, scale)
        covered += bool(low <= id_low + 1e-9 and up >= id_up - 1e-9)
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)


def test_finite_population_endpoints_cover_and_beat_sampled_endpoints():
    rng = np.random.default_rng(12)
    domain = Domain([2, 2, 2])
    A = marginal_operator(domain, [(0, 1), (1, 2)])
    p = rng.dirichlet(np.ones(8))
    c = np.eye(8)[0]
    pair = find_canonical_dual_directions(A, c, domain=domain, p_ref=np.full(8, 1 / 8))
    A_eq, b_eq = np.vstack([A, np.ones(8)]), np.append(A @ p, 1)
    id_low = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    id_up = -linprog(-c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs").fun
    budget = JointSamplingPrivacyBudget.finite_population(0.05)
    scale, reps, covered = 0.01, 2000, 0
    for _ in range(reps):
        release = A @ p + rng.laplace(0, scale, size=A.shape[0])
        low, up = directional_endpoints(A, pair, release, 1000, scale, budget=budget,
                                        bound="one_sided_kl", finite_population=True)
        sampled = directional_endpoints(A, pair, release, 1000, scale, bound="one_sided_kl")
        assert sampled[0] - 1e-12 <= low and up <= sampled[1] + 1e-12
        covered += bool(low <= id_low + 1e-9 and up >= id_up - 1e-9)
    assert covered / reps >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / reps)


def test_sampled_endpoints_reject_zero_sampling_budget():
    domain = Domain([2, 2])
    A = marginal_operator(domain, [(0,), (1,)])
    pair = find_canonical_dual_directions(A, np.array([1.0, 0, 0, 0]), domain=domain)
    with pytest.raises(ValueError):
        directional_endpoints(A, pair, A @ np.full(4, 0.25), 100, 0.01,
                              budget=JointSamplingPrivacyBudget.finite_population(0.05))


def test_hybrid_exact_radius_is_valid_and_between_exact_and_chernoff():
    rng = np.random.default_rng(11)
    lam = rng.normal(size=150) * np.exp(rng.normal(size=150))
    scale, alpha = 0.01, 0.0125
    hybrid = directional_laplace_exact_radius(lam, scale, alpha, max_exact_terms=16)
    exact = directional_laplace_exact_radius(lam, scale, alpha, max_exact_terms=10**6)
    assert exact <= hybrid * (1 + 1e-9) <= directional_laplace_chernoff_radius(lam, scale, alpha) * (1 + 1e-9)
    sums = rng.laplace(0.0, scale, size=(400_000, lam.size)) @ lam
    hits = int(np.sum(sums >= hybrid))
    assert hits <= 400_000 * alpha + 4 * np.sqrt(400_000 * alpha)
