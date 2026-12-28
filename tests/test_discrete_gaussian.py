"""Whole-number noise: its law, the bound on the smoothed density, and coverage of the intervals."""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from scipy.stats import chi2, norm

from unmeasured_counts.discrete_gaussian import density_ratio, sample, variance_on_grid
from unmeasured_counts.interval import count_interval
from unmeasured_counts.junction_tree import CountLP
from unmeasured_counts.published import PublishedRelease
from unmeasured_counts.releases import run_mst, run_tree

CARDS, EDGES = (2, 4, 3), ((0, 1), (1, 2))


def _mass(sigma: float) -> tuple[np.ndarray, np.ndarray]:
    n = np.arange(-int(12 * sigma) - 5, int(12 * sigma) + 6)
    p = np.exp(-(n**2) / (2 * sigma**2))
    return n, p / p.sum()


@pytest.mark.parametrize("variance", [Fraction(9, 4), Fraction(1, 3), Fraction(50)])
def test_samples_follow_the_discrete_gaussian(variance):
    draws, size = sample(variance, 20_000, np.random.default_rng(1)), 20_000
    n, p = _mass(float(variance) ** 0.5)
    common = p * size >= 10
    expected = np.append(p[common], p[~common].sum()) * size
    observed = np.array([(draws == value).sum() for value in n[common]])
    observed = np.append(observed, size - observed.sum())
    assert ((observed - expected) ** 2 / expected).sum() < chi2.isf(1e-4, len(expected) - 1)


@pytest.mark.parametrize("sigma", [0.7, 1.0, 3.0, 22.4])
def test_the_smoothed_density_is_at_most_the_stated_multiple_of_the_gaussian_one(sigma):
    n, p = _mass(sigma)
    t = np.linspace(0, 5 * sigma, 1001)
    ratio = (p[:, None] * norm.pdf(t - n[:, None])).sum(axis=0) / norm.pdf(t, scale=np.hypot(sigma, 1))
    assert ratio.max() <= density_ratio(sigma) * (1 + 1e-9)
    assert ratio.max() == pytest.approx(density_ratio(sigma), rel=1e-3)


def test_the_variance_is_never_rounded_down():
    for stddev in (0.3, 7.77, 63.3):
        assert 0 <= variance_on_grid(stddev) - Fraction(stddev) ** 2 < Fraction(1, 1000)


def _records() -> np.ndarray:
    rng = np.random.default_rng(3)
    return np.stack([rng.integers(q, size=6000) for q in CARDS], axis=1)


def test_a_published_mst_release_has_whole_numbers_and_the_same_intervals(tmp_path):
    release = run_mst(_records(), CARDS, 1.0, 1e-9, np.random.default_rng(1), selection_iterations=200, discrete=True)
    for table in (*release.oneway, *release.twoway):
        np.testing.assert_array_equal(table, np.round(table))
    published = PublishedRelease(release, {"a": (0, 1), "b": (0, 1, 2, 3), "c": (0, 1, 2)}, split_seed=4)
    published.save(tmp_path / "release.json")
    loaded = PublishedRelease.load(tmp_path / "release.json")
    assert loaded.release.discrete
    question = {"a": 1, "b": 0, "c": 1}
    assert loaded.interval(question) == published.interval(question)


@pytest.mark.parametrize("scope, cell", [((0, 1, 2), (1, 0, 1)), ((0, 1), (1, 0))])
def test_intervals_from_whole_numbers_cover_and_are_as_narrow(scope, cell):
    records, rng = _records(), np.random.default_rng(5)
    table = np.zeros(tuple(CARDS[v] for v in scope))
    table[cell] = 1.0
    model = CountLP(CARDS, EDGES, scope, table)
    ends = model.identified_interval_at(model.clique_counts(records))
    reps, covered, widths = 100, 0, {True: [], False: []}
    for seed in range(reps):
        for discrete, width in widths.items():
            release = run_tree(records, CARDS, EDGES, 1.0, 1e-9, rng, discrete=discrete)
            low, high = count_interval(release, scope, cell, seed)
            width.append(high - low)
            if discrete:
                covered += low <= ends[0] + 1e-6 and high >= ends[1] - 1e-6
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)
    assert np.median(widths[True]) < 1.05 * np.median(widths[False])
