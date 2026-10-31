import numpy as np
import pytest

from private_structural_identification.decisions import (
    binomial_interval,
    certify_thresholds,
    decision_outcomes,
)


def test_equality_and_strict_above_rule():
    actual = certify_thresholds([.1, .2, .2], [.2, .2, .3], [.1, .2, .3])
    np.testing.assert_array_equal(actual, [[-1, 0, 0], [1, 0, 0], [1, -1, 0]])


def test_failure_forces_unresolved_even_for_narrow_interval():
    np.testing.assert_array_equal(
        certify_thresholds([.2, .2], [.2, .2], [.1, .3], [True, False]),
        [[-1, -1], [1, 0]])


def test_truth_equality_is_no_and_all_outcomes_partition():
    decisions = np.array([[1, 0, -1], [0, 1, -1]])
    outcomes = decision_outcomes(decisions, [.2, .3], [.2, .2, .2])
    np.testing.assert_array_equal(outcomes["correct"], [[False, True, False],
                                                     [False, True, False]])
    np.testing.assert_array_equal(outcomes["incorrect"], [[True, False, False],
                                                       [True, False, False]])
    np.testing.assert_array_equal(sum(v.astype(int) for v in outcomes.values()),
                                  np.ones_like(decisions))


def test_containing_identified_interval_cannot_resolve_ambiguous_threshold():
    thresholds = np.arange(1, 100) / 100
    oracle = certify_thresholds([.04], [.08], thresholds)[0]
    decisions = certify_thresholds([0., .02, .04], [.08, .1, .12], thresholds)
    assert np.all(decisions[:, oracle == -1] == -1)
    for row in decisions:
        np.testing.assert_array_equal(row[row != -1], oracle[row != -1])


def test_zero_errors_does_not_imply_zero_risk():
    low, up = binomial_interval(np.array([0, 250, 500]), 500)
    assert low[0] == 0 and up[2] == 1
    assert up[0] == pytest.approx(1 - .025 ** (1 / 500))
    assert low[2] == pytest.approx(.025 ** (1 / 500))
    assert low[1] < .5 < up[1]


@pytest.mark.parametrize("lower,upper,thresholds,failed", [
    ([], [], [.1], None), ([.2], [.1], [.1], None),
    ([np.nan], [.2], [.1], None), ([0.], [1.], [], None),
    ([0.], [1.], [np.nan], None), ([0.], [1.], [.1], [1]),
])
def test_invalid_intervals(lower, upper, thresholds, failed):
    with pytest.raises(ValueError):
        certify_thresholds(lower, upper, thresholds, failed)


@pytest.mark.parametrize("counts,total", [([-1], 5), ([6], 5), ([.5], 5), ([0], 0)])
def test_invalid_counts(counts, total):
    with pytest.raises(ValueError):
        binomial_interval(counts, total)
