"""Targets: distinct, nonempty cells, balanced blocks, and stable prefixes."""
import numpy as np
import pytest

from unmeasured_counts.datasets import Dataset, targets


def _dataset(name):
    cards = (2, 3, 2, 4, 3, 2, 5, 2, 3)
    rng = np.random.default_rng(0)
    return Dataset(name, cards, np.stack([rng.integers(c, size=500) for c in cards], axis=1))


def test_targets_are_distinct_nonempty_and_balanced():
    data = _dataset("a")
    drawn = targets(data)
    assert len({scope for scope, _ in drawn}) == len(drawn) == 50
    assert all(data.count(scope, cell) > 0 for scope, cell in drawn)
    for start in range(0, 50, 10):
        assert [len(scope) for scope, _ in drawn[start:start + 10]] == [2] * 5 + [3] * 5


def test_a_shorter_list_is_a_prefix_and_later_blocks_depend_on_the_dataset():
    first, second = targets(_dataset("a")), targets(_dataset("b"))
    assert targets(_dataset("a"), 10) == first[:10] == second[:10]
    assert first[10:] != second[10:]
    with pytest.raises(ValueError):
        targets(_dataset("a"), 12)
