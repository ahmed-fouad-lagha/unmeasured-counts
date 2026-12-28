"""The recommended interval from a published file: format, questions by name, and coverage."""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np
import pytest

from unmeasured_counts import interval, releases
from unmeasured_counts.certificates import certify, fission, frechet_interval
from unmeasured_counts.interval import TAU, count_interval, split_direction
from unmeasured_counts.junction_tree import CountLP
from unmeasured_counts.published import PublishedRelease
from unmeasured_counts.releases import cdp_rho, run_mst, run_tree

LABELS = {"sex": ("female", "male"), "region": ("north", "south", "east", "west"), "age": (0, 1, 2)}
CARDS = tuple(len(values) for values in LABELS.values())
QUESTION = {"region": "north", "sex": "male", "age": 1}  # not in the order of the attributes


def _records(rare: tuple[int, ...] = ()) -> np.ndarray:
    rng = np.random.default_rng(3)
    records = np.stack([rng.integers(q, size=6000) for q in CARDS], axis=1)
    records[:, 2] = np.where(rng.random(6000) < 0.6, records[:, 1] % 3, records[:, 2])
    for value in rare:  # keep only a few records of this region
        records[np.flatnonzero(records[:, 1] == value)[5:], 1] = 0
    return records


@pytest.mark.parametrize("rare", [(), (1,), (1, 2)])  # nothing moved, one value moved last, two merged
def test_a_saved_mst_release_gives_the_same_tables_and_intervals(tmp_path, rare):
    release = run_mst(_records(rare), CARDS, 3.0, 1e-9, np.random.default_rng(1), selection_iterations=200)
    assert release.compression.cardinalities[1] == (3 if len(rare) == 2 else 4)
    published = PublishedRelease(release, LABELS, split_seed=5)
    published.save(tmp_path / "release.json")
    loaded = PublishedRelease.load(tmp_path / "release.json")
    assert loaded.attributes == LABELS and loaded.release.edges == release.edges
    for a, b in zip(loaded.release.compression.maps, release.compression.maps):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(loaded.release.twoway_vector, release.twoway_vector)
    np.testing.assert_array_equal(np.concatenate(loaded.release.oneway), np.concatenate(release.oneway))
    assert loaded.interval(QUESTION) == published.interval(QUESTION)
    if len(rare) == 2:
        low, high = loaded.interval(QUESTION | {"region": "south"})
        assert low == 0 and high < 10 * release.oneway_stddev  # its one-way count shows that it is rare


def test_tables_may_list_their_attributes_in_any_order(tmp_path):
    release = run_tree(_records(), CARDS, ((0, 1), (1, 2)), 1.0, 1e-9, np.random.default_rng(2))
    path = tmp_path / "release.json"
    PublishedRelease(release, LABELS).save(path)
    content = json.loads(path.read_text())
    assert "one_way" not in content and "split_seed" not in content
    content["tables"][0] = {"attributes": ["region", "sex"],
                            "counts": np.transpose(content["tables"][0]["counts"]).tolist()}
    path.write_text(json.dumps(content))
    loaded = PublishedRelease.load(path)
    np.testing.assert_array_equal(loaded.release.twoway_vector, release.twoway_vector)
    with pytest.raises(ValueError, match="choose one"):
        loaded.interval(QUESTION)
    assert loaded.interval(QUESTION, split_seed=7) == count_interval(release, (0, 1, 2), (1, 0, 1), 7)


def test_wrong_questions_and_a_second_split_are_refused():
    release = run_tree(_records(), CARDS, ((0, 1),), 1.0, 1e-9, np.random.default_rng(2))
    published = PublishedRelease(release, LABELS, split_seed=5)
    for question, message in (({"height": 1}, "Unknown attribute"), ({"sex": "other"}, "Unknown value"),
                              (QUESTION, "No released table")):
        with pytest.raises(ValueError, match=message):
            published.interval(question)
    with pytest.raises(ValueError, match="another one"):
        published.interval({"sex": "male"}, split_seed=6)


@pytest.mark.parametrize("edges, question", [
    (((0, 1), (1, 2)), {"region": "north"}),  # one attribute
    (((0, 1), (1, 2)), {"sex": "male"}),
    (((0, 1, 2),), {"sex": "male", "age": 1}),  # part of a released three-way table
])
def test_questions_that_a_released_table_answers(edges, question):
    records, names = _records(), list(LABELS)
    count = np.all([records[:, names.index(n)] == LABELS[n].index(v) for n, v in question.items()], axis=0).sum()
    rng, reps, covered = np.random.default_rng(6), 80, 0
    for seed in range(reps):
        published = PublishedRelease(run_tree(records, CARDS, edges, 1.0, 1e-9, rng), LABELS, split_seed=seed)
        low, high = published.interval(question)
        covered += low <= count <= high
        assert high - low < 60 * published.release.twoway_stddev  # noise only: the tables fix the count
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)


def test_the_level_under_mst_includes_the_noise_that_decides_what_is_merged(monkeypatch):
    """Region "south" has a true count near the merging threshold, so that some releases merge it."""
    sd = np.sqrt(9 / (2 * cdp_rho(1.0, 1e-9)))  # of the one-way log
    records = _records((1, 2))
    rows = np.flatnonzero(records[:, 1] == 0)[:int(2 * sd)]
    records[rows, 1], records[rows, 0] = 1, 1
    count = int(((records[:, 1] == 1) & (records[:, 0] == 1)).sum())

    class Product:  # stands in for the slow model fit, which only affects the choice of the tree
        def project(self, names):
            return self

        def datavector(self):
            return np.zeros(1)

    monkeypatch.setattr(releases, "_selection_fit", lambda *_: (Product(), range(len(CARDS))))
    rng, reps, covered, kept = np.random.default_rng(8), 150, 0, 0
    for seed in range(reps):
        release = run_mst(records, CARDS, 1.0, 1e-9, rng)
        kept += not release.compression.merged(1, 1)
        low, high = count_interval(release, (0, 1), (1, 1), seed)
        covered += low <= count <= high
    assert 0 < kept < reps
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)


def test_the_interval_is_the_intersection_and_covers():
    records, edges, scope, cell = _records(), ((0, 1), (1, 2)), (0, 1, 2), (1, 0, 1)
    table = np.zeros(CARDS)
    table[cell] = 1.0
    model = CountLP(CARDS, edges, scope, table)
    low_id, up_id = model.identified_interval_at(model.clique_counts(records))
    rng, reps, covered = np.random.default_rng(4), 200, 0
    for seed in range(reps):
        release = run_tree(records, CARDS, edges, 1.0, 1e-9, rng)
        low, high = count_interval(release, scope, cell, seed)
        split = fission(release.twoway_vector, release.twoway_stddev, TAU, np.random.default_rng(seed))
        parts = (certify(split_direction(release, model, split), split[1], split[3], 0.025),
                 frechet_interval(edges, CARDS, scope, cell, release.twoway_vector, release.twoway_stddev, 0.025))
        crossed = max(p[0] for p in parts) > min(p[1] for p in parts)
        choose = (min, max) if crossed else (max, min)
        assert (low, high) == (choose[0](p[0] for p in parts), choose[1](p[1] for p in parts))
        covered += low <= low_id + 1e-6 and high >= up_id - 1e-6
    assert covered / reps >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / reps)


def _exact(records: np.ndarray, edges) -> np.ndarray:
    return np.concatenate([np.bincount(np.ravel_multi_index(tuple(records[:, list(e)].T), [CARDS[v] for v in e]),
                                       minlength=int(np.prod([CARDS[v] for v in e]))) for e in edges]).astype(float)


def test_frechet_interval_uses_every_pair_of_a_cycle_and_a_table_of_the_target():
    records, scope, cell = _records(), (0, 1, 2), (1, 0, 1)
    pairs, sigma, rng = ((0, 1), (1, 2), (0, 2)), 20.0, np.random.default_rng(9)
    trees = [frechet_interval(edges, CARDS, scope, cell, _exact(records, edges), 1e-9)
             for edges in combinations(pairs, 2)]
    exact = max(low for low, _ in trees), min(high for _, high in trees)
    assert frechet_interval(pairs, CARDS, scope, cell, _exact(records, pairs), 1e-9) == pytest.approx(exact, abs=1e-4)
    count = np.all(records == cell, axis=1).sum()
    for edges, ends in ((pairs, exact), (((0, 1), scope), (count, count))):
        y = _exact(records, edges)
        noisy = np.array([frechet_interval(edges, CARDS, scope, cell, y + rng.normal(0, sigma, y.size), sigma)
                          for _ in range(400)])
        covered = np.mean((noisy[:, 0] <= ends[0] + 1e-4) & (noisy[:, 1] >= ends[1] - 1e-4))
        assert covered >= 0.95 - 4 * np.sqrt(0.05 * 0.95 / 400)


def test_a_release_with_a_large_junction_tree_uses_the_tables_inside_the_target(monkeypatch):
    records = np.hstack([_records(), _records()[::-1]])
    cards, scope, cell = CARDS + CARDS, (0, 1, 2), (1, 0, 1)
    release = run_tree(records, cards, tuple(combinations(range(6), 2)), 1.0, 1e-9, np.random.default_rng(2))
    monkeypatch.setattr(interval, "MAX_CELLS", 100)  # the six attributes have 576 cells together, three have 24
    part = interval.tables_inside(release, scope)
    assert part.edges == ((0, 1), (0, 2), (1, 2))
    assert count_interval(release, scope, cell, 3) == count_interval(part, scope, cell, 3)
    monkeypatch.setattr(interval, "MAX_CELLS", 10)
    with pytest.raises(ValueError, match="more than 10"):
        count_interval(release, scope, cell, 3)
