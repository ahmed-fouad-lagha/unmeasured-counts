"""The recommended interval for one count, COMBINED: the intersection of the closed-form interval
FRECHET and an optimized certificate, each at half the level (manuscript, Section 5.5).

The optimized certificate is SHRINK-3 when the release has a one-way log, as under MST, and
FISSION-3 otherwise. Both choose their direction on one part of a random split of the noisy
counts and certify it on the other. The split must be drawn once, without looking at the result.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from unmeasured_counts.certificates import (
    Directions,
    certify,
    fission,
    frechet_interval,
    intersect,
    project_to_cone,
    shortest_optimal_direction,
    shrink_reference,
)
from unmeasured_counts.junction_tree import CountLP, Scope, prune_scopes
from unmeasured_counts.releases import MSTRelease, TreeRelease

TAU = 3.0
MAX_CELLS = 100_000  # larger junction trees are skipped, a rule that uses only the released scopes

Split = tuple[np.ndarray, np.ndarray, float, float]  # f, g and their noise sds, from ``fission``


def merged_cell(release: TreeRelease, scope: Scope, cell: Sequence[int]) -> tuple[int, ...]:
    """The target cell in the codes of the released tables."""
    return tuple(int(release.compression.maps[v][value]) for v, value in zip(scope, cell))


def compressed_oneway(release: TreeRelease) -> list[np.ndarray]:
    """The one-way log on the values of the released tables; empty without such a log."""
    if not isinstance(release, MSTRelease):
        return []
    comp = release.compression
    return [np.bincount(m, weights=noisy, minlength=q)
            for m, noisy, q in zip(comp.maps, release.oneway, comp.cardinalities)]


def frechet(release: TreeRelease, scope: Scope, cell: Sequence[int], alpha: float) -> tuple[float, float]:
    """FRECHET from every log of the release; ``cell`` is in the original values."""
    twoway = (release.edges, release.compression.cardinalities, scope, merged_cell(release, scope, cell),
              release.twoway_vector, release.twoway_stddev)
    if not isinstance(release, MSTRelease):
        return frechet_interval(*twoway, alpha)
    cards = release.cardinalities
    oneway = ([(v,) for v in range(len(cards))], cards, scope, cell,
              np.concatenate(release.oneway), release.oneway_stddev)
    return intersect(frechet_interval(*oneway, alpha / 2), frechet_interval(*twoway, alpha / 2))


def split_direction(release: TreeRelease, model: CountLP, split: Split) -> Directions:
    """Direction of SHRINK, or of FISSION when the release has no one-way log."""
    f, _, sd_f, _ = split
    oneway = compressed_oneway(release)
    reference = (shrink_reference(model, f, sd_f, release.twoway_stddev, oneway) if oneway
                 else project_to_cone(model, f))
    return shortest_optimal_direction(model, reference)


def combined(release: TreeRelease, scope: Scope, cell: Sequence[int], direction: Directions, split: Split,
             alpha: float) -> tuple[float, float]:
    """COMBINED for a direction from ``split_direction`` of the same split. The ends cross when one
    of the two intervals has failed."""
    _, g, _, sd_g = split
    return intersect(certify(direction, g, sd_g, alpha / 2), frechet(release, scope, cell, alpha / 2))


def count_interval(release: TreeRelease, scope: Scope, cell: Sequence[int], split_seed: int,
                   alpha: float = 0.05) -> tuple[float, float]:
    """The recommended interval for the number of records with ``records[:, scope] == cell``.

    It covers the whole range of counts that the released tables allow with probability at least
    1 - alpha. If the release merged a value of the cell with others, the count is at most that of
    the merged cell and at most each of its own one-way counts: the upper end bounds these, and the lower
    end is 0. Under MST the probability is over all the noise, including that of the one-way log, which
    decides what is merged. ``split_seed`` generates the random split: fix it before the release is seen, or
    use the one that the agency published. When the two parts of COMBINED do not overlap,
    the result is the shortest interval that contains both."""
    comp, edges = release.compression, release.edges
    missing = set(scope) - {v for edge in edges for v in edge}
    if missing:
        raise ValueError(f"No released table contains the attributes {sorted(missing)}.")
    cards = comp.cardinalities
    table = np.zeros(tuple(cards[v] for v in scope))
    table[merged_cell(release, scope, cell)] = 1.0
    subtree = CountLP(cards, [edges[i] for i in prune_scopes(edges, scope)], scope, table)
    if subtree.N > MAX_CELLS:
        raise ValueError(f"The junction tree has {subtree.N:,} cells, more than {MAX_CELLS:,}.")
    model = CountLP(cards, edges, scope, table)
    split = fission(release.twoway_vector, release.twoway_stddev, TAU, np.random.default_rng(split_seed))
    direction = split_direction(release, model, split)
    _, g, _, sd_g = split
    parts = certify(direction, g, sd_g, alpha / 2), frechet(release, scope, cell, alpha / 2)
    if any(comp.merged(v, value) for v, value in zip(scope, cell)):
        parts = tuple((0.0, high) for _, high in parts)
    low, high = intersect(*parts)
    if low > high:
        low, high = min(p[0] for p in parts), max(p[1] for p in parts)
    return low, max(low, high)
