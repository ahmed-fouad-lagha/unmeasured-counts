"""Marginal-release mechanisms that return their measurement logs.

``run_tree`` measures tables chosen without the data: the pairs of a tree, or larger scopes.

``run_mst`` follows MST as distributed with Private-PGM (``mechanisms/mst.py``,
McKenna, Miklau & Sheldon 2021): zCDP with rho = cdp_rho(epsilon, delta), split in
three equal parts:

1. all 1-way marginal counts with Gaussian noise (log 1);
2. domain compression (values with noisy 1-way count below 3 stddev are merged)
   and a private maximum spanning tree, chosen by the exponential mechanism with
   edge scores ||x_ab - xhat_ab||_1, where xhat is a Private-PGM fit to log 1;
3. the 2-way counts of the tree edges on the compressed domain (log 2), with fresh
   Gaussian noise.

Both take ``discrete=True`` for whole-number noise, the discrete Gaussian, which a real release needs:
the last digits of a floating-point sum can reveal the exact count. The experiments use Gaussian noise.

Neighbouring datasets differ by adding or removing one record (counts, unknown n).
Only log 2 is certified on (the paper's Proposition 1): its noise is
drawn after, and independently of, everything the selection used.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from unmeasured_counts import discrete_gaussian


def cdp_delta(rho: float, epsilon: float) -> float:
    """delta such that rho-zCDP implies (epsilon, delta)-DP.

    Canonne, Kamath & Steinke (NeurIPS 2020), Proposition 12; any alpha > 1 gives a
    valid bound, so the bisection only affects tightness.
    """
    if rho <= 0:
        return 0.0
    a_min, a_max = 1.01, (epsilon + 1) / (2 * rho) + 2
    for _ in range(1000):
        alpha = (a_min + a_max) / 2
        derivative = (2 * alpha - 1) * rho - epsilon + math.log1p(-1.0 / alpha)
        if derivative < 0:
            a_min = alpha
        else:
            a_max = alpha
    delta = math.exp((alpha - 1) * (alpha * rho - epsilon)
                     + alpha * math.log1p(-1 / alpha)) / (alpha - 1.0)
    return min(delta, 1.0)


def cdp_rho(epsilon: float, delta: float) -> float:
    """Largest rho (by bisection) with cdp_delta(rho, epsilon) <= delta."""
    if not (epsilon >= 0 and delta > 0):
        raise ValueError("Need epsilon >= 0 and delta > 0.")
    if delta >= 1:
        return 0.0
    lo, hi = 0.0, epsilon + 1
    for _ in range(1000):
        rho = (lo + hi) / 2
        if cdp_delta(rho, epsilon) <= delta:
            lo = rho
        else:
            hi = rho
    return lo


@dataclass(frozen=True)
class Compression:
    """Per-attribute map from original values to compressed values.

    ``maps[a][v]`` is the compressed code of original value v of attribute a; kept
    values come first (in their original order), then one merged value if any.
    """

    maps: tuple[np.ndarray, ...]

    @property
    def cardinalities(self) -> tuple[int, ...]:
        return tuple(int(m.max()) + 1 for m in self.maps)

    def records(self, records: np.ndarray) -> np.ndarray:
        records = np.asarray(records, dtype=np.int64)
        return np.stack([m[records[:, a]] for a, m in enumerate(self.maps)], axis=1)

    def merged(self, attribute: int, value: int) -> bool:
        """True if the original value shares its compressed code with other values."""
        m = self.maps[attribute]
        return int(np.sum(m == m[value])) > 1


@dataclass(frozen=True, kw_only=True)
class TreeRelease:
    """Noisy 2-way counts of the edges of a tree on the attributes.

    ``twoway`` holds the counts of each pair in ``edges`` on the compressed domain,
    flattened in C order, with Gaussian noise of stddev ``twoway_stddev``. A design chosen
    without the data may also have larger scopes among its ``edges``.
    """

    cardinalities: tuple[int, ...]
    rho: float
    compression: Compression
    edges: tuple[tuple[int, ...], ...]
    twoway: tuple[np.ndarray, ...]
    twoway_stddev: float
    discrete: bool = False  # whole-number noise; the stddev is then the parameter sigma of its law

    @property
    def twoway_vector(self) -> np.ndarray:
        return np.concatenate(self.twoway)


@dataclass(frozen=True, kw_only=True)
class MSTRelease(TreeRelease):
    """Output of ``run_mst``: the tree release (log 2) and the noisy 1-way counts on the
    original domain (log 1, stddev ``oneway_stddev``)."""

    oneway: tuple[np.ndarray, ...]
    oneway_stddev: float


def _counts(records: np.ndarray, scope: Sequence[int], cards: Sequence[int]) -> np.ndarray:
    shape = tuple(cards[v] for v in scope)
    index = np.ravel_multi_index(tuple(records[:, v] for v in scope), shape)
    return np.bincount(index, minlength=int(np.prod(shape))).astype(np.float64)


def _noisy(tables: Sequence[np.ndarray], stddev: float, discrete: bool,
           rng: np.random.Generator) -> tuple[tuple[np.ndarray, ...], float]:
    """The tables with noise, and its stddev, which rounding up makes slightly larger if discrete."""
    if not discrete:
        return tuple(table + rng.normal(0.0, stddev, table.size) for table in tables), float(stddev)
    variance = discrete_gaussian.variance_on_grid(stddev)
    return (tuple(table + discrete_gaussian.sample(variance, table.size, rng) for table in tables),
            math.sqrt(variance))


def _compress(oneway: Sequence[np.ndarray], stddev: float) -> Compression:
    maps = []
    for y in oneway:
        support = y >= 3 * stddev
        kept = int(support.sum())
        m = np.full(y.size, kept, dtype=np.int64)  # merged code
        m[support] = np.arange(kept)
        maps.append(m)
    return Compression(tuple(maps))


def _selection_fit(oneway: Sequence[np.ndarray], stddev: float, compression: Compression,
                   iterations: int):
    """Private-PGM fit to log 1 on the compressed domain, as in MST's ``select``."""
    import jax
    jax.config.update("jax_enable_x64", True)
    import mbi

    cards = compression.cardinalities
    names = tuple(f"x{i}" for i in range(len(cards)))
    measurements = []
    for a, (y, m) in enumerate(zip(oneway, compression.maps)):
        # Counts in compressed-code order (kept values first, in their original
        # order, then the merged cell). A merged cell's summed count has stddev
        # stddev * sqrt(#merged); MST rescales it by 1/sqrt(#merged) so that every
        # cell keeps the same stddev.
        group = np.bincount(m, minlength=cards[a])
        weight = 1.0 / np.sqrt(np.maximum(group, 1))
        y2 = np.bincount(m, weights=y, minlength=cards[a]) * weight
        if np.all(group == 1):
            measurements.append(mbi.LinearMeasurement(y2, (names[a],), stddev=stddev))
        else:
            measurements.append(mbi.LinearMeasurement(
                y2, (names[a],), stddev=stddev, query=_ScaledDatavector(tuple(weight.tolist()))))
    domain = mbi.Domain(names, cards)
    return mbi.estimation.MirrorDescent().estimate(domain, measurements, iters=iterations), names


@dataclass(frozen=True)
class _ScaledDatavector:
    """Query ``factor.datavector() * weight`` (hashable, for mbi's static field)."""

    weight: tuple[float, ...]

    def __call__(self, factor):
        import jax.numpy as jnp
        return factor.datavector() * jnp.asarray(self.weight)


def _exponential_mechanism(scores: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    """MST's exponential mechanism: sensitivity 1, non-monotonic (coefficient 1/2)."""
    logits = 0.5 * epsilon * scores
    logits = logits - logits.max()
    probabilities = np.exp(logits)
    return int(rng.choice(scores.size, p=probabilities / probabilities.sum()))


def run_mst(records: np.ndarray, cardinalities: Sequence[int], epsilon: float, delta: float,
            rng: np.random.Generator, selection_iterations: int = 2500, discrete: bool = False) -> MSTRelease:
    """Run MST on integer records and return its measurement logs (no synthetic data)."""
    records = np.asarray(records, dtype=np.int64)
    cards = tuple(int(c) for c in cardinalities)
    d = len(cards)
    if d < 2:
        raise ValueError("MST needs at least two attributes.")
    rho = cdp_rho(epsilon, delta)
    sigma = float(np.sqrt(3 / (2 * rho)))

    # Log 1: each of the d one-way marginals at stddev sigma * sqrt(d) (rho / 3 in total).
    oneway, oneway_stddev = _noisy([_counts(records, (a,), cards) for a in range(d)], sigma * np.sqrt(d),
                                   discrete, rng)
    compression = _compress(oneway, oneway_stddev)

    # Selection (rho / 3): Kruskal with the exponential mechanism on L1 errors.
    fitted, names = _selection_fit(oneway, oneway_stddev, compression, selection_iterations)
    compressed = compression.records(records)
    ccards = compression.cardinalities
    weights = {}
    for a in range(d):
        for b in range(a + 1, d):
            estimate = np.asarray(fitted.project((names[a], names[b])).datavector(), dtype=np.float64)
            weights[a, b] = float(np.abs(_counts(compressed, (a, b), ccards) - estimate).sum())
    component = list(range(d))

    def find(v):
        while component[v] != v:
            component[v] = component[component[v]]
            v = component[v]
        return v

    em_epsilon = float(np.sqrt(8 * (rho / 3) / (d - 1)))
    edges = []
    candidates = list(weights)
    for _ in range(d - 1):
        candidates = [e for e in candidates if find(e[0]) != find(e[1])]
        scores = np.array([weights[e] for e in candidates])
        a, b = candidates[_exponential_mechanism(scores, em_epsilon, rng)]
        edges.append((a, b))
        component[find(a)] = find(b)

    # Log 2 (rho / 3): the tree's 2-way counts on the compressed domain, fresh noise.
    twoway, twoway_stddev = _noisy([_counts(compressed, e, ccards) for e in edges], sigma * np.sqrt(d - 1),
                                   discrete, rng)
    return MSTRelease(cardinalities=cards, rho=rho, compression=compression, edges=tuple(edges),
                      twoway=twoway, twoway_stddev=twoway_stddev, discrete=discrete,
                      oneway=oneway, oneway_stddev=oneway_stddev)


def random_tree(attributes: int, rng: np.random.Generator) -> tuple[tuple[int, int], ...]:
    """A uniformly random spanning tree on the attributes (Pruefer sequence), as sorted pairs."""
    if attributes == 2:
        return ((0, 1),)
    code = [int(v) for v in rng.integers(attributes, size=attributes - 2)]
    degree = np.bincount(code, minlength=attributes) + 1
    edges = []
    for v in code:
        leaf = int(np.flatnonzero(degree == 1)[0])
        edges.append((min(leaf, v), max(leaf, v)))
        degree[leaf] -= 1
        degree[v] -= 1
    a, b = np.flatnonzero(degree == 1)
    return (*edges, (int(a), int(b)))


def run_tree(records: np.ndarray, cardinalities: Sequence[int], edges: Sequence[tuple[int, ...]],
             epsilon: float, delta: float, rng: np.random.Generator, discrete: bool = False) -> TreeRelease:
    """Release the 2-way counts of a tree that was chosen without the data. ``edges`` may also
    contain larger scopes, whose tables are released in the same way.

    Nothing is selected or compressed, so the whole budget rho measures the edges: one record
    changes one cell of each, which gives stddev sqrt(#edges / (2 rho))."""
    records = np.asarray(records, dtype=np.int64)
    cards = tuple(int(c) for c in cardinalities)
    rho = cdp_rho(epsilon, delta)
    twoway, stddev = _noisy([_counts(records, e, cards) for e in edges], np.sqrt(len(edges) / (2 * rho)),
                            discrete, rng)
    return TreeRelease(cardinalities=cards, rho=rho, edges=tuple(edges), twoway=twoway,
                       compression=Compression(tuple(np.arange(c) for c in cards)),
                       twoway_stddev=stddev, discrete=discrete)
