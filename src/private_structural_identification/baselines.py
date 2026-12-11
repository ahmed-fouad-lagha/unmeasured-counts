"""Simple valid baselines that a reader would try before a target-aware certificate.

CELL-CP
    For a target that is one released cell, an exact interval from that cell
    alone: the Clopper-Pearson interval at alpha_samp, evaluated over the count
    range allowed by the release noise at alpha_priv (two-sided, one cell). This
    is BOX-CP with k = 1, so no budget is split across cells.

LOCAL-BOX-CP
    BOX-CP restricted to the released scopes inside the target's own variables.
    The joint of those variables is optimized over the box of the local cells
    only. The Bonferroni split covers k_local cells instead of all k, and the LP
    drops the other scopes, which can only widen the identified set, so the
    interval stays valid. The local scopes are chosen from the target's
    variables alone, before any data are seen.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.domains import Domain
from private_structural_identification.sampling import (
    JointSamplingPrivacyBudget,
    NoiseDistribution,
    SamplingBound,
    box_confidence_region,
)
from private_structural_identification.workloads import marginal_operator


def release_rows(cardinalities: Sequence[int], scopes: Sequence[tuple[int, ...]]) -> list[slice]:
    """Row slice of each scope in a release laid out as ``workloads.marginal_operator``."""
    slices, start = [], 0
    for scope in scopes:
        size = int(np.prod([cardinalities[v] for v in scope]))
        slices.append(slice(start, start + size))
        start += size
    return slices


def cell_interval(
    noisy_cell: float,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    sampling_bound: SamplingBound = "clopper_pearson",
    noise: NoiseDistribution = "laplace",
) -> tuple[float, float]:
    """CELL-CP: a valid interval for one released cell from its noisy value alone."""
    box = box_confidence_region(np.ones((1, 1)), np.array([noisy_cell]), sample_size,
                                privacy_scale, budget=budget, sampling_bound=sampling_bound,
                                noise=noise)
    return float(max(box.lower[0], 0.0)), float(min(box.upper[0], 1.0))


def local_scopes(scopes: Sequence[tuple[int, ...]], target_scope: Sequence[int]) -> list[int]:
    """Indices of the released scopes contained in the target's variables."""
    variables = set(target_scope)
    return [i for i, scope in enumerate(scopes) if set(scope) <= variables]


def local_box_interval(
    cardinalities: Sequence[int],
    scopes: Sequence[tuple[int, ...]],
    noisy_workload: np.ndarray,
    target_scope: Sequence[int],
    target_table: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    sampling_bound: SamplingBound = "clopper_pearson",
    noise: NoiseDistribution = "laplace",
) -> tuple[float, float, bool]:
    """LOCAL-BOX-CP interval ``(lower, upper, failed)`` for c(x) = table[x_target_scope].

    ``failed`` is True when the local box is empty (no distribution fits it); the
    interval is then the trivial range of the target, as for BOX.
    """
    table = np.asarray(target_table, dtype=np.float64)
    trivial = (float(table.min()), float(table.max()))
    chosen = local_scopes(scopes, target_scope)
    if not chosen:
        return (*trivial, False)
    variables = sorted(set(target_scope))
    position = {v: i for i, v in enumerate(variables)}
    domain = Domain([cardinalities[v] for v in variables])
    local = [tuple(position[v] for v in scopes[i]) for i in chosen]
    A = marginal_operator(domain, local)
    rows = release_rows(cardinalities, scopes)
    release = np.asarray(noisy_workload, dtype=np.float64)
    b = np.concatenate([release[rows[i]] for i in chosen])
    order = [list(target_scope).index(v) for v in variables]
    c = np.transpose(table, order).ravel()
    result = interval_structural_bounds(box_confidence_region(
        A, b, sample_size, privacy_scale, budget=budget, sampling_bound=sampling_bound,
        domain=domain, noise=noise), c)
    if not result.success:
        return (*trivial, True)
    return float(result.lower), float(result.upper), False
