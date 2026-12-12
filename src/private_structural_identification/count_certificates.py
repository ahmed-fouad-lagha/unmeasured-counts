"""Certificates for count targets from Gaussian marginal releases with unknown n.

See ``theory/03_validity_mst_fission.md``. Directions come in proportion form
(lambda, nu) from ``factored_noise_aware_directions``; the offset is folded into one
released scope S (lambda + nu e_S), since e_S^T A x = n for every histogram x. The
certificate for c^T x is then (lambda + nu e_S)^T y +- z * ||sigma (lambda + nu e_S)||_2.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import norm

from private_structural_identification.factored import FactoredWorkload
from private_structural_identification.target_aware import DualDirectionPair


def scope_rows(model: FactoredWorkload, position: int) -> np.ndarray:
    """Released rows of ``model.scopes[position]``."""
    start = int(model.row_offsets[position])
    size = int(np.prod([model.cardinalities[v] for v in model.scopes[position]]))
    return np.arange(start, start + size)


def smallest_scope_rows(model: FactoredWorkload) -> np.ndarray:
    """Rows of the released scope with the fewest cells (least noise when folding nu)."""
    sizes = [int(np.prod([model.cardinalities[v] for v in s])) for s in model.scopes]
    return scope_rows(model, int(np.argmin(sizes)))


def folded(direction: np.ndarray, offset: float, fold_rows: np.ndarray) -> np.ndarray:
    out = np.array(direction, dtype=np.float64, copy=True)
    out[fold_rows] += offset
    return out


def count_endpoints(pairs: Sequence[DualDirectionPair], fold_rows: np.ndarray, release: np.ndarray,
                    row_stddev: np.ndarray | float, alpha: float = 0.05) -> tuple[float, float]:
    """Intersection of the Gaussian count certificates of K direction pairs.

    Each endpoint of each pair uses alpha / (2K) (union bound), so the interval covers
    [L, U] with probability >= 1 - alpha whenever the pairs were chosen independently
    of the release's noise.
    """
    if not pairs:
        raise ValueError("Need at least one direction pair.")
    y = np.asarray(release, dtype=np.float64)
    sd = np.broadcast_to(np.asarray(row_stddev, dtype=np.float64), y.shape)
    z = float(norm.isf(alpha / (2 * len(pairs))))
    low, high = -np.inf, np.inf
    for pair in pairs:
        lam = folded(pair.lambda_upper, pair.nu_upper, fold_rows)
        mu = folded(pair.mu_lower, pair.eta_lower, fold_rows)
        high = min(high, float(lam @ y + z * np.linalg.norm(sd * lam)))
        low = max(low, float(mu @ y - z * np.linalg.norm(sd * mu)))
    return low, high


def box_count_interval(model: FactoredWorkload, release: np.ndarray, row_stddev: np.ndarray | float,
                       alpha: float = 0.05, rows: np.ndarray | None = None) -> tuple[float, float, bool]:
    """BOX in count form: Bonferroni Gaussian intervals on the given released cells
    (all cells by default), then the count LP over that box."""
    y = np.asarray(release, dtype=np.float64)
    sd = np.broadcast_to(np.asarray(row_stddev, dtype=np.float64), y.shape)
    if rows is not None:
        rows = np.asarray(rows, dtype=np.int64)
        y, sd = y[rows], sd[rows]
    z = float(norm.isf(alpha / (2 * y.size)))
    lower, upper = np.maximum(y - z * sd, 0.0), y + z * sd
    return model.interval_over_box(lower, upper, total=None, rows=rows)


def incident_rows(model: FactoredWorkload) -> np.ndarray:
    """Rows of released scopes that share a variable with the target (LOCAL-BOX)."""
    target = set(model.target_scope)
    parts = [scope_rows(model, i) for i, s in enumerate(model.scopes) if target & set(s)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
