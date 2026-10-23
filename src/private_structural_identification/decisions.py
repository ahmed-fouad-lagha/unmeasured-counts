"""Threshold decisions from already-computed confidence intervals.

No privacy mechanism, direction selection, or statistical fitting occurs here.
Decision codes: -1 unresolved, 0 certify theta <= tau, 1 certify theta > tau.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import beta


def certify_thresholds(lower, upper, thresholds, failed=None) -> np.ndarray:
    """Return a release-by-threshold matrix; flagged outputs always abstain."""
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    thresholds = np.asarray(thresholds, float)
    if lower.ndim != 1 or upper.shape != lower.shape or not lower.size:
        raise ValueError("Endpoint arrays must be nonempty matching vectors.")
    if thresholds.ndim != 1 or not thresholds.size or not np.isfinite(thresholds).all():
        raise ValueError("Thresholds must be a nonempty finite vector.")
    if not np.isfinite(lower).all() or not np.isfinite(upper).all() or np.any(lower > upper):
        raise ValueError("Endpoints must be finite and ordered.")
    flags = np.zeros(lower.size, bool) if failed is None else np.asarray(failed)
    if flags.shape != lower.shape or flags.dtype.kind != "b":
        raise ValueError("Failure flags must be a matching boolean vector.")
    result = np.where(lower[:, None] > thresholds, 1,
                      np.where(upper[:, None] <= thresholds, 0, -1)).astype(np.int8)
    result[flags] = -1
    return result


def decision_outcomes(decisions, truth, thresholds) -> dict[str, np.ndarray]:
    """Classify outcomes against scalar or per-release population truth.

    Incorrect yes means truth <= tau; incorrect no means truth > tau.
    Truth equality is therefore a no answer, never an above-threshold answer.
    """
    decisions, thresholds = np.asarray(decisions), np.asarray(thresholds, float)
    truth = np.asarray(truth, float)
    if (decisions.ndim != 2 or thresholds.shape != (decisions.shape[1],)
            or not np.isin(decisions, [-1, 0, 1]).all()
            or truth.ndim > 1 or (truth.ndim == 1 and truth.shape != (decisions.shape[0],))
            or not np.isfinite(truth).all() or not np.isfinite(thresholds).all()):
        raise ValueError("Invalid decision matrix, thresholds, or truth.")
    truth = np.broadcast_to(truth, (decisions.shape[0],))
    correct_answer = (truth[:, None] > thresholds).astype(np.int8)
    unresolved = decisions == -1
    return {"correct": (~unresolved) & (decisions == correct_answer),
            "incorrect": (~unresolved) & (decisions != correct_answer),
            "unresolved": unresolved}


def binomial_interval(counts, total: int, alpha: float = .05):
    """Pointwise two-sided Clopper-Pearson bounds, including boundary counts."""
    counts = np.asarray(counts)
    if (not isinstance(total, (int, np.integer)) or isinstance(total, bool) or total < 1
            or not np.isfinite(counts).all() or np.any(counts != np.floor(counts))
            or np.any(counts < 0) or np.any(counts > total) or not 0 < alpha < 1):
        raise ValueError("Invalid binomial counts, denominator, or significance.")
    lower = beta.ppf(alpha / 2, counts, total - counts + 1)
    upper = beta.ppf(1 - alpha / 2, counts + 1, total - counts)
    return np.where(counts == 0, 0., lower), np.where(counts == total, 1., upper)
