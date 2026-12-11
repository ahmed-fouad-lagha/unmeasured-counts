"""Shared helpers for the evaluation scripts: paired comparisons and provenance."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMPARISON_TOLERANCE = 1e-7
# Slack for comparing an interval endpoint with an identified bound or the true
# value. Endpoints and identified bounds come from conic and linear programs
# solved to absolute and relative gaps of 1e-8, so they are accurate only to
# about that level: at a slack of 1e-9 a solver can report a lower endpoint of
# 1.7e-9 for a bound that is exactly 0, and the release is scored as a miss.
# The slack equals the solver gap and is more than three orders of magnitude
# below the narrowest mean width of any study (6.5e-5, finite population).
CONTAINMENT_TOLERANCE = 1e-8


def paired_summary(differences: np.ndarray, indices: np.ndarray) -> dict[str, float]:
    """Mean paired difference, percentile bootstrap interval, win and tie rates."""
    means = differences[indices].mean(axis=1)
    return {
        "mean_difference": float(differences.mean()),
        "ci_lower": float(np.quantile(means, .025)),
        "ci_upper": float(np.quantile(means, .975)),
        "win_rate": float(np.mean(differences < -COMPARISON_TOLERANCE)),
        "tie_rate": float(np.mean(np.abs(differences) <= COMPARISON_TOLERANCE)),
    }


def bootstrap_p_value(differences: np.ndarray, indices: np.ndarray) -> float:
    """Two-sided paired bootstrap p-value, floored at the resolution 1 / B."""
    means = differences[indices].mean(axis=1)
    p_value = 2 * min(float((means >= 0).mean()), float((means <= 0).mean()))
    return min(1.0, max(p_value, 1 / len(indices)))


def holm_adjust(comparisons: pd.DataFrame) -> pd.DataFrame:
    """Holm step-down adjustment within each method-comparator family."""
    adjusted = comparisons.copy()
    for _, group in adjusted.groupby(["method", "comparator"], sort=False):
        order = group.p_value.sort_values().index
        m = len(order)
        values = np.maximum.accumulate(
            np.minimum(1.0, (m - np.arange(m)) * adjusted.loc[order, "p_value"].values))
        adjusted.loc[order, "holm_adjusted_p"] = values
        adjusted.loc[order, "reject_holm_05"] = values <= .05
    return adjusted


def clip(lower: float, upper: float, c_min: float, c_max: float) -> tuple[float, float, bool]:
    """Range clipping; crossed endpoints become the full range and are flagged as failures."""
    lower, upper = max(c_min, lower), min(c_max, upper)
    if lower > upper:
        return c_min, c_max, True
    return lower, upper, False


def source_commit() -> str:
    """Current commit, marked dirty when tracked files differ from it."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=True).stdout.strip()
    commit = git("rev-parse", "HEAD")
    return commit + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
