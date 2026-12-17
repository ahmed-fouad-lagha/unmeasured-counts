"""Finite-sample certificates for count targets from a Gaussian marginal release.

The release is y = A x + N(0, diag(sigma^2)), with A the released marginal cells and x
the histogram. For any direction w (one weight per released cell), with the exact offset
nu = max_x (c - A^T w)(x) folded into the rows of one released scope (whose indicator e
satisfies A^T e = 1), weak duality gives, for the true histogram,

    c^T x <= (w + nu e)^T A x,

so u = (w + nu e)^T y + z sigma ||w + nu e|| is a valid upper bound with probability
1 - alpha/2 whenever w does not depend on the noise in y. The lower bound is symmetric.
Validity rests only on that independence and on the exact offset, which is computed by
max-sum message passing, so solver accuracy affects width, never coverage.

Directions:
- ``shortest_optimal_direction``: the minimum-norm optimal dual at the marginals of
  reference clique tables (an LP, then a QP). At the true marginals this is the oracle
  certificate, which attains the lower bound z sigma kappa* (manuscript, Theorem 1).
- references: the truth (oracle), the uniform distribution (data-free), or the projection
  of the fission half f = y + tau W onto the marginal cone (fission), certified on
  g = y - W / tau, which is independent of f.
"""
from __future__ import annotations

from dataclasses import dataclass

import cvxpy as cp
import numpy as np
from scipy.stats import norm

from private_structural_identification.junction_tree import CountLP


@dataclass(frozen=True)
class Directions:
    """Folded, exactly dual-feasible directions for the upper and lower endpoints."""

    upper: np.ndarray
    lower: np.ndarray


def fold(model: CountLP, w: np.ndarray, upper: bool) -> np.ndarray:
    """Add the exact offset to w along the fold rows, so that A^T w >= c (upper) or
    A^T w <= c (lower) holds at every cell of the domain."""
    residual = model.c - model.A.T @ w
    offset = model.max_over_domain(residual) if upper else -model.max_over_domain(-residual)
    folded = np.array(w, dtype=np.float64)
    folded[model.fold_rows()] += offset
    return folded


def _solve(problem: cp.Problem) -> None:
    for options in ({"solver": "CLARABEL"}, {"solver": "SCS", "eps": 1e-8, "max_iters": 200_000}):
        try:
            problem.solve(**options)
        except cp.error.SolverError:
            continue
        if problem.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            return
    raise RuntimeError(f"Direction QP failed: {problem.status}")


def shortest_optimal_direction(model: CountLP, tables: np.ndarray, scales: np.ndarray | float = 1.0,
                               interval: tuple[float, float] | None = None) -> Directions:
    """Minimum-norm optimal duals at the reference marginals b_ref = A tables, for the
    nonnegative, consistent clique tables of a histogram. ``scales`` weights the norm
    per row (noise sd); ``interval`` is [L(b_ref), U(b_ref)] if already computed."""
    b_ref = model.A @ np.asarray(tables, dtype=np.float64)
    s = np.broadcast_to(np.asarray(scales, dtype=np.float64), (model.k,))
    low_ref, up_ref = model.identified_interval_at(tables) if interval is None else interval
    directions = []
    for upper, value in ((True, up_ref), (False, low_ref)):
        w, delta = cp.Variable(model.k), cp.Variable(model.M.shape[0])
        reduced = model.A.T @ w + model.M.T @ delta
        tol = 1e-7 * max(1.0, abs(value), float(np.abs(b_ref).max()))  # width only, not validity
        if upper:  # dual of max c^T mu: A^T w + M^T delta >= c, value w^T b_ref = U(b_ref)
            constraints = [reduced >= model.c, b_ref @ w <= value + tol]
        else:
            constraints = [reduced <= model.c, b_ref @ w >= value - tol]
        _solve(cp.Problem(cp.Minimize(cp.sum_squares(cp.multiply(s, w))), constraints))
        directions.append(fold(model, np.asarray(w.value, dtype=np.float64), upper))
    return Directions(*directions)


def project_to_cone(model: CountLP, f: np.ndarray) -> np.ndarray:
    """Clique tables mu of the histogram whose marginals are closest to f in least
    squares: argmin ||A mu - f||^2 subject to M mu = 0, mu >= 0, made exactly
    consistent (the solver meets M mu = 0 only to its tolerance, and directions need
    the tables of a histogram)."""
    mu = cp.Variable(model.N, nonneg=True)
    constraints = [model.M @ mu == 0] if model.M.shape[0] else []
    _solve(cp.Problem(cp.Minimize(cp.sum_squares(model.A @ mu - f)), constraints))
    return model.consistent_tables(np.asarray(mu.value, dtype=np.float64))


def certify(directions: Directions, y: np.ndarray, sigma: np.ndarray | float,
            alpha: float = 0.05) -> tuple[float, float]:
    """Gaussian certificate [lower, upper], each endpoint at alpha / 2. The lower end is
    clipped at 0, which is valid for count targets."""
    sd = np.broadcast_to(np.asarray(sigma, dtype=np.float64), np.shape(y))
    z = norm.isf(alpha / 2)
    upper = float(directions.upper @ y + z * np.linalg.norm(sd * directions.upper))
    lower = float(directions.lower @ y - z * np.linalg.norm(sd * directions.lower))
    return max(lower, 0.0), upper


def fission(y: np.ndarray, sigma: float, tau: float, rng: np.random.Generator):
    """Split y + noise N(0, sigma^2) into independent f = y + tau W and g = y - W / tau
    (Leiner et al., 2023). Returns f, g and their noise sds."""
    w = rng.normal(0.0, sigma, np.shape(y))
    return y + tau * w, y - w / tau, sigma * np.sqrt(1 + tau ** 2), sigma * np.sqrt(1 + tau ** -2)


def box_interval(model: CountLP, y: np.ndarray, sigma: float, alpha: float = 0.05) -> tuple[float, float]:
    """BOX baseline: Bonferroni intervals on every released cell, then the range of the
    target over histograms whose marginals lie in that box."""
    z = norm.isf(alpha / (2 * model.k))
    low, high = model.interval_over_box(y - z * sigma, y + z * sigma)
    return max(low, 0.0), high
