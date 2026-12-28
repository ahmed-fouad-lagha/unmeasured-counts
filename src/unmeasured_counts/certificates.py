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
  certificate, whose median excess z sigma kappa* attains the lower bound for an
  endpoint at the level of z when the noise is small (manuscript, Theorem 2).
- references: the truth (oracle), the uniform distribution (data-free), or the projection
  of the fission half f = y + tau W onto the marginal cone (fission), certified on
  g = y - W / tau, which is independent of f.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations

import cvxpy as cp
import numpy as np
from scipy.stats import chi2, norm

from unmeasured_counts.junction_tree import CountLP, Scope, margin_rows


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


def _solve(problem: cp.Problem, *equivalents: cp.Problem) -> None:
    """Solve with Clarabel; if it fails, try problems with the same variables and the same
    solution, then SCS (slow on large problems)."""
    attempts = [(p, {"solver": "CLARABEL"}) for p in (problem, *equivalents)]
    for attempt, options in (*attempts, (problem, {"solver": "SCS", "eps": 1e-8, "max_iters": 200_000})):
        try:
            attempt.solve(**options)
        except cp.error.SolverError:
            continue
        if attempt.status in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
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
        tol = 1e-7 * max(1.0, abs(value), float(np.abs(b_ref).max()))  # width only, not validity
        if not upper and value <= tol and np.all(model.c >= 0):  # w = 0 is feasible and shortest
            directions.append(np.zeros(model.k))
            continue
        w, delta = cp.Variable(model.k), cp.Variable(model.M.shape[0])
        reduced = model.A.T @ w + model.M.T @ delta
        if upper:  # dual of max c^T mu: A^T w + M^T delta >= c, value w^T b_ref = U(b_ref)
            feasible, slack = reduced >= model.c, value + tol - b_ref @ w
        else:
            feasible, slack = reduced <= model.c, b_ref @ w - value + tol
        size = max(1.0, float(np.abs(b_ref).max()))
        _solve(cp.Problem(cp.Minimize(cp.sum_squares(cp.multiply(s, w))), [feasible, slack >= 0]),
               cp.Problem(cp.Minimize(cp.norm(cp.multiply(s, w))), [feasible, slack / size >= 0]))
        directions.append(fold(model, np.asarray(w.value, dtype=np.float64), upper))
    return Directions(*directions)


def endpoint_modulus(model: CountLP, tables: np.ndarray, radius: float) -> float:
    """max {U(b) - U(b0) : b achievable, ||b - b0|| <= radius} at b0 = A tables.

    With radius sigma (z_alpha + z_q) this is the lower bound on the q-quantile of the
    excess of any valid upper bound (manuscript, Theorem 2), at every noise level and also
    when b0 has zero cells. It is at most radius * kappa*, with equality for small radius."""
    tables = np.asarray(tables, dtype=np.float64)
    up = model.identified_interval_at(tables)[1]
    d = cp.Variable(model.N)  # (mu - tables) / radius
    constraints = [cp.norm(model.A @ d) <= 1, d >= -tables / radius]
    if model.M.shape[0]:
        constraints.append(model.M @ d == 0)
    problem = cp.Problem(cp.Maximize(model.c @ d), constraints)
    _solve(problem)
    return float(model.c @ tables + radius * problem.value - up)


def project_to_cone(model: CountLP, f: np.ndarray, sd: np.ndarray | None = None) -> np.ndarray:
    """Clique tables mu of the histogram whose marginals are closest to f in least
    squares, weighted by 1 / sd^2 if sd is given:
    argmin ||(A mu - f) / sd||^2 subject to M mu = 0, mu >= 0, made exactly
    consistent (the solver meets M mu = 0 only to its tolerance, and directions need
    the tables of a histogram)."""
    mu = cp.Variable(model.N, nonneg=True)
    constraints = [model.M @ mu == 0] if model.M.shape[0] else []
    residual = model.A @ mu - f
    if sd is not None:
        residual = cp.multiply(np.min(sd) / sd, residual)
    _solve(cp.Problem(cp.Minimize(cp.sum_squares(residual)), constraints),
           cp.Problem(cp.Minimize(cp.norm(residual)), constraints))
    return model.consistent_tables(np.asarray(mu.value, dtype=np.float64))


def shrink_reference(model: CountLP, f: np.ndarray, sd_f: float, sigma: float,
                     oneway: Sequence[np.ndarray]) -> np.ndarray:
    """Reference tables of SHRINK: f shrunk toward the product p of the noisy one-way
    marginals, then projected onto the cone.

    Empirical Bayes: each released cell is modelled as N(p_i, theta p_i) and f_i as that cell
    plus N(0, sd_f^2). theta is the moment estimate over the scope's table, so a scope whose
    marginal is far from the product keeps f and one close to it moves to p. The model
    affects width only: f and the one-way log are independent of the noise in g."""
    p = model.A @ model.product_tables(oneway)
    variance = np.empty(model.k)
    for i in range(len(model.scopes)):
        rows = model.scope_rows(i)
        theta = max(0.0, float(((f[rows] - p[rows]) ** 2 - sd_f ** 2).sum() / p[rows].sum()))
        variance[rows] = np.maximum(theta * p[rows], 0.01 * sigma ** 2)
    precision = 1 / sd_f ** 2 + 1 / variance
    return project_to_cone(model, (f / sd_f ** 2 + p / variance) / precision, np.sqrt(1 / precision))


def certify(directions: Directions, y: np.ndarray, sigma: np.ndarray | float,
            alpha: float = 0.05) -> tuple[float, float]:
    """Gaussian certificate [lower, upper], each endpoint at alpha / 2. The lower end is
    clipped at 0, which is valid for count targets."""
    sd = np.broadcast_to(np.asarray(sigma, dtype=np.float64), np.shape(y))
    z = norm.isf(alpha / 2)
    upper = float(directions.upper @ y + z * np.linalg.norm(sd * directions.upper))
    lower = float(directions.lower @ y - z * np.linalg.norm(sd * directions.lower))
    return max(lower, 0.0), upper


def intersect(*intervals: tuple[float, float]) -> tuple[float, float]:
    """The common part of several intervals for one count. If their error levels add up to alpha, it
    covers what they all target with probability at least 1 - alpha, however they depend on each
    other. When they do not overlap, at least one of them misses and the result has low > high."""
    return max(low for low, _ in intervals), min(high for _, high in intervals)


def fission(y: np.ndarray, sigma: float, tau: float, rng: np.random.Generator):
    """Split y + noise N(0, sigma^2) into independent f = y + tau W and g = y - W / tau
    (Leiner et al., 2023). Returns f, g and their noise sds."""
    w = rng.normal(0.0, sigma, np.shape(y))
    return y + tau * w, y - w / tau, sigma * np.sqrt(1 + tau ** 2), sigma * np.sqrt(1 + tau ** -2)


def simultaneous_interval(model: CountLP, y: np.ndarray, sigma: float, alpha: float = 0.05) -> tuple[float, float]:
    """SIMULTANEOUS baseline: the classical simultaneous strict bound, for a tree release.

    With probability 1 - alpha the projection of the noise onto L = range(A), of dimension
    d, has norm at most r = sigma * sqrt(chi2_d quantile), so w'P y + r ||P w|| is an upper
    bound at every dual-feasible w at once and w may be optimized on the same y. The optimum
    is the largest target over histograms whose marginals lie within r of P y. As in the
    other certificates, solver accuracy affects width only. If no histogram is that close,
    the interval is [0, inf)."""
    normal = model.tree_constraints()
    center = y - normal.T @ (normal @ y)
    radius = sigma * float(np.sqrt(chi2.isf(alpha, model.k - len(normal))))
    if np.linalg.norm(model.A @ project_to_cone(model, center) - center) > radius:
        return 0.0, np.inf
    scale = max(1.0, float(np.abs(center).max()))
    ends = []
    for upper in (True, False):
        sign = 1.0 if upper else -1.0
        w, delta = cp.Variable(model.k), cp.Variable(model.M.shape[0])
        reduced = model.A.T @ w + model.M.T @ delta
        _solve(cp.Problem(cp.Minimize(sign * (center / scale) @ w + (radius / scale) * cp.norm(w)),
                          [sign * (reduced - model.c) >= 0]))
        folded = fold(model, np.asarray(w.value, dtype=np.float64), upper)
        inside = folded - normal.T @ (normal @ folded)
        ends.append(float(inside @ center + sign * radius * np.linalg.norm(inside)))
    return max(ends[1], 0.0), ends[0]


def box_interval(model: CountLP, y: np.ndarray, sigma: float, alpha: float = 0.05) -> tuple[float, float]:
    """BOX baseline: Bonferroni intervals on every released cell, then the range of the
    target over histograms whose marginals lie in that box."""
    z = norm.isf(alpha / (2 * model.k))
    low, high = model.interval_over_box(y - z * sigma, y + z * sigma)
    return max(low, 0.0), high


def frechet_interval(scopes: Sequence[Scope], cardinalities: Sequence[int], target_scope: Scope,
                     target_cell: Sequence[int], y: np.ndarray, sigma: float,
                     alpha: float = 0.05) -> tuple[float, float]:
    """FRECHET baseline: certificates of the bounds that the released counts inside the target
    imply, with no linear program.

    The scopes together contain every target attribute. If one scope contains them all, the target is
    measured, and both ends bound its estimate. Otherwise the parts of the target are the released
    pairs inside it and its attributes in no such pair. If the parts form no cycle, n_p counts the
    records that agree with the target cell on part p, d_v is the number of parts with attribute v
    and n is the total, then

        max(0, sum_p n_p - sum_v (d_v - 1) n_v - (c - 1) n) <= count <= min_p n_p,

    where c is the number of trees that the parts form. Without a released pair inside the target
    these are the Frechet bounds of its one-way counts. Parts with a cycle give one such lower
    bound for every largest set of parts without one, and the interval takes the best. y holds the noisy tables of the scopes. Each
    linear function is estimated by its minimum-variance unbiased combination of the tables. The
    lower end is the largest of the lower bounds, each at alpha / (2 #bounds); the upper end is the
    smallest of the bounds on the n_p, each at alpha / (2 #parts). The interval covers the identified interval of the release.
    The scopes must not depend on the noise in y."""
    starts = np.cumsum([0] + [int(np.prod([cardinalities[v] for v in s])) for s in scopes])
    value = dict(zip(target_scope, target_cell))

    def rows(i: int, attribute: int | None) -> np.ndarray:
        """Per value of the attribute (or for the total), the indicator of its cells in table i."""
        out = np.zeros((1 if attribute is None else cardinalities[attribute], starts[-1]))
        out[:, starts[i]:starts[i + 1]] = margin_rows(scopes[i], cardinalities, attribute)
        return out

    home = {v: next(i for i, s in enumerate(scopes) if v in s) for v in {v for s in scopes for v in s}}
    agree = np.vstack([rows(i, v) - rows(home[v], v) for i, s in enumerate(scopes) for v in s if home[v] != i]
                      + [rows(i, None) - rows(0, None) for i in range(1, len(scopes))]
                      + [np.zeros((1, starts[-1]))])  # differences whose true value is zero
    count = {v: rows(home[v], v)[value[v]] for v in target_scope}
    total = rows(0, None)[0]

    def agreeing(i: int, attributes: Sequence[int]) -> np.ndarray:
        """The cells of table i that agree with the target on the given attributes."""
        return np.prod([rows(i, v)[value[v]] for v in attributes], axis=0)

    whole = next((i for i, s in enumerate(scopes) if set(target_scope) <= set(s)), None)
    if whole is not None:
        parts = lower = agreeing(whole, target_scope)[None]
    else:
        pairs = [i for i, s in enumerate(scopes) if len(s) == 2 and set(s) <= set(target_scope)]
        inside = {i: agreeing(i, scopes[i]) for i in pairs}
        parts = np.stack([*inside.values(), *(count[v] for v in target_scope if not any(v in scopes[i] for i in pairs))])
        forests = _largest_forests({i: scopes[i] for i in pairs})
        # every pair of a forest joins two components: + n_p - n_u - n_v, and + n for their overlap
        lower = np.stack([sum(count[v] for v in target_scope) - (len(target_scope) - 1) * total
                          + sum(inside[i] - count[scopes[i][0]] - count[scopes[i][1]] + total for i in forest)
                          for forest in forests])
    functions = np.vstack([parts, lower])
    weights = functions - np.linalg.lstsq(agree @ agree.T, agree @ functions.T, rcond=1e-10)[0].T @ agree
    centre, spread = weights @ y, sigma * np.linalg.norm(weights, axis=1)
    split = len(parts)
    high = float((centre[:split] + norm.isf(alpha / (2 * split)) * spread[:split]).min())
    low = float((centre[split:] - norm.isf(alpha / (2 * len(lower))) * spread[split:]).max())
    return max(0.0, low), high


def _largest_forests(edges: dict[int, Scope]) -> list[tuple[int, ...]]:
    """The largest sets of edges without a cycle; one set, all edges, if there is no cycle."""
    def acyclic(chosen: tuple[int, ...]) -> bool:
        component = {v: v for i in chosen for v in edges[i]}
        for i in chosen:
            a, b = (component[v] for v in edges[i])
            if a == b:
                return False
            component = {v: a if c == b else c for v, c in component.items()}
        return True

    for size in range(len(edges), -1, -1):
        if forests := [chosen for chosen in combinations(edges, size) if acyclic(chosen)]:
            return forests
    return [()]
