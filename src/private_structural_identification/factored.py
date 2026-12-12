"""Factored certificates: the target-aware certificate without the full joint table.

A marginal workload and a target that depend on few variables each touch the
domain only through tables on small variable sets. Triangulating their
interaction graph gives a junction tree with cliques C_1, ..., C_J. A vector mu
of clique tables ("clique marginals") replaces the joint p:

    A_f mu    released marginals, each read off one clique containing its scope
    c_f^T mu  the target, read off one clique containing its scope
    M mu = 0  neighbouring cliques agree on their separator
    e^T mu = 1  the root clique sums to one

Every joint p maps to a feasible mu (its clique marginals) with A_f mu = A p and
c_f^T mu = c^T p. On a junction tree the converse holds as well, so the factored
identification LP equals the joint one.

The certificate needs only two kinds of domain-wide computations, both done
exactly by max-sum message passing on the tree:

- the offset nu = max_x (c(x) - g(x)) of a direction lambda, where
  g(x) = (A^T lambda)(x) = sum over released cells containing x of lambda, and
- the range (min_x g(x), max_x g(x)) used by the sampling bound.

Validity does not rest on the junction tree being exact: any (lambda, delta, nu)
with A_f^T lambda + M^T delta + nu e >= c_f is dual feasible for the joint LP,
because the clique marginals of a point mass at x are a nonnegative feasible mu.
Offsets are recomputed by exact message passing in any case.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from time import perf_counter

import numpy as np
import scipy.sparse as sp
from scipy.optimize import linprog
from scipy.stats import norm

from private_structural_identification.sampling import JointSamplingPrivacyBudget, NoiseDistribution
from private_structural_identification.target_aware import (
    TWO_VALUED_TOLERANCE,
    DirectionalBound,
    DualDirectionPair,
    TwoValuedSplit,
    endpoints_from_ranges,
)

Scope = tuple[int, ...]


def _linprog(c, **kwargs):
    """HiGHS, retried without presolve when presolve declares the LP infeasible.

    HiGHS presolve can misjudge feasibility when right-hand sides are tiny (about
    1e-9, as in fitted reference marginals); the retry decides on the full model.
    """
    result = linprog(c, method="highs", **kwargs)
    if result.status == 2:
        result = linprog(c, method="highs", options={"presolve": False}, **kwargs)
    return result


def _min_fill_cliques(variables: Sequence[int], scopes: Sequence[Scope],
                      cardinalities: Sequence[int]) -> list[Scope]:
    """Maximal cliques of a min-fill triangulation of the scopes' interaction graph.

    Ties are broken by the size of the clique the elimination creates, then by the
    variable index, so the result is deterministic.
    """
    neighbours: dict[int, set[int]] = {v: set() for v in variables}
    for scope in scopes:
        for a, b in combinations(scope, 2):
            neighbours[a].add(b)
            neighbours[b].add(a)
    remaining = set(variables)
    cliques: list[frozenset[int]] = []
    while remaining:
        def cost(v: int) -> tuple[int, int, int]:
            nbrs = neighbours[v] & remaining
            fill = sum(1 for a, b in combinations(sorted(nbrs), 2) if b not in neighbours[a])
            size = int(np.prod([cardinalities[u] for u in nbrs | {v}], dtype=np.float64))
            return fill, size, v

        v = min(remaining, key=cost)
        nbrs = neighbours[v] & remaining
        for a, b in combinations(sorted(nbrs), 2):
            neighbours[a].add(b)
            neighbours[b].add(a)
        cliques.append(frozenset(nbrs | {v}))
        remaining.remove(v)
    maximal = [c for c in cliques if not any(c < other for other in cliques)]
    unique = sorted({tuple(sorted(c)) for c in maximal})
    return unique


def _projection(clique: Scope, cards: Sequence[int], sub: Scope) -> np.ndarray:
    """For each cell of the clique table (C order), its flat index in the sub-table."""
    shape = tuple(cards[v] for v in clique)
    if not sub:
        return np.zeros(int(np.prod(shape)), dtype=np.int64)
    grid = np.indices(shape).reshape(len(clique), -1)
    position = {v: i for i, v in enumerate(clique)}
    return np.ravel_multi_index(tuple(grid[position[v]] for v in sub),
                                tuple(cards[v] for v in sub))


@dataclass
class FactoredWorkload:
    """Junction-tree representation of released marginals and one target.

    Parameters
    ----------
    cardinalities:
        Cardinalities of all domain variables.
    scopes:
        Released marginal scopes, in release order. Rows of the release are the
        scopes in this order, each in C order over the scope's own variable order
        (the layout of ``workloads.marginal_operator``).
    target_scope, target_table:
        The target c(x) = target_table[x_target_scope], with the table's axes in
        the order of ``target_scope``.
    """

    cardinalities: tuple[int, ...]
    scopes: list[Scope]
    target_scope: Scope
    target_table: np.ndarray
    cliques: list[Scope] = field(init=False)
    parent: list[int] = field(init=False)
    order: list[int] = field(init=False)

    def __post_init__(self) -> None:
        self.cardinalities = tuple(int(q) for q in self.cardinalities)
        self.scopes = [tuple(int(v) for v in s) for s in self.scopes]
        self.target_scope = tuple(int(v) for v in self.target_scope)
        self.target_table = np.asarray(self.target_table, dtype=np.float64)
        if self.target_table.shape != tuple(self.cardinalities[v] for v in self.target_scope):
            raise ValueError("target_table shape must match the target scope's cardinalities.")
        for scope in [*self.scopes, self.target_scope]:
            if len(set(scope)) != len(scope) or any(
                    not 0 <= v < len(self.cardinalities) for v in scope):
                raise ValueError(f"Invalid scope {scope}.")
        if any(len(s) == 0 for s in self.scopes):
            raise ValueError("Released scopes must be nonempty.")

        all_scopes = [*self.scopes, self.target_scope]
        variables = sorted({v for s in all_scopes for v in s})
        self.cliques = _min_fill_cliques(variables, all_scopes, self.cardinalities)
        self._build_tree()
        self._build_layout()

    # -- structure ---------------------------------------------------------------
    def _build_tree(self) -> None:
        """Maximum-weight spanning tree on separator sizes, rooted at clique 0 (Prim)."""
        J = len(self.cliques)
        sets = [set(c) for c in self.cliques]
        in_tree, parent = {0}, [-1] * J
        best = {j: (len(sets[0] & sets[j]), 0) for j in range(1, J)}
        order = [0]
        while len(in_tree) < J:
            j = max(best, key=lambda i: (best[i][0], -i))
            parent[j] = best.pop(j)[1]
            in_tree.add(j)
            order.append(j)
            for i in best:
                weight = len(sets[i] & sets[j])
                if weight > best[i][0]:
                    best[i] = (weight, j)
        self.parent, self.order = parent, order
        # Running intersection: every variable's cliques must form a subtree.
        for v in {v for c in self.cliques for v in c}:
            holders = [j for j in range(J) if v in sets[j]]
            roots = [j for j in holders if self.parent[j] == -1 or v not in sets[self.parent[j]]]
            if len(roots) != 1:
                raise RuntimeError("Clique tree violates the running-intersection property.")

    def separator(self, j: int) -> Scope:
        return tuple(sorted(set(self.cliques[j]) & set(self.cliques[self.parent[j]])))

    def _containing_clique(self, scope: Scope) -> int:
        candidates = [j for j, c in enumerate(self.cliques) if set(scope) <= set(c)]
        if not candidates:
            raise RuntimeError(f"No clique contains scope {scope}.")
        return min(candidates, key=lambda j: (self.clique_size(j), j))

    def clique_size(self, j: int) -> int:
        return int(np.prod([self.cardinalities[v] for v in self.cliques[j]]))

    def _build_layout(self) -> None:
        sizes = [self.clique_size(j) for j in range(len(self.cliques))]
        self.offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        self.N = int(self.offsets[-1])
        cards = self.cardinalities

        rows, cols, start = [], [], 0
        self.row_offsets = []
        for scope in self.scopes:
            j = self._containing_clique(scope)
            proj = _projection(self.cliques[j], cards, scope)
            rows.append(start + proj)
            cols.append(self.offsets[j] + np.arange(sizes[j]))
            self.row_offsets.append(start)
            start += int(np.prod([cards[v] for v in scope]))
        self.k = start
        self.A_f = sp.csr_matrix((np.ones(sum(r.size for r in rows)),
                                  (np.concatenate(rows), np.concatenate(cols))),
                                 shape=(self.k, self.N))

        j = self._containing_clique(self.target_scope)
        self.c_f = np.zeros(self.N)
        proj = _projection(self.cliques[j], cards, self.target_scope)
        self.c_f[self.offsets[j]:self.offsets[j + 1]] = self.target_table.ravel()[proj]

        m_rows, m_cols, m_vals, start = [], [], [], 0
        for j in range(1, len(self.cliques)):
            child = self.order[j]
            sep = self.separator(child)
            width = int(np.prod([cards[v] for v in sep]))
            for clique_index, sign in ((child, 1.0), (self.parent[child], -1.0)):
                proj = _projection(self.cliques[clique_index], cards, sep)
                m_rows.append(start + proj)
                m_cols.append(self.offsets[clique_index] + np.arange(proj.size))
                m_vals.append(np.full(proj.size, sign))
            start += width
        self.num_consistency = start
        self.M = (sp.csr_matrix((np.concatenate(m_vals), (np.concatenate(m_rows),
                                                          np.concatenate(m_cols))),
                                shape=(start, self.N)) if start else sp.csr_matrix((0, self.N)))
        self.e_root = np.zeros(self.N)
        self.e_root[:sizes[0]] = 1.0

    # -- tables ------------------------------------------------------------------
    def tables(self, vector: np.ndarray) -> list[np.ndarray]:
        cards = self.cardinalities
        return [np.asarray(vector[self.offsets[j]:self.offsets[j + 1]]).reshape(
                    tuple(cards[v] for v in c)) for j, c in enumerate(self.cliques)]

    def max_value(self, vector: np.ndarray) -> float:
        """max_x sum_j vector_j[x_{C_j}] by max-sum message passing (exact on the tree)."""
        tables = [t.copy() for t in self.tables(np.asarray(vector, dtype=np.float64))]
        for child in reversed(self.order[1:]):
            parent = self.parent[child]
            sep = set(self.separator(child))
            clique = self.cliques[child]
            message = tables[child].max(axis=tuple(i for i, v in enumerate(clique)
                                                   if v not in sep), keepdims=False)
            shape = tuple(self.cardinalities[v] if v in sep else 1
                          for v in self.cliques[parent])
            tables[parent] = tables[parent] + message.reshape(shape)
        return float(tables[0].max())

    def range_of(self, direction: np.ndarray) -> tuple[float, float]:
        """(min_x g(x), max_x g(x)) for g = A^T direction."""
        g = self.A_f.T @ np.asarray(direction, dtype=np.float64)
        return -self.max_value(-g), self.max_value(g)

    def offsets_for(self, direction: np.ndarray) -> tuple[float, float]:
        """(max_x (c - g)(x), min_x (c - g)(x)): tight offsets nu and eta."""
        residual = self.c_f - self.A_f.T @ np.asarray(direction, dtype=np.float64)
        return self.max_value(residual), -self.max_value(-residual)

    def two_valued_split(self, direction: np.ndarray) -> TwoValuedSplit | None:
        """Split g = A^T direction into a two-valued part plus a small remainder.

        With a two-valued target c in {c0, c1} and (c - g)(x) in [eta, nu] (exact,
        by message passing), g = B + E with B = c - nu in {c0 - nu, c1 - nu} and
        E = nu - (c - g) in [0, nu - eta]. Returned only when nu - eta is at most
        ``TWO_VALUED_TOLERANCE`` times c1 - c0, a rule that uses no data.
        """
        values = np.unique(self.target_table)
        if values.size != 2:
            return None
        nu, eta = self.offsets_for(direction)
        gap = float(values[1] - values[0])
        if nu - eta > TWO_VALUED_TOLERANCE * gap:
            return None
        return TwoValuedSplit(float(values[0]) - nu, float(values[1]) - nu, 0.0, nu - eta)

    # -- distributions -----------------------------------------------------------
    def clique_marginals_of_product(self, marginals: Sequence[np.ndarray]) -> np.ndarray:
        """Clique marginals of the product distribution with the given one-way marginals."""
        parts = []
        for clique in self.cliques:
            table = np.ones(1)
            for v in clique:
                table = np.kron(table, np.asarray(marginals[v], dtype=np.float64))
            parts.append(table)
        return np.concatenate(parts)

    def clique_marginals_of_joint(self, p: np.ndarray) -> np.ndarray:
        """Clique marginals of a joint pmf in C order over all variables."""
        joint = np.asarray(p, dtype=np.float64).reshape(self.cardinalities)
        parts = []
        for clique in self.cliques:
            others = tuple(v for v in range(len(self.cardinalities)) if v not in clique)
            parts.append(joint.sum(axis=others).ravel())
        return np.concatenate(parts)

    def clique_marginals_of_records(self, records: np.ndarray) -> np.ndarray:
        """Empirical clique marginals of integer records (rows = individuals)."""
        records = np.asarray(records, dtype=np.int64)
        parts = []
        for clique in self.cliques:
            shape = tuple(self.cardinalities[v] for v in clique)
            index = np.ravel_multi_index(tuple(records[:, v] for v in clique), shape)
            parts.append(np.bincount(index, minlength=int(np.prod(shape))) / len(records))
        return np.concatenate(parts)

    @property
    def point_identified(self) -> bool:
        """True if c = A^T lambda + nu exactly for some (lambda, nu).

        Tested in clique form: c_f in the span of A_f^T, M^T and e. On a junction
        tree a sum of clique tables vanishes identically iff it is a separator
        reparametrization M^T delta, so the two tests agree.
        """
        if not hasattr(self, "_point_identified"):
            from scipy.sparse.linalg import lsqr
            basis = sp.hstack([self.A_f.T, self.M.T, sp.csr_matrix(self.e_root).T], format="csr")
            z = lsqr(basis, self.c_f, atol=1e-14, btol=1e-14, iter_lim=100_000)[0]
            scale = max(1.0, float(np.max(np.abs(self.c_f))))
            self._point_identified = bool(np.max(np.abs(basis @ z - self.c_f)) <= 1e-9 * scale)
        return self._point_identified

    def workload(self, clique_marginals: np.ndarray) -> np.ndarray:
        return self.A_f @ clique_marginals

    def target_value(self, clique_marginals: np.ndarray) -> float:
        return float(self.c_f @ clique_marginals)

    # -- identification ------------------------------------------------------------
    def _equality_system(self, b: np.ndarray):
        A_eq = sp.vstack([self.A_f, self.M, sp.csr_matrix(self.e_root)], format="csr")
        b_eq = np.r_[np.asarray(b, dtype=np.float64).ravel(), np.zeros(self.num_consistency), 1.0]
        return A_eq, b_eq

    def identified_interval(self, b: np.ndarray, return_solutions: bool = False):
        """[min, max] of the target over clique marginals reproducing the workload b."""
        A_eq, b_eq = self._equality_system(b)
        lo = _linprog(self.c_f, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        up = _linprog(-self.c_f, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        if not lo.success or not up.success:
            raise RuntimeError(f"Factored identification LP failed: {lo.message} / {up.message}")
        interval = (float(lo.fun), float(-up.fun))
        return (interval, lo.x, up.x) if return_solutions else interval


    def local_rows(self, variables: Sequence[int]) -> np.ndarray:
        """Release rows of the scopes contained in ``variables``."""
        inside = set(variables)
        rows = []
        for scope, start in zip(self.scopes, self.row_offsets):
            if set(scope) <= inside:
                size = int(np.prod([self.cardinalities[v] for v in scope]))
                rows.extend(range(start, start + size))
        return np.asarray(rows, dtype=np.int64)

    def local_box_interval(self, noisy_workload: np.ndarray, sample_size: int,
                           privacy_scale: float, budget: JointSamplingPrivacyBudget | None = None,
                           noise: NoiseDistribution = "laplace") -> tuple[float, float, bool]:
        """LOCAL-BOX-CP on clique tables: a Clopper-Pearson box on the cells of the scopes
        inside the target's variables (Bonferroni over those cells only), optimized
        over clique marginals constrained on those cells alone."""
        from private_structural_identification.sampling import box_bounds

        rows = self.local_rows(self.target_scope)
        lower, upper = np.full(self.k, -1.0), np.full(self.k, 2.0)
        if rows.size:
            lower[rows], upper[rows] = box_bounds(
                np.asarray(noisy_workload, dtype=np.float64)[rows], sample_size, privacy_scale,
                budget=budget, sampling_bound="clopper_pearson", noise=noise)
        return self.interval_over_box(lower, upper)

    def interval_over_box(self, lower: np.ndarray, upper: np.ndarray, total: float | None = 1.0,
                          rows: np.ndarray | None = None) -> tuple[float, float, bool]:
        """[min, max] of the target over clique marginals with lower <= A_f mu <= upper.

        ``total=None`` drops the total-mass constraint (count form, unknown n).
        ``rows`` restricts the box to those released rows (``lower``/``upper`` are then
        given for those rows only). Returns ``(low, high, failed)``; ``failed`` marks
        an empty box, for which the trivial range of the target is returned (as BOX
        does; in count form that range is [0, inf) for a nonnegative target).
        """
        A_rows = self.A_f if rows is None else self.A_f[np.asarray(rows, dtype=np.int64)]
        A_ub = sp.vstack([A_rows, -A_rows], format="csr")
        b_ub = np.r_[np.asarray(upper, dtype=np.float64), -np.asarray(lower, dtype=np.float64)]
        if total is None:
            A_eq = self.M.tocsr() if self.num_consistency else None
            b_eq = np.zeros(self.num_consistency) if self.num_consistency else None
        else:
            A_eq = sp.vstack([self.M, sp.csr_matrix(self.e_root)], format="csr")
            b_eq = np.r_[np.zeros(self.num_consistency), float(total)]
        lo = _linprog(self.c_f, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        up = _linprog(-self.c_f, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        if lo.status == 2 or up.status == 2:
            if total is None:  # count form: the only data-free range of a count
                return 0.0 if self.target_table.min() >= 0 else -np.inf, np.inf, True
            return float(self.target_table.min()), float(self.target_table.max()), True
        high = np.inf if (total is None and up.status == 3) else None  # unbounded counts
        if not lo.success or (high is None and not up.success):
            raise RuntimeError(f"Factored box LP failed: {lo.message} / {up.message}")
        return float(lo.fun), float(-up.fun) if high is None else high, False

@dataclass(frozen=True)
class FactoredDirectionResult:
    dual_pair: DualDirectionPair
    reference_identified: tuple[float, float]
    reference_certified: tuple[float, float]
    solver_statuses: tuple[str, str]
    solve_seconds: float


def factored_noise_aware_directions(
    model: FactoredWorkload,
    sample_size: int,
    scale_priv: float,
    reference: np.ndarray,
    budget: JointSamplingPrivacyBudget | None = None,
    noise: NoiseDistribution = "laplace",
    selection: str = "reference_optimal",
    allow_inaccurate: bool = False,
    radius_model: str = "socp",
    fold_rows: np.ndarray | None = None,
    row_scales: np.ndarray | None = None,
) -> FactoredDirectionResult:
    """FACE (``reference_optimal``) or REF (``reference_radius``) selection on clique tables.

    Count form (unknown n): with ``fold_rows`` (the rows of one released scope S),
    the offset is certified as part of the direction, lambda + nu e_S (valid because
    e_S^T A x = n for every histogram x), so the noise radius is computed on that
    folded vector. ``row_scales`` gives per-row noise multipliers (Gaussian only):
    the radius uses scale_priv * row_scales * (folded) direction.

    The SOCP of ``noise_aware.find_noise_aware_dual_directions`` with every
    per-state constraint replaced by its junction-tree form:
    - dual feasibility g + nu >= c becomes A_f^T v + M^T delta + nu e >= c_f;
    - the range bounds g <= g_max and g >= g_min get their own separator
      multipliers.
    ``reference`` is a vector of clique marginals (data independent). The face
    of ``reference_optimal`` is exposed by complementary slackness with a primal
    optimum of the factored reference LP. The returned offsets are recomputed by
    exact message passing, with the same outward guard as the joint version.

    ``radius_model="l1"`` replaces the conic privacy radius by an upper bound that
    is linear in |v| (Laplace: s (2 gamma ||v||_inf + 2 sqrt(gamma) ||v||_1); Gaussian:
    sigma z ||v||_1), so selection is a sparse LP solved by HiGHS. It changes only
    which directions are chosen; every chosen direction is certified exactly.
    """
    started = perf_counter()
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError("Install the optimization extra: pip install -e '.[optimization]'.") from exc
    if selection not in ("reference_optimal", "reference_radius"):
        raise ValueError("Unknown selection mode.")
    budget = budget or JointSamplingPrivacyBudget.equal_split(0.05)
    alpha_s, alpha_p = budget.alpha_samp / 2, budget.alpha_priv / 2
    b_ref = model.workload(reference)
    (id_low, id_up), primal_low, primal_up = model.identified_interval(b_ref, return_solutions=True)
    target_scale = max(1.0, float(np.max(np.abs(model.target_table))))
    check_tol = 2e-7 * target_scale
    k, r = model.k, model.num_consistency
    if np.ptp(model.target_table) == 0:
        value = float(model.target_table.ravel()[0])
        pair = DualDirectionPair(np.zeros(k), value, np.zeros(k), value, True)
        return FactoredDirectionResult(pair, (value, value), (value, value),
                                       ("constant", "constant"), perf_counter() - started)

    h = 0.0 if alpha_s == 0 else float(np.sqrt(np.log(2 / alpha_s) / (2 * sample_size)))
    gamma = float(np.log(2 / alpha_p))
    z_gauss = float(norm.isf(alpha_p / 2))
    AT, MT = model.A_f.T.tocsr(), model.M.T.tocsr()
    if row_scales is not None and noise != "gaussian":
        raise ValueError("row_scales is supported for Gaussian noise only.")
    e_fold = None
    if fold_rows is not None:
        e_fold = np.zeros(k)
        e_fold[np.asarray(fold_rows, dtype=np.int64)] = 1.0

    def solve_endpoint(upper: bool):
        v, offset = cp.Variable(k), cp.Variable()
        g_max, g_min = cp.Variable(), cp.Variable()
        t = cp.Variable(nonneg=True)
        g = AT @ v
        constraints = []
        if r:
            d1, d2, d = cp.Variable(r), cp.Variable(r), cp.Variable(r)
            constraints += [g <= g_max * model.e_root + MT @ d1,
                            g >= g_min * model.e_root - MT @ d2]
            slack = g + MT @ d + offset * model.e_root - model.c_f
        else:
            constraints += [g <= g_max * model.e_root, g >= g_min * model.e_root]
            slack = g + offset * model.e_root - model.c_f
        nv = v if fold_rows is None else v + offset * e_fold
        if row_scales is not None:
            nv = cp.multiply(row_scales, nv)
        if radius_model == "l1":
            a, w = cp.Variable(nonneg=True), cp.Variable(k, nonneg=True)
            constraints += [nv <= w, -nv <= w, nv <= a, -nv <= a]
            if noise == "laplace":
                radius = h * (g_max - g_min) + scale_priv * (
                    2 * gamma * a + 2 * np.sqrt(gamma) * cp.sum(w))
            else:
                radius = h * (g_max - g_min) + scale_priv * z_gauss * cp.sum(w)
        elif noise == "laplace":
            a = cp.Variable(nonneg=True)
            constraints += [nv <= a, -nv <= a,
                            cp.SOC(t, cp.hstack((gamma * a, 2 * np.sqrt(gamma) * nv)))]
            radius = h * (g_max - g_min) + scale_priv * (gamma * a + t)
        else:
            constraints += [cp.SOC(t, nv)]
            radius = h * (g_max - g_min) + scale_priv * z_gauss * t
        value = b_ref @ v + offset
        if selection == "reference_optimal" and model.point_identified:
            # The optimal face is the set of exact representations for every reference.
            constraints.append(slack == 0)
            objective = radius
        elif selection == "reference_optimal":
            primal = primal_up if upper else primal_low
            support = np.flatnonzero(primal > 1e-12)
            complement = np.flatnonzero(primal <= 1e-12)
            constraints.append(slack[support] == 0)
            if complement.size:
                constraints.append(slack[complement] >= 0 if upper else slack[complement] <= 0)
            objective = radius
        else:
            constraints.append(slack >= 0 if upper else slack <= 0)
            objective = radius + (value if upper else -value)
        problem = cp.Problem(cp.Minimize(objective), constraints)
        accepted = (cp.OPTIMAL, cp.OPTIMAL_INACCURATE) if allow_inaccurate else (cp.OPTIMAL,)
        if radius_model == "l1":
            attempts = [{"solver": "HIGHS"}]
        else:
            attempts = [{"solver": "CLARABEL", "tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8,
                         "tol_feas": 1e-8, "max_iter": 300}]
            if allow_inaccurate:
                # Fallbacks change only which direction is found; every returned
                # direction is repaired to exact dual feasibility below.
                attempts += [{"solver": "CLARABEL", "tol_gap_abs": 1e-6, "tol_gap_rel": 1e-6,
                              "tol_feas": 1e-6, "max_iter": 500},
                             {"solver": "SCS", "eps": 1e-7, "max_iters": 200_000}]
        for options in attempts:
            try:
                problem.solve(**options)
            except cp.error.SolverError:
                continue
            if problem.status in accepted and v.value is not None:
                break
        else:
            raise RuntimeError(f"Factored SOCP failed: {problem.status}.")
        vector = np.asarray(v.value, dtype=float).ravel()
        if not np.isfinite(vector).all():
            raise RuntimeError("Factored solver returned non-finite multipliers.")
        return vector, str(problem.status)

    lam, status_up = solve_endpoint(True)
    # A point-identified target (c = A^T lambda + nu exactly) needs one direction for
    # both endpoints, as in the joint version.
    if selection == "reference_optimal" and model.point_identified:
        mu, status_low = lam.copy(), status_up
    else:
        mu, status_low = solve_endpoint(False)
    g_up, g_low = model.range_of(lam), model.range_of(mu)
    guard = 5e-11 * max(target_scale, *map(abs, g_up), *map(abs, g_low))
    nu = model.offsets_for(lam)[0] + guard
    eta = model.offsets_for(mu)[1] - guard
    ref_up, ref_low = float(lam @ b_ref + nu), float(mu @ b_ref + eta)
    if ref_up < id_up - check_tol or ref_low > id_low + check_tol:
        raise RuntimeError("Repaired directions disagree with the reference identification LPs.")
    face_gap = max(ref_up - id_up, id_low - ref_low)
    # An inaccurate solve can land off the optimal face: still a valid certificate,
    # only a less tight one. Refuse it only in strict mode.
    if (selection == "reference_optimal" and face_gap > 1e-8 * target_scale + check_tol
            and not allow_inaccurate):
        raise RuntimeError("Repaired directions leave the reference-optimal face tolerance.")
    residual_up = model.c_f - model.A_f.T @ lam - nu * model.e_root
    residual_low = model.c_f - model.A_f.T @ mu - eta * model.e_root
    exact = bool(model.max_value(-residual_up) <= check_tol and model.max_value(residual_low) <= check_tol)
    pair = DualDirectionPair(lam, float(nu), mu, float(eta), exact)
    return FactoredDirectionResult(pair, (id_low, id_up), (ref_low, ref_up),
                                   (status_up, status_low), perf_counter() - started)


def factored_candidate_directions(
    model: FactoredWorkload,
    sample_size: int,
    scale_priv: float,
    rng: np.random.Generator,
    num_references: int = 300,
    concentration: float = 1.0,
    budget: JointSamplingPrivacyBudget | None = None,
    noise: NoiseDistribution = "laplace",
    allow_inaccurate: bool = False,
) -> list[DualDirectionPair]:
    """``noise_aware.candidate_dual_directions`` on clique tables.

    References are the uniform distribution and ``num_references`` product
    distributions whose one-way marginals are drawn for every domain variable,
    in variable order, from a symmetric Dirichlet(``concentration``) with ``rng``
    (the same draws as the joint version). They must not depend on the
    certification data.
    """
    cards = model.cardinalities
    references = [model.clique_marginals_of_product([np.full(q, 1.0 / q) for q in cards])]
    for _ in range(num_references):
        references.append(model.clique_marginals_of_product(
            [rng.dirichlet(np.full(q, concentration)) for q in cards]))
    candidates: list[DualDirectionPair] = []
    for reference in references:
        pair = factored_noise_aware_directions(
            model, sample_size, scale_priv, reference, budget=budget, noise=noise,
            allow_inaccurate=allow_inaccurate).dual_pair
        duplicate = any(
            np.allclose(pair.lambda_upper, other.lambda_upper, rtol=0, atol=1e-9)
            and np.allclose(pair.mu_lower, other.mu_lower, rtol=0, atol=1e-9)
            and abs(pair.nu_upper - other.nu_upper) <= 1e-9
            and abs(pair.eta_lower - other.eta_lower) <= 1e-9
            for other in candidates)
        if not duplicate:
            candidates.append(pair)
    return candidates


def factored_endpoints(
    model: FactoredWorkload,
    dual_pair: DualDirectionPair,
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    bound: DirectionalBound = "one_sided_exact",
    noise: NoiseDistribution = "laplace",
    finite_population: bool = False,
) -> tuple[float, float]:
    """``target_aware.directional_endpoints`` with ranges from message passing."""
    return endpoints_from_ranges(
        dual_pair, model.range_of(dual_pair.lambda_upper), model.range_of(dual_pair.mu_lower),
        noisy_workload, sample_size, privacy_scale, budget=budget, bound=bound, noise=noise,
        finite_population=finite_population,
        two_valued=(model.two_valued_split(dual_pair.lambda_upper),
                    model.two_valued_split(dual_pair.mu_lower)))


def factored_intersected_endpoints(
    model: FactoredWorkload,
    dual_pairs: Sequence[DualDirectionPair],
    noisy_workload: np.ndarray,
    sample_size: int,
    privacy_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    bound: DirectionalBound = "one_sided_exact",
    noise: NoiseDistribution = "laplace",
    finite_population: bool = False,
) -> tuple[float, float]:
    """``target_aware.intersected_endpoints`` on clique tables (budget split over K)."""
    if budget is None:
        budget = (JointSamplingPrivacyBudget.finite_population(0.05) if finite_population
                  else JointSamplingPrivacyBudget.equal_split(0.05))
    if len(dual_pairs) == 0:
        raise ValueError("dual_pairs must contain at least one candidate.")
    k = len(dual_pairs)
    share = JointSamplingPrivacyBudget(total_alpha=budget.total_alpha / k,
                                       alpha_samp=budget.alpha_samp / k,
                                       alpha_priv=budget.alpha_priv / k)
    ends = [factored_endpoints(model, pair, noisy_workload, sample_size, privacy_scale,
                               budget=share, bound=bound, noise=noise,
                               finite_population=finite_population) for pair in dual_pairs]
    return max(low for low, _ in ends), min(up for _, up in ends)


def target_factor(c: np.ndarray, cardinalities: Sequence[int]) -> tuple[Scope, np.ndarray]:
    """Smallest scope and table with c(x) = table[x_scope], for a joint target vector c."""
    joint = np.asarray(c, dtype=np.float64).reshape(tuple(cardinalities))
    scope = tuple(i for i in range(joint.ndim) if np.ptp(joint, axis=i).max() > 0)
    table = joint[tuple(slice(None) if i in scope else 0 for i in range(joint.ndim))]
    if not np.array_equal(np.broadcast_to(
            table.reshape([joint.shape[i] if i in scope else 1 for i in range(joint.ndim)]),
            joint.shape), joint):
        raise ValueError("Target does not factor onto the detected scope.")
    return scope, table


def prune_scopes(scopes: Sequence[Scope], target_scope: Sequence[int]) -> list[int]:
    """Indices of released scopes kept after repeatedly removing dangling leaves.

    A variable outside the target that appears in exactly one maximal released
    scope S is a leaf of the workload: S and every released scope inside S that
    contains the variable are dropped. Dropping constraints can only enlarge the
    identified set, so certificates for the pruned workload (with zero weight on
    the dropped cells) remain valid for the full release. When S is joined to the
    rest only through S minus the leaf variable, which is itself released or
    implied by the kept scopes (always so for one-way plus tree workloads), any
    distribution fitting the kept marginals extends by the conditional of the
    leaf given the rest of S, so the identified interval is unchanged.
    """
    target = set(target_scope)
    kept = list(range(len(scopes)))
    changed = True
    while changed:
        changed = False
        sets = {i: set(scopes[i]) for i in kept}
        maximal = [i for i in kept if not any(sets[i] < sets[j] for j in kept if j != i)]
        for i in maximal:
            for v in sorted(sets[i] - target):
                holders = [j for j in maximal if v in sets[j]]
                if holders == [i]:
                    drop = {j for j in kept if v in sets[j] and sets[j] <= sets[i]}
                    kept = [j for j in kept if j not in drop]
                    changed = True
                    break
            if changed:
                break
    return kept
