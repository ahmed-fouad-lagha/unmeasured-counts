"""The identification LP of a count target, on a junction tree.

Released marginals (scopes S_1, ..., S_m) and a target that reads one small scope
are represented by tables on the cliques C_1, ..., C_J of a triangulation of their
interaction graph. A vector mu of clique tables replaces the histogram x:

    A mu       the released marginal cells, each read off a clique containing its scope
    c^T mu     the target, read off a clique containing its scope
    M mu = 0   neighbouring cliques agree on their separator

The counts of any dataset are a feasible mu, and on a junction tree every feasible mu
is the clique tables of some nonnegative histogram, so

    U(b) = max {c^T mu : A mu = b, M mu = 0, mu >= 0}

is the largest target value of any histogram with released marginals b (L(b) is the
minimum). Certificates need one domain-wide computation, done exactly by max-sum
message passing: the offset max_x (c - A^T w)(x) of a direction w (see certificates.py).
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import combinations
from math import prod

import highspy
import numpy as np
import scipy.sparse as sp
from scipy.optimize import OptimizeResult, linprog

Scope = tuple[int, ...]


LP_TIME_LIMIT = 120.0  # seconds per HiGHS call; the largest LPs here take under a minute


def solve_lp(c, **kwargs):
    """HiGHS interior point with crossover to a vertex, presolve off; if that reports
    the LP infeasible or fails numerically, once more with presolve; if it reaches the time
    limit, the same two attempts without crossover.

    Presolve uses absolute tolerances and declares feasible LPs infeasible when the
    data span many orders of magnitude, as references from the cone projection do
    (cells of 1e-10 next to counts of 1e5). Simplex is not used: these LPs are highly
    degenerate (separators repeat marginals the released scopes already fix), and dual
    simplex stalls on them (one took over 120 s where interior point needs 5 s). Crossover
    stalls when the optimal face is large, as at the uniform tables (over 26 minutes for an LP
    whose interior point takes 3 s); only the optimal value is needed, so it can be left out.
    Each call is limited to LP_TIME_LIMIT seconds. The result has linprog's status (1 if the
    last call reaches the limit, which callers report as failed), message, success and fun.
    """
    for solve in (linprog, _without_crossover):
        for presolve in (False, True):
            result = solve(c, method="highs-ipm",
                           options={"presolve": presolve, "time_limit": LP_TIME_LIMIT}, **kwargs)
            if result.status not in (2, 4):
                break
        if result.status != 1:
            break
    return result


def _without_crossover(c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=(0, None), *,
                       method: str, options: dict) -> OptimizeResult:
    """linprog's "highs-ipm" without crossover, which linprog does not offer: same arguments, with
    sparse matrices, and its status, message, success and fun."""
    if method != "highs-ipm":
        raise ValueError("Only the interior point method runs without crossover.")
    c = np.asarray(c, dtype=np.float64)
    blocks = [(A, low, high) for A, low, high in
              ((A_ub, np.full(np.shape(b_ub), -np.inf), b_ub), (A_eq, b_eq, b_eq)) if A is not None]
    rows = sp.vstack([A for A, _, _ in blocks], format="csc") if blocks else sp.csc_matrix((0, c.size))
    lower, upper = np.broadcast_to(np.array(bounds, dtype=np.float64), (c.size, 2)).T  # None becomes nan
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = c.size, rows.shape[0]
    lp.col_cost_ = c
    lp.col_lower_, lp.col_upper_ = np.nan_to_num(lower, nan=-np.inf), np.nan_to_num(upper, nan=np.inf)
    lp.row_lower_ = np.concatenate([low for _, low, _ in blocks] or [np.zeros(0)])
    lp.row_upper_ = np.concatenate([high for _, _, high in blocks] or [np.zeros(0)])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = rows.indptr, rows.indices, rows.data
    solver = highspy.Highs()
    for option, value in (("output_flag", False), ("solver", "ipm"), ("run_crossover", "off"),
                          ("presolve", "on" if options["presolve"] else "off"),
                          ("time_limit", options["time_limit"])):
        solver.setOptionValue(option, value)
    solver.passModel(lp)
    solver.run()
    outcome = solver.getModelStatus()
    status = {highspy.HighsModelStatus.kOptimal: 0, highspy.HighsModelStatus.kTimeLimit: 1,
              highspy.HighsModelStatus.kInfeasible: 2, highspy.HighsModelStatus.kUnbounded: 3}.get(outcome, 4)
    return OptimizeResult(status=status, success=status == 0,
                          fun=solver.getInfo().objective_function_value if status == 0 else None,
                          message=f"Interior point without crossover: {solver.modelStatusToString(outcome)}")


def _min_fill_cliques(variables: Sequence[int], scopes: Sequence[Scope],
                      cardinalities: Sequence[int]) -> list[Scope]:
    """Maximal cliques of a min-fill triangulation (ties: clique size, then index)."""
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
    return sorted({tuple(sorted(c)) for c in maximal})


def _projection(clique: Scope, cards: Sequence[int], sub: Scope) -> np.ndarray:
    """For each cell of the clique table (C order), its flat index in the sub-table."""
    shape = tuple(cards[v] for v in clique)
    if not sub:
        return np.zeros(int(np.prod(shape)), dtype=np.int64)
    grid = np.indices(shape).reshape(len(clique), -1)
    position = {v: i for i, v in enumerate(clique)}
    return np.ravel_multi_index(tuple(grid[position[v]] for v in sub),
                                tuple(cards[v] for v in sub))


def margin_rows(scope: Scope, cards: Sequence[int], attribute: int | None) -> np.ndarray:
    """One row per value of the attribute (one row in all if None): the indicator of the cells
    of the scope's table that have this value, so that rows @ table is the attribute's margin."""
    sub = () if attribute is None else (attribute,)
    values = _projection(scope, cards, sub)
    return (np.arange(1 if attribute is None else cards[attribute])[:, None] == values).astype(np.float64)


def prune_scopes(scopes: Sequence[Scope], target_scope: Sequence[int]) -> list[int]:
    """Indices of the released scopes kept after repeatedly removing dangling leaves.

    A maximal released scope S is a leaf when some of its variables lie outside the target and in no
    other maximal scope, and another released scope contains all its remaining variables. Then S
    and every released scope inside S with one of those variables are dropped. Dropping
    constraints can only enlarge the identified set, so certificates for the pruned
    release (zero weight on dropped cells) stay valid. Any histogram fitting the kept marginals
    extends by the conditional of the dropped variables given the rest of S, so the identified
    interval does not change either. The dropped marginals still carry information about the
    kept ones, so directions are shorter when chosen on all scopes.
    """
    target = set(target_scope)
    sets = {i: set(scope) for i, scope in enumerate(scopes)}
    changed = True
    while changed:
        changed = False
        maximal = [i for i in sets if not any(sets[i] < other for other in sets.values())]
        for i in maximal:
            own = sets[i] - target - set().union(*(sets[j] for j in maximal if j != i))
            others = {j: s for j, s in sets.items() if not s & own}
            if own and any(sets[i] - own <= s for s in others.values()):
                sets, changed = others, True
                break
    return list(sets)


def junction_tree_cells(scopes: Sequence[Scope], target_scope: Scope, cardinalities: Sequence[int]) -> int:
    """The number of cells N of the CountLP for these scopes, without building it."""
    cliques = _min_fill_cliques(sorted({v for s in (*scopes, target_scope) for v in s}),
                                [*scopes, target_scope], cardinalities)
    return sum(prod(int(cardinalities[v]) for v in clique) for clique in cliques)


@dataclass
class CountLP:
    """Junction-tree form of released marginal scopes and one count target.

    ``scopes`` are the released scopes in release order; the release vector lists each
    scope's cells in C order over the scope's own variable order. The target is
    ``target_table[x[target_scope]]`` summed over records.
    """

    cardinalities: tuple[int, ...]
    scopes: list[Scope]
    target_scope: Scope
    target_table: np.ndarray
    cliques: list[Scope] = field(init=False)

    def __post_init__(self) -> None:
        self.cardinalities = tuple(int(q) for q in self.cardinalities)
        self.scopes = [tuple(int(v) for v in s) for s in self.scopes]
        self.target_scope = tuple(int(v) for v in self.target_scope)
        self.target_table = np.asarray(self.target_table, dtype=np.float64)
        if self.target_table.shape != tuple(self.cardinalities[v] for v in self.target_scope):
            raise ValueError("target_table must have the target scope's cardinalities as shape.")
        for scope in [*self.scopes, self.target_scope]:
            if not scope or len(set(scope)) != len(scope) or any(
                    not 0 <= v < len(self.cardinalities) for v in scope):
                raise ValueError(f"Invalid scope {scope}.")
        all_scopes = [*self.scopes, self.target_scope]
        variables = sorted({v for s in all_scopes for v in s})
        self.cliques = _min_fill_cliques(variables, all_scopes, self.cardinalities)
        self._build_tree()
        self._build_matrices()

    # -- structure ---------------------------------------------------------------------
    def _build_tree(self) -> None:
        """Maximum-weight spanning tree on separator sizes, rooted at clique 0 (Prim)."""
        J = len(self.cliques)
        sets = [set(c) for c in self.cliques]
        parent, order = [-1] * J, [0]
        best = {j: (len(sets[0] & sets[j]), 0) for j in range(1, J)}
        while best:
            j = max(best, key=lambda i: (best[i][0], -i))
            parent[j] = best.pop(j)[1]
            order.append(j)
            for i in best:
                if len(sets[i] & sets[j]) > best[i][0]:
                    best[i] = (len(sets[i] & sets[j]), j)
        self.parent, self.order = parent, order
        for v in {v for c in self.cliques for v in c}:
            roots = [j for j in range(J) if v in sets[j]
                     and (parent[j] == -1 or v not in sets[parent[j]])]
            if len(roots) != 1:
                raise RuntimeError("Clique tree violates the running-intersection property.")

    def separator(self, j: int) -> Scope:
        return tuple(sorted(set(self.cliques[j]) & set(self.cliques[self.parent[j]])))

    def _clique_size(self, j: int) -> int:
        return int(np.prod([self.cardinalities[v] for v in self.cliques[j]]))

    def _containing_clique(self, scope: Scope) -> int:
        candidates = [j for j, c in enumerate(self.cliques) if set(scope) <= set(c)]
        return min(candidates, key=lambda j: (self._clique_size(j), j))

    def _build_matrices(self) -> None:
        cards = self.cardinalities
        sizes = [self._clique_size(j) for j in range(len(self.cliques))]
        self.offsets = np.r_[0, np.cumsum(sizes)].astype(np.int64)
        self.N = int(self.offsets[-1])
        rows, cols, start, self.scope_starts = [], [], 0, []
        for scope in self.scopes:
            j = self._containing_clique(scope)
            rows.append(start + _projection(self.cliques[j], cards, scope))
            cols.append(self.offsets[j] + np.arange(sizes[j]))
            self.scope_starts.append(start)
            start += int(np.prod([cards[v] for v in scope]))
        self.scope_starts.append(start)
        self.k = start
        self.A = sp.csr_matrix((np.ones(sum(r.size for r in rows)),
                                (np.concatenate(rows), np.concatenate(cols))), shape=(self.k, self.N))
        j = self._containing_clique(self.target_scope)
        self.c = np.zeros(self.N)
        proj = _projection(self.cliques[j], cards, self.target_scope)
        self.c[self.offsets[j]:self.offsets[j + 1]] = self.target_table.ravel()[proj]
        m_rows, m_cols, m_vals, start = [], [], [], 0
        for child in self.order[1:]:
            sep = self.separator(child)
            for clique, sign in ((child, 1.0), (self.parent[child], -1.0)):
                proj = _projection(self.cliques[clique], cards, sep)
                m_rows.append(start + proj)
                m_cols.append(self.offsets[clique] + np.arange(proj.size))
                m_vals.append(np.full(proj.size, sign))
            start += int(np.prod([cards[v] for v in sep]))
        self.M = (sp.csr_matrix((np.concatenate(m_vals), (np.concatenate(m_rows), np.concatenate(m_cols))),
                                shape=(start, self.N)) if start else sp.csr_matrix((0, self.N)))

    def scope_rows(self, i: int) -> np.ndarray:
        """Release rows of the i-th released scope."""
        return np.arange(self.scope_starts[i], self.scope_starts[i + 1])

    def fold_rows(self) -> np.ndarray:
        """Rows of the smallest released scope. Each histogram cell falls in exactly one
        of them, so the indicator e of these rows satisfies (A^T e)(x) = 1 for every x."""
        i = min(range(len(self.scopes)), key=lambda s: (self.scope_starts[s + 1] - self.scope_starts[s], s))
        return self.scope_rows(i)

    # -- message passing -----------------------------------------------------------------
    def max_over_domain(self, vector: np.ndarray) -> float:
        """max_x sum_j vector_j[x_{C_j}], by max-sum message passing (exact on the tree)."""
        cards = self.cardinalities
        tables = [np.asarray(vector[self.offsets[j]:self.offsets[j + 1]], dtype=np.float64)
                  .reshape(tuple(cards[v] for v in c)).copy() for j, c in enumerate(self.cliques)]
        for child in reversed(self.order[1:]):
            parent, sep = self.parent[child], set(self.separator(child))
            clique = self.cliques[child]
            message = tables[child].max(axis=tuple(i for i, v in enumerate(clique) if v not in sep))
            shape = tuple(cards[v] if v in sep else 1 for v in self.cliques[parent])
            tables[parent] = tables[parent] + message.reshape(shape)
        return float(tables[0].max())

    # -- data ----------------------------------------------------------------------------
    def clique_counts(self, records: np.ndarray) -> np.ndarray:
        """Clique tables of the counts of integer records (rows are individuals)."""
        records = np.asarray(records, dtype=np.int64)
        parts = []
        for clique in self.cliques:
            shape = tuple(self.cardinalities[v] for v in clique)
            index = np.ravel_multi_index(tuple(records[:, v] for v in clique), shape)
            parts.append(np.bincount(index, minlength=int(np.prod(shape))).astype(np.float64))
        return np.concatenate(parts)

    def clique_tables_of_joint(self, joint: np.ndarray) -> np.ndarray:
        """Clique tables of a full table over all variables (C order)."""
        joint = np.asarray(joint, dtype=np.float64).reshape(self.cardinalities)
        return np.concatenate([joint.sum(axis=tuple(v for v in range(joint.ndim) if v not in c)).ravel()
                               for c in self.cliques])

    def consistent_tables(self, tables: np.ndarray) -> np.ndarray:
        """Exactly consistent clique tables close to nonnegative, nearly consistent ones.

        Top-down along the tree: the root keeps its table; each child keeps its own
        conditional given the separator and takes the separator marginal from its
        (already final) parent. The result is the clique marginals of a histogram with
        the root's total; a separator cell the child gives no mass spreads uniformly."""
        cards = self.cardinalities
        tables = np.maximum(np.asarray(tables, dtype=np.float64), 0.0)
        out = [tables[self.offsets[j]:self.offsets[j + 1]].reshape(tuple(cards[v] for v in c)).copy()
               for j, c in enumerate(self.cliques)]
        for child in self.order[1:]:
            parent, sep = self.parent[child], self.separator(child)
            pc, cc = self.cliques[parent], self.cliques[child]
            from_parent = out[parent].sum(axis=tuple(i for i, v in enumerate(pc) if v not in sep))
            in_parent = [v for v in pc if v in sep]
            from_parent = from_parent.transpose([in_parent.index(v) for v in cc if v in sep])
            from_parent = from_parent.reshape(tuple(cards[v] if v in sep else 1 for v in cc))
            free = tuple(i for i, v in enumerate(cc) if v not in sep)
            own = out[child].sum(axis=free, keepdims=True)
            width = int(np.prod([cards[cc[i]] for i in free]))
            conditional = np.where(own > 0, out[child] / np.where(own > 0, own, 1.0), 1.0 / width)
            out[child] = conditional * from_parent
        return np.concatenate([table.ravel() for table in out])

    def uniform_tables(self) -> np.ndarray:
        """Clique tables of the uniform distribution (a data-free reference)."""
        return np.concatenate([np.full(self._clique_size(j), 1.0 / self._clique_size(j))
                               for j in range(len(self.cliques))])

    def product_tables(self, marginals: Sequence[np.ndarray]) -> np.ndarray:
        """Clique tables of the product distribution with the given one-way tables, one per
        attribute; negative entries are set to 0 and each table is scaled to their mean total."""
        clipped = [np.maximum(np.asarray(m, dtype=np.float64), 0.0) for m in marginals]
        total = float(np.mean([m.sum() for m in clipped]))
        shares = [m / m.sum() if m.sum() > 0 else np.full(m.size, 1.0 / m.size) for m in clipped]
        parts = []
        for clique in self.cliques:
            table = np.array(total)
            for v in clique:
                table = np.multiply.outer(table, shares[v])
            parts.append(table.ravel())
        return np.concatenate(parts)

    def tree_constraints(self) -> np.ndarray:
        """Orthonormal rows spanning the complement of L = range(A) in the release space, for
        released scopes that form a tree of attribute pairs: there L is the set of tables that
        agree on shared attributes (manuscript, Lemma 2)."""
        seen: dict[int, int] = {}
        rows = []
        for i, scope in enumerate(self.scopes):
            if len(scope) != 2:
                raise ValueError("Released scopes must be the edges of a tree.")
            for v in scope:
                if v in seen:
                    for value in range(self.cardinalities[v]):
                        row = np.zeros(self.k)
                        for sign, j in ((1.0, i), (-1.0, seen[v])):
                            cells = _projection(self.scopes[j], self.cardinalities, (v,)) == value
                            row[self.scope_rows(j)[cells]] = sign
                        rows.append(row)
                seen[v] = i
        if len(seen) != len(self.scopes) + 1:
            raise ValueError("Released scopes must be the edges of a tree.")
        if not rows:
            return np.zeros((0, self.k))
        _, values, right = np.linalg.svd(np.array(rows), full_matrices=False)
        return right[values > 1e-9 * values[0]]

    # -- identification ----------------------------------------------------------------
    def _equalities(self, b: np.ndarray):
        A_eq = sp.vstack([self.A, self.M], format="csr")
        return A_eq, np.r_[np.asarray(b, dtype=np.float64), np.zeros(self.M.shape[0])]

    def identified_interval(self, b: np.ndarray) -> tuple[float, float]:
        """[L(b), U(b)]: the range of the target over histograms with released marginals b.
        When b = A tables for known clique tables, identified_interval_at is more robust."""
        A_eq, b_eq = self._equalities(b)
        lo = solve_lp(self.c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        up = solve_lp(-self.c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        if not (lo.success and up.success):
            raise RuntimeError(f"Identification LP failed: {lo.message} / {up.message}")
        return float(lo.fun), float(-up.fun)

    def identified_interval_at(self, tables: np.ndarray) -> tuple[float, float]:
        """[L(b), U(b)] at b = A tables, for nonnegative, consistent clique tables.

        The same LP as identified_interval, shifted by the known feasible point:
        mu = tables + d with A d = 0, M d = 0, d >= -tables. Every equality then has
        right-hand side exactly 0, so its many redundant rows (separators and released
        scopes repeat the same lower-order totals) agree exactly whatever the rounding
        in b, and d = 0 is a feasible point."""
        tables = np.asarray(tables, dtype=np.float64)
        A_eq = sp.vstack([self.A, self.M], format="csr")
        b_eq = np.zeros(A_eq.shape[0])
        bounds = np.column_stack([-tables, np.full(self.N, np.inf)])
        lo = solve_lp(self.c, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
        up = solve_lp(-self.c, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
        if not (lo.success and up.success):
            raise RuntimeError(f"Identification LP failed: {lo.message} / {up.message}")
        base = float(self.c @ tables)
        return base + float(lo.fun), base - float(up.fun)

    def interval_over_box(self, lower: np.ndarray, upper: np.ndarray,
                          rows: np.ndarray | None = None) -> tuple[float, float]:
        """Range of the target over histograms whose released cells (all, or ``rows``) lie
        in [lower, upper]. An empty box gives [0, inf); an unbounded maximum gives inf."""
        A_rows = self.A if rows is None else self.A[np.asarray(rows, dtype=np.int64)]
        A_ub = sp.vstack([A_rows, -A_rows], format="csr")
        b_ub = np.r_[np.asarray(upper, dtype=np.float64), -np.asarray(lower, dtype=np.float64)]
        A_eq = self.M if self.M.shape[0] else None
        b_eq = np.zeros(self.M.shape[0]) if self.M.shape[0] else None
        lo = solve_lp(self.c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        up = solve_lp(-self.c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
        if lo.status == 2 or up.status == 2:
            return 0.0, np.inf
        if not lo.success or up.status not in (0, 3):
            raise RuntimeError(f"Box LP failed: {lo.message} / {up.message}")
        return float(lo.fun), (np.inf if up.status == 3 else float(-up.fun))
