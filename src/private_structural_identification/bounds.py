from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.optimize import linprog

from private_structural_identification.domains import Domain
from private_structural_identification.uncertainty import EllipsoidWorkload, IntervalWorkload


@dataclass(frozen=True)
class OptimizationResult:
    """Result of linear programming optimization over WorkloadPolytope."""

    success: bool
    fun: float
    x: np.ndarray
    status: int
    message: str
    workload_residual: float
    normalization_residual: float
    min_probability: float
    is_valid_pmf: bool
    is_valid_certificate: bool
    nit: int
    solver: str = "highs"


class WorkloadPolytope:
    """Workload-equivalence polytope:

        P_W(b) = { p in R^d : p >= 0, 1^T p = 1, A p = b }.
    """

    def __init__(
        self,
        A: np.ndarray,
        b: np.ndarray,
        domain: Domain | None = None,
        tol: float = 1e-9,
    ) -> None:
        self._A = np.asarray(A, dtype=np.float64)
        self._b = np.asarray(b, dtype=np.float64)
        self._domain = domain
        self._tol = tol

        if self._A.ndim != 2:
            raise ValueError(f"Matrix A must be 2D, got shape {self._A.shape}.")
        if self._b.ndim != 1:
            raise ValueError(f"Vector b must be 1D, got shape {self._b.shape}.")
        if self._A.shape[0] != self._b.shape[0]:
            raise ValueError(
                f"Row dimension of A ({self._A.shape[0]}) does not match length of b ({self._b.shape[0]})."
            )
        if self._domain is not None and self._A.shape[1] != self._domain.num_states:
            raise ValueError(
                f"Column dimension of A ({self._A.shape[1]}) does not match domain states ({self._domain.num_states})."
            )

        self._num_variables = self._A.shape[1]

        # Construct A_eq and b_eq including normalization 1^T p = 1
        ones_row = np.ones((1, self._num_variables), dtype=np.float64)
        self._A_eq = np.vstack([self._A, ones_row])
        self._b_eq = np.concatenate([self._b, [1.0]])
        self._bounds = [(0.0, 1.0) for _ in range(self._num_variables)]

    @property
    def A(self) -> np.ndarray:
        return self._A

    @property
    def b(self) -> np.ndarray:
        return self._b

    @property
    def domain(self) -> Domain | None:
        return self._domain

    @property
    def num_variables(self) -> int:
        return self._num_variables

    @property
    def tol(self) -> float:
        return self._tol

    def verify_pmf(self, p: np.ndarray, tol: float | None = None) -> tuple[bool, float, float, float]:
        """Independently verify candidate PMF p against bounds, normalization, and workload.

        Returns (is_valid, max_workload_residual, norm_residual, min_prob).
        """
        t = self._tol if tol is None else tol
        p_arr = np.asarray(p, dtype=np.float64)

        if p_arr.shape != (self._num_variables,):
            return False, float("inf"), float("inf"), float("-inf")

        min_prob = float(np.min(p_arr))
        norm_res = abs(float(np.sum(p_arr)) - 1.0)
        workload_res = float(np.max(np.abs(self._A @ p_arr - self._b)))

        is_valid = (
            min_prob >= -t
            and norm_res <= t
            and workload_res <= t
        )
        return is_valid, workload_res, norm_res, min_prob

    def feasible(self, tol: float | None = None) -> bool:
        """Check if the workload-equivalence polytope is non-empty."""
        c_zero = np.zeros(self._num_variables, dtype=np.float64)
        res = self._solve_raw(c_zero)
        if not res.success:
            return False
        is_valid, _, _, _ = self.verify_pmf(res.x, tol=tol)
        return is_valid

    def minimize(self, c: np.ndarray) -> OptimizationResult:
        """Minimize linear functional c^T p over the polytope."""
        return self.solve(c, sense="min")

    def maximize(self, c: np.ndarray) -> OptimizationResult:
        """Maximize linear functional c^T p over the polytope."""
        return self.solve(c, sense="max")

    def solve(
        self,
        c: np.ndarray,
        sense: Literal["min", "max"] = "min",
    ) -> OptimizationResult:
        """Solve linear program min/max c^T p over the workload-equivalence polytope."""
        c_arr = np.asarray(c, dtype=np.float64)
        if c_arr.shape != (self._num_variables,):
            raise ValueError(
                f"Objective c has shape {c_arr.shape}, expected ({self._num_variables},)."
            )

        if sense == "min":
            cost = c_arr
        elif sense == "max":
            cost = -c_arr
        else:
            raise ValueError(f"Unknown sense '{sense}', expected 'min' or 'max'.")

        raw_res = self._solve_raw(cost)

        if not raw_res.success:
            return OptimizationResult(
                success=False,
                fun=float("nan"),
                x=np.zeros(self._num_variables, dtype=np.float64),
                status=int(raw_res.status),
                message=str(raw_res.message),
                workload_residual=float("inf"),
                normalization_residual=float("inf"),
                min_probability=float("-inf"),
                is_valid_pmf=False,
                is_valid_certificate=False,
                nit=int(getattr(raw_res, "nit", 0)),
                solver="highs",
            )

        x_sol = np.asarray(raw_res.x, dtype=np.float64)
        fun_val = float(np.dot(c_arr, x_sol))

        is_valid_cert, w_res, n_res, min_p = self.verify_pmf(x_sol)
        is_valid_pmf = (min_p >= -self._tol and n_res <= self._tol)

        return OptimizationResult(
            success=bool(raw_res.success),
            fun=fun_val,
            x=x_sol,
            status=int(raw_res.status),
            message=str(raw_res.message),
            workload_residual=w_res,
            normalization_residual=n_res,
            min_probability=min_p,
            is_valid_pmf=is_valid_pmf,
            is_valid_certificate=is_valid_cert,
            nit=int(getattr(raw_res, "nit", 0)),
            solver="highs",
        )

    def _solve_raw(self, c: np.ndarray):
        """Internal call to scipy.optimize.linprog using HiGHS."""
        return linprog(
            c=c,
            A_eq=self._A_eq,
            b_eq=self._b_eq,
            bounds=self._bounds,
            method="highs",
        )


@dataclass(frozen=True)
class IntervalResult:
    """Result of structural linear interval optimization over WorkloadPolytope."""

    lower: float
    upper: float
    width: float
    p_min: np.ndarray
    p_max: np.ndarray
    workload_residuals: tuple[float, float]
    normalization_residuals: tuple[float, float]
    min_probabilities: tuple[float, float]
    solver_metadata: dict[str, Any]
    is_valid: bool


def linear_structural_interval(
    polytope: WorkloadPolytope,
    c: np.ndarray,
) -> IntervalResult:
    """Compute extremal values of a linear structural functional S_c(p) = c^T p
    over the workload-equivalence polytope:

        lower = min_{p in P_W(b)} c^T p
        upper = max_{p in P_W(b)} c^T p
        width = upper - lower

    Parameters
    ----------
    polytope:
        The workload-equivalence polytope P_W(b).
    c:
        Linear functional coefficient vector.

    Returns
    -------
    IntervalResult
        Contains bounds, width, extremal PMFs (p_min, p_max), residuals, and metadata.
    """
    res_min = polytope.minimize(c)
    res_max = polytope.maximize(c)

    is_valid = bool(
        res_min.is_valid_certificate
        and res_max.is_valid_certificate
    )

    width = float(res_max.fun - res_min.fun)

    solver_metadata = {
        "min_status": res_min.status,
        "min_message": res_min.message,
        "min_nit": res_min.nit,
        "max_status": res_max.status,
        "max_message": res_max.message,
        "max_nit": res_max.nit,
        "solver": res_min.solver,
    }

    return IntervalResult(
        lower=res_min.fun,
        upper=res_max.fun,
        width=width,
        p_min=res_min.x,
        p_max=res_max.x,
        workload_residuals=(res_min.workload_residual, res_max.workload_residual),
        normalization_residuals=(res_min.normalization_residual, res_max.normalization_residual),
        min_probabilities=(res_min.min_probability, res_max.min_probability),
        solver_metadata=solver_metadata,
        is_valid=is_valid,
    )


# -----------------------------------------------------------------------------
# Milestone M1: Interval Workload Polytope and Exact Structural Bounding
# -----------------------------------------------------------------------------


class IntervalWorkloadPolytope:
    """Polytope under uncertain interval workload constraints:

        P_W([ell, u]) = { p in R^d : p >= 0, 1^T p = 1, ell <= A_W p <= u }.
    """

    def __init__(
        self,
        workload: IntervalWorkload,
        tol: float = 1e-9,
    ) -> None:
        if not isinstance(workload, IntervalWorkload):
            raise TypeError(f"Expected IntervalWorkload instance, got {type(workload).__name__}.")

        self._workload = workload
        self._tol = tol
        self._A_ub, self._b_ub, self._A_eq, self._b_eq = workload.linear_constraints()
        self._bounds = [(0.0, 1.0) for _ in range(workload.num_variables)]

    @property
    def workload(self) -> IntervalWorkload:
        return self._workload

    @property
    def num_variables(self) -> int:
        return self._workload.num_variables

    @property
    def tol(self) -> float:
        return self._tol

    def verify_pmf(self, p: np.ndarray, tol: float | None = None) -> tuple[bool, float, float, float]:
        """Verify candidate PMF against simplex and interval constraints."""
        t = self._tol if tol is None else tol
        return self._workload.verify_state(p, tol=t)

    def feasible(self, tol: float | None = None) -> bool:
        """Check if the interval workload polytope is non-empty."""
        c_zero = np.zeros(self.num_variables, dtype=np.float64)
        res = self._solve_raw(c_zero)
        if not res.success:
            return False
        is_valid, _, _, _ = self.verify_pmf(res.x, tol=tol)
        return is_valid

    def minimize(self, c: np.ndarray) -> OptimizationResult:
        """Minimize linear functional c^T p over the interval polytope."""
        return self.solve(c, sense="min")

    def maximize(self, c: np.ndarray) -> OptimizationResult:
        """Maximize linear functional c^T p over the interval polytope."""
        return self.solve(c, sense="max")

    def solve(
        self,
        c: np.ndarray,
        sense: Literal["min", "max"] = "min",
    ) -> OptimizationResult:
        """Solve linear program min/max c^T p over the interval workload polytope."""
        c_arr = np.asarray(c, dtype=np.float64).ravel()
        if c_arr.shape != (self.num_variables,):
            raise ValueError(
                f"Objective c has shape {c_arr.shape}, expected ({self.num_variables},)."
            )

        if sense == "min":
            cost = c_arr
        elif sense == "max":
            cost = -c_arr
        else:
            raise ValueError(f"Unknown sense '{sense}', expected 'min' or 'max'.")

        raw_res = self._solve_raw(cost)

        if not raw_res.success:
            return OptimizationResult(
                success=False,
                fun=float("nan"),
                x=np.zeros(self.num_variables, dtype=np.float64),
                status=int(raw_res.status),
                message=str(raw_res.message),
                workload_residual=float("inf"),
                normalization_residual=float("inf"),
                min_probability=float("-inf"),
                is_valid_pmf=False,
                is_valid_certificate=False,
                nit=int(getattr(raw_res, "nit", 0)),
                solver="highs",
            )

        x_sol = np.asarray(raw_res.x, dtype=np.float64)
        fun_val = float(np.dot(c_arr, x_sol))

        is_valid_cert, w_res, n_res, min_p = self.verify_pmf(x_sol)
        is_valid_pmf = (min_p >= -self._tol and n_res <= self._tol)

        return OptimizationResult(
            success=bool(raw_res.success),
            fun=fun_val,
            x=x_sol,
            status=int(raw_res.status),
            message=str(raw_res.message),
            workload_residual=w_res,
            normalization_residual=n_res,
            min_probability=min_p,
            is_valid_pmf=is_valid_pmf,
            is_valid_certificate=is_valid_cert,
            nit=int(getattr(raw_res, "nit", 0)),
            solver="highs",
        )

    def _solve_raw(self, c: np.ndarray):
        """Internal call to scipy.optimize.linprog using HiGHS."""
        return linprog(
            c=c,
            A_ub=self._A_ub,
            b_ub=self._b_ub,
            A_eq=self._A_eq,
            b_eq=self._b_eq,
            bounds=self._bounds,
            method="highs",
        )


@dataclass(frozen=True)
class IntervalStructuralResult:
    """Exact structural bounds and witness distributions under uncertain interval workloads.

    Attributes
    ----------
    lower:
        Sharp lower bound L_S = min_{p in P_W([ell,u])} c^T p.
    upper:
        Sharp upper bound U_S = max_{p in P_W([ell,u])} c^T p.
    ambiguity:
        Total identified interval width A_S = U_S - L_S.
    lower_witness:
        Feasible PMF attaining lower bound.
    upper_witness:
        Feasible PMF attaining upper bound.
    success:
        True if both minimization and maximization LPs succeeded.
    status:
        Status code from solver (0 = optimal).
    message:
        Status description from solver.
    lower_workload_residual:
        Maximum violation of ell <= A p_min <= u.
    upper_workload_residual:
        Maximum violation of ell <= A p_max <= u.
    lower_normalization_residual:
        abs(sum(p_min) - 1.0).
    upper_normalization_residual:
        abs(sum(p_max) - 1.0).
    lower_min_probability:
        min(p_min).
    upper_min_probability:
        min(p_max).
    is_valid:
        True if both witnesses satisfy all simplex and workload interval constraints.
    solver_metadata:
        Additional solver diagnostic metadata.
    """

    lower: float
    upper: float
    ambiguity: float
    lower_witness: np.ndarray
    upper_witness: np.ndarray
    success: bool
    status: int
    message: str
    lower_workload_residual: float
    upper_workload_residual: float
    lower_normalization_residual: float
    upper_normalization_residual: float
    lower_min_probability: float
    upper_min_probability: float
    is_valid: bool
    solver_metadata: dict[str, Any]


def interval_structural_bounds(
    workload: IntervalWorkload | IntervalWorkloadPolytope,
    c: np.ndarray,
    tol: float = 1e-9,
) -> IntervalStructuralResult:
    """Compute sharp exact structural bounds [L_S, U_S] and ambiguity A_S under interval workload.

    Parameters
    ----------
    workload:
        IntervalWorkload specification (A, ell, u) or pre-built IntervalWorkloadPolytope.
    c:
        Linear functional coefficient vector representing S(p) = c^T p.
    tol:
        Numerical tolerance for feasibility validation.

    Returns
    -------
    IntervalStructuralResult
        Full bounding result containing L_S, U_S, A_S, extremal witness PMFs, and feasibility checks.
    """
    if isinstance(workload, IntervalWorkload):
        polytope = IntervalWorkloadPolytope(workload, tol=tol)
    elif isinstance(workload, IntervalWorkloadPolytope):
        polytope = workload
    else:
        raise TypeError(
            f"Expected IntervalWorkload or IntervalWorkloadPolytope, got {type(workload).__name__}."
        )

    res_min = polytope.minimize(c)
    res_max = polytope.maximize(c)

    success = bool(res_min.success and res_max.success)
    status = res_min.status if not res_min.success else res_max.status
    message = f"min: {res_min.message}; max: {res_max.message}"

    if not success:
        return IntervalStructuralResult(
            lower=float("nan"),
            upper=float("nan"),
            ambiguity=float("nan"),
            lower_witness=np.zeros(polytope.num_variables, dtype=np.float64),
            upper_witness=np.zeros(polytope.num_variables, dtype=np.float64),
            success=False,
            status=status,
            message=message,
            lower_workload_residual=float("inf"),
            upper_workload_residual=float("inf"),
            lower_normalization_residual=float("inf"),
            upper_normalization_residual=float("inf"),
            lower_min_probability=float("-inf"),
            upper_min_probability=float("-inf"),
            is_valid=False,
            solver_metadata={
                "min_status": res_min.status,
                "min_message": res_min.message,
                "max_status": res_max.status,
                "max_message": res_max.message,
                "solver": "highs",
            },
        )

    is_valid = bool(
        res_min.is_valid_certificate
        and res_max.is_valid_certificate
    )

    ambiguity = float(res_max.fun - res_min.fun)

    # Double check that c^T p matches reported fun within tolerance
    eval_min = float(np.dot(c, res_min.x))
    eval_max = float(np.dot(c, res_max.x))
    if not (np.isclose(eval_min, res_min.fun, atol=tol) and np.isclose(eval_max, res_max.fun, atol=tol)):
        is_valid = False

    solver_metadata = {
        "min_status": res_min.status,
        "min_message": res_min.message,
        "min_nit": res_min.nit,
        "max_status": res_max.status,
        "max_message": res_max.message,
        "max_nit": res_max.nit,
        "solver": res_min.solver,
    }

    return IntervalStructuralResult(
        lower=res_min.fun,
        upper=res_max.fun,
        ambiguity=ambiguity,
        lower_witness=res_min.x,
        upper_witness=res_max.x,
        success=True,
        status=0,
        message="Optimal bounds computed successfully.",
        lower_workload_residual=res_min.workload_residual,
        upper_workload_residual=res_max.workload_residual,
        lower_normalization_residual=res_min.normalization_residual,
        upper_normalization_residual=res_max.normalization_residual,
        lower_min_probability=res_min.min_probability,
        upper_min_probability=res_max.min_probability,
        is_valid=is_valid,
        solver_metadata=solver_metadata,
    )


def _require_cvxpy():
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError("Install the optimization extra: pip install -e '.[optimization]'.") from exc
    return cp


def workload_least_squares_projection(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """A distribution p in the simplex minimizing ||A p - b||_2 (a minimizer, not unique)."""
    cp = _require_cvxpy()
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    p = cp.Variable(A_arr.shape[1], nonneg=True)
    problem = cp.Problem(cp.Minimize(cp.sum_squares(A_arr @ p - b_arr)), [cp.sum(p) == 1])
    problem.solve(solver="CLARABEL")
    if problem.status != cp.OPTIMAL or p.value is None:
        raise RuntimeError(f"Least-squares workload projection failed: {problem.status}.")
    projected = np.maximum(np.asarray(p.value, dtype=np.float64).ravel(), 0.0)
    return projected / projected.sum()


@dataclass(frozen=True)
class EllipsoidStructuralResult:
    """Bounds of c^T p over an ellipsoidal workload region intersected with the simplex."""

    lower: float
    upper: float
    success: bool
    status: str


def ellipsoid_structural_bounds(region: EllipsoidWorkload, c: np.ndarray) -> EllipsoidStructuralResult:
    """Solve min / max c^T p over { p in Delta : ||L^{-1}(A p - center)||_2 <= sqrt(threshold) }.

    L is the Cholesky factor of the region covariance, so the constraint is the
    ellipsoid of ``EllipsoidWorkload``; both problems are second-order cone programs
    solved by CLARABEL with gap and feasibility tolerances 1e-8.
    """
    cp = _require_cvxpy()
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    if c_arr.shape != (region.A.shape[1],):
        raise ValueError("c must match the number of domain states.")
    factor = np.linalg.cholesky(region.covariance)
    whitened_A = np.linalg.solve(factor, region.A)
    whitened_center = np.linalg.solve(factor, region.center)
    p = cp.Variable(region.A.shape[1], nonneg=True)
    constraints = [cp.sum(p) == 1,
                   cp.norm(whitened_A @ p - whitened_center, 2) <= np.sqrt(region.threshold)]
    values, statuses = [], []
    for sense in (cp.Minimize, cp.Maximize):
        problem = cp.Problem(sense(c_arr @ p), constraints)
        problem.solve(solver="CLARABEL", tol_gap_abs=1e-8, tol_gap_rel=1e-8, tol_feas=1e-8)
        statuses.append(str(problem.status))
        values.append(float(problem.value) if problem.status == cp.OPTIMAL else np.nan)
    success = all(status == cp.OPTIMAL for status in statuses)
    return EllipsoidStructuralResult(values[0], values[1], success, "/".join(statuses))


def plugin_identified_interval(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Plug-in identified interval of c^T p from a possibly infeasible workload b.

    Let d* = min over p in the simplex of ||A p - b||_inf. Returns the minimum and
    maximum of c^T p over { p in simplex : ||A p - b||_inf <= d* } and a
    distribution attaining d*. When b is attainable, d* = 0 and the interval is
    the identified interval I_ID(b). This is a point estimate of the identified
    interval without uncertainty; it underlies the parametric-bootstrap baseline.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    c_arr = np.asarray(c, dtype=np.float64).ravel()
    k, m = A_arr.shape
    # Variables (p, d): minimize d subject to -d <= A p - b <= d, p in the simplex.
    objective = np.r_[np.zeros(m), 1.0]
    ones = np.ones((k, 1))
    A_ub = np.block([[A_arr, -ones], [-A_arr, -ones]])
    b_ub = np.r_[b_arr, -b_arr]
    A_eq = np.r_[np.ones(m), 0.0][None, :]
    fit = linprog(objective, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * m + [(0, None)], method="highs")
    if not fit.success:
        raise RuntimeError(f"Plug-in fit failed: {fit.message}")
    distance = float(fit.x[-1])
    fitted = np.maximum(fit.x[:m], 0.0)
    fitted /= fitted.sum()
    # Slack by a small multiple of the solver tolerance keeps the bound problems feasible.
    radius = distance + 1e-9
    values = []
    for sign in (1.0, -1.0):
        res = linprog(sign * c_arr, A_ub=np.vstack([A_arr, -A_arr]),
                      b_ub=np.r_[b_arr + radius, -(b_arr - radius)],
                      A_eq=np.ones((1, m)), b_eq=[1.0], bounds=[(0, None)] * m,
                      method="highs")
        if not res.success:
            raise RuntimeError(f"Plug-in bound failed: {res.message}")
        values.append(sign * float(res.fun))
    return values[0], values[1], fitted
