"""Interval workload representations and uncertainty sets."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from private_structural_identification.domains import Domain


@dataclass(frozen=True)
class IntervalWorkload:
    """Represents a linear query workload with interval uncertainty bounds:

        ell <= A_W p <= u

    Attributes
    ----------
    A:
        Measurement operator matrix of shape (k, d).
    lower:
        Lower bound vector ell of length k.
    upper:
        Upper bound vector u of length k.
    domain:
        Optional Domain object associated with the input dimension d.
    """

    A: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    domain: Domain | None = None

    def __post_init__(self) -> None:
        # Convert and validate arrays
        A_arr = np.asarray(self.A, dtype=np.float64)
        l_arr = np.asarray(self.lower, dtype=np.float64).ravel()
        u_arr = np.asarray(self.upper, dtype=np.float64).ravel()

        if A_arr.ndim != 2:
            raise ValueError(f"Measurement matrix A must be 2D, got shape {A_arr.shape}.")

        num_queries, num_vars = A_arr.shape

        if l_arr.shape != (num_queries,):
            raise ValueError(
                f"Lower bound vector shape {l_arr.shape} does not match number of queries {num_queries}."
            )
        if u_arr.shape != (num_queries,):
            raise ValueError(
                f"Upper bound vector shape {u_arr.shape} does not match number of queries {num_queries}."
            )

        if not np.all(np.isfinite(A_arr)):
            raise ValueError("Measurement matrix A contains non-finite entries (NaN or Inf).")
        if not np.all(np.isfinite(l_arr)):
            raise ValueError("Lower bound vector contains non-finite entries (NaN or Inf).")
        if not np.all(np.isfinite(u_arr)):
            raise ValueError("Upper bound vector contains non-finite entries (NaN or Inf).")

        if np.any(l_arr > u_arr + 1e-15):
            raise ValueError("Lower bound vector exceeds upper bound vector in one or more components.")

        if self.domain is not None and num_vars != self.domain.num_states:
            raise ValueError(
                f"Measurement matrix column dimension {num_vars} does not match domain states ({self.domain.num_states})."
            )

        # Freeze as read-only numpy arrays
        A_arr.setflags(write=False)
        l_arr.setflags(write=False)
        u_arr.setflags(write=False)

        object.__setattr__(self, "A", A_arr)
        object.__setattr__(self, "lower", l_arr)
        object.__setattr__(self, "upper", u_arr)

    @classmethod
    def from_exact(
        cls,
        A: np.ndarray,
        b: np.ndarray,
        domain: Domain | None = None,
    ) -> IntervalWorkload:
        """Construct an exact interval workload where ell = u = b."""
        b_arr = np.asarray(b, dtype=np.float64).ravel()
        return cls(A=A, lower=b_arr, upper=b_arr.copy(), domain=domain)

    @classmethod
    def from_symmetric_margin(
        cls,
        A: np.ndarray,
        center: np.ndarray,
        radius: float | np.ndarray,
        domain: Domain | None = None,
    ) -> IntervalWorkload:
        """Construct an interval workload centered at `center` with half-width `radius`."""
        c_arr = np.asarray(center, dtype=np.float64).ravel()
        r_arr = np.asarray(radius, dtype=np.float64)
        if np.any(r_arr < 0):
            raise ValueError("Radius cannot be negative.")
        lower = c_arr - r_arr
        upper = c_arr + r_arr
        return cls(A=A, lower=lower, upper=upper, domain=domain)

    @property
    def num_queries(self) -> int:
        """Number of linear measurement queries k."""
        return self.A.shape[0]

    @property
    def num_variables(self) -> int:
        """State dimension d."""
        return self.A.shape[1]

    @property
    def is_exact(self) -> bool:
        """True if all lower bounds equal upper bounds within numerical precision."""
        return bool(np.allclose(self.lower, self.upper, atol=1e-12))

    def is_nested_in(self, other: IntervalWorkload, atol: float = 1e-12) -> bool:
        """Check if self is a sub-interval of other under identical measurement matrix A.

        Returns True if A == other.A and other.lower - atol <= self.lower and self.upper <= other.upper + atol.
        """
        if self.A.shape != other.A.shape:
            return False
        if not np.allclose(self.A, other.A, atol=atol):
            return False
        lower_contained = np.all(self.lower >= other.lower - atol)
        upper_contained = np.all(self.upper <= other.upper + atol)
        return bool(lower_contained and upper_contained)

    def linear_constraints(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Expose inequality and equality constraints for SciPy linprog.

        Returns
        -------
        A_ub:
            Inequality constraint matrix.
        b_ub:
            Inequality upper bound vector.
        A_eq:
            Equality constraint matrix (includes 1^T p = 1 and any exact queries).
        b_eq:
            Equality right-hand side vector.
        """
        # Form 2-sided inequality: A p <= u and -A p <= -ell
        A_ub = np.vstack([self.A, -self.A])
        b_ub = np.concatenate([self.upper, -self.lower])

        # Normalization constraint 1^T p = 1
        A_eq = np.ones((1, self.num_variables), dtype=np.float64)
        b_eq = np.array([1.0], dtype=np.float64)

        return A_ub, b_ub, A_eq, b_eq

    def verify_state(
        self,
        p: np.ndarray,
        tol: float = 1e-9,
    ) -> tuple[bool, float, float, float]:
        """Verify candidate PMF vector p against probability simplex and interval bounds.

        Returns
        -------
        is_valid:
            True if all constraints are satisfied within tolerance `tol`.
        max_workload_violation:
            Maximum violation of ell <= A p <= u (max(0, ell - A p, A p - u)).
        normalization_residual:
            abs(sum(p) - 1.0).
        min_probability:
            Minimum entry of p (should be >= -tol).
        """
        p_arr = np.asarray(p, dtype=np.float64)
        if p_arr.shape != (self.num_variables,):
            return False, float("inf"), float("inf"), float("-inf")

        min_p = float(np.min(p_arr))
        norm_res = abs(float(np.sum(p_arr)) - 1.0)

        Ap = self.A @ p_arr
        lower_viol = np.maximum(0.0, self.lower - Ap)
        upper_viol = np.maximum(0.0, Ap - self.upper)
        max_workload_viol = float(np.max(np.maximum(lower_viol, upper_viol)))

        is_valid = (
            min_p >= -tol
            and norm_res <= tol
            and max_workload_viol <= tol
        )
        return is_valid, max_workload_viol, norm_res, min_p


@dataclass(frozen=True)
class EllipsoidWorkload:
    """Ellipsoidal workload uncertainty region

        { p in Delta : (A p - center)^T covariance^{-1} (A p - center) <= threshold }.

    Attributes
    ----------
    A:
        Measurement operator matrix of shape (k, d).
    center:
        Ellipsoid center of length k (typically the noisy release).
    covariance:
        Symmetric positive definite (k, k) shape matrix.
    threshold:
        Positive radius-squared bound, e.g. a chi-square quantile.
    domain:
        Optional Domain object associated with the input dimension d.
    """

    A: np.ndarray
    center: np.ndarray
    covariance: np.ndarray
    threshold: float
    domain: Domain | None = None

    def __post_init__(self) -> None:
        A_arr = np.asarray(self.A, dtype=np.float64)
        center = np.asarray(self.center, dtype=np.float64).ravel()
        covariance = np.asarray(self.covariance, dtype=np.float64)
        if A_arr.ndim != 2:
            raise ValueError(f"Measurement matrix A must be 2D, got shape {A_arr.shape}.")
        k, d = A_arr.shape
        if center.shape != (k,) or covariance.shape != (k, k):
            raise ValueError("center and covariance must match the number of queries.")
        if not (np.isfinite(A_arr).all() and np.isfinite(center).all()
                and np.isfinite(covariance).all()):
            raise ValueError("A, center, and covariance must be finite.")
        if not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12):
            raise ValueError("covariance must be symmetric.")
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as exc:
            raise ValueError("covariance must be positive definite.") from exc
        if not (np.isfinite(self.threshold) and self.threshold > 0):
            raise ValueError(f"threshold must be positive and finite, got {self.threshold}.")
        if self.domain is not None and d != self.domain.num_states:
            raise ValueError("Measurement matrix column dimension does not match domain states.")
        for array in (A_arr, center, covariance):
            array.setflags(write=False)
        object.__setattr__(self, "A", A_arr)
        object.__setattr__(self, "center", center)
        object.__setattr__(self, "covariance", covariance)
        object.__setattr__(self, "threshold", float(self.threshold))
