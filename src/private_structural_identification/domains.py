from __future__ import annotations

from itertools import product
from typing import Sequence
import numpy as np


class Domain:
    """Deterministic finite product-domain representation.

    For variables X_0, ..., X_{d-1} with cardinalities q_0, ..., q_{d-1},
    states are enumerated in lexicographical order.

    Example
    -------
    cardinalities = [2, 2, 2, 2]
    => 16 states from (0,0,0,0) to (1,1,1,1).
    """

    def __init__(
        self,
        cardinalities: Sequence[int],
        variable_names: Sequence[str] | None = None,
    ) -> None:
        if len(cardinalities) == 0:
            raise ValueError("Domain must have at least one variable.")

        for i, q in enumerate(cardinalities):
            if not isinstance(q, (int, np.integer)) or q < 1:
                raise ValueError(
                    f"Cardinality for variable {i} must be a positive integer, got {q}."
                )

        self._cardinalities: tuple[int, ...] = tuple(int(q) for q in cardinalities)

        if variable_names is not None:
            if len(variable_names) != len(self._cardinalities):
                raise ValueError(
                    f"Number of variable names ({len(variable_names)}) does not match "
                    f"number of variables ({len(self._cardinalities)})."
                )
            if len(set(variable_names)) != len(variable_names):
                raise ValueError("Variable names must be unique.")
            self._variable_names: tuple[str, ...] = tuple(str(name) for name in variable_names)
        else:
            self._variable_names = tuple(f"x{i}" for i in range(len(self._cardinalities)))

        self._name_to_index: dict[str, int] = {
            name: idx for idx, name in enumerate(self._variable_names)
        }

        # Multipliers for mixed-radix flat index calculation
        multipliers = []
        acc = 1
        for q in reversed(self._cardinalities):
            multipliers.append(acc)
            acc *= q
        self._multipliers: tuple[int, ...] = tuple(reversed(multipliers))
        self._num_states: int = acc

        # Materialize states array when state space is reasonably sized
        self._states: np.ndarray | None = None
        if self._num_states <= 100_000:
            state_list = list(product(*(range(q) for q in self._cardinalities)))
            self._states = np.array(state_list, dtype=np.int64)

    @property
    def cardinalities(self) -> tuple[int, ...]:
        return self._cardinalities

    @property
    def variable_names(self) -> tuple[str, ...]:
        return self._variable_names

    @property
    def num_variables(self) -> int:
        return len(self._cardinalities)

    @property
    def num_states(self) -> int:
        return self._num_states

    @property
    def states(self) -> np.ndarray:
        if self._states is None:
            if self._num_states > 1_000_000:
                raise MemoryError(
                    f"Cannot materialize full states array for domain with {self._num_states} states."
                )
            state_list = list(product(*(range(q) for q in self._cardinalities)))
            self._states = np.array(state_list, dtype=np.int64)
        return self._states

    def resolve_variable(self, var: int | str) -> int:
        """Map variable name or index to integer variable index."""
        if isinstance(var, (int, np.integer)):
            idx = int(var)
            if not 0 <= idx < self.num_variables:
                raise ValueError(
                    f"Variable index {idx} out of range [0, {self.num_variables - 1}]."
                )
            return idx
        elif isinstance(var, str):
            if var not in self._name_to_index:
                raise ValueError(
                    f"Unknown variable name '{var}'. Valid names: {self._variable_names}."
                )
            return self._name_to_index[var]
        else:
            raise TypeError(f"Variable must be int or str, got {type(var).__name__}.")

    def state_to_index(self, state: Sequence[int] | tuple[int, ...]) -> int:
        """Map a tuple/sequence state to its lexicographical flat index."""
        t_state = tuple(int(x) for x in state)
        if len(t_state) != self.num_variables:
            raise ValueError(
                f"State length {len(t_state)} does not match number of variables {self.num_variables}."
            )
        idx = 0
        for x, q, m in zip(t_state, self._cardinalities, self._multipliers):
            if not 0 <= x < q:
                raise ValueError(f"State {t_state} is out of domain bounds {self._cardinalities}.")
            idx += x * m
        return idx

    def index_to_state(self, index: int) -> tuple[int, ...]:
        """Map flat index to state tuple."""
        if not 0 <= index < self._num_states:
            raise IndexError(
                f"Index {index} out of range [0, {self._num_states - 1}]."
            )
        if self._states is not None:
            return tuple(int(x) for x in self._states[index])
        res = []
        rem = index
        for m in self._multipliers:
            res.append(rem // m)
            rem = rem % m
        return tuple(res)

    def validate_pmf(self, p: np.ndarray, tol: float = 1e-9) -> bool:
        """Verify that vector p is a valid PMF on this domain."""
        if not isinstance(p, np.ndarray):
            p = np.asarray(p, dtype=float)
        if p.shape != (self._num_states,):
            return False
        if np.any(p < -tol):
            return False
        if abs(float(np.sum(p)) - 1.0) > tol:
            return False
        return True

    def uniform_pmf(self) -> np.ndarray:
        """Return the uniform probability distribution over the domain."""
        return np.full(self._num_states, 1.0 / self._num_states, dtype=np.float64)

    def normalize_pmf(self, p: np.ndarray) -> np.ndarray:
        """Normalize a non-negative vector to sum to 1."""
        p_arr = np.asarray(p, dtype=np.float64)
        total = float(np.sum(p_arr))
        if total <= 0.0:
            raise ValueError(f"Cannot normalize vector with non-positive sum {total}.")
        return p_arr / total

    def __repr__(self) -> str:
        return (
            f"Domain(cardinalities={self._cardinalities}, "
            f"variable_names={self._variable_names}, "
            f"num_states={self._num_states})"
        )
