from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from private_structural_identification.domains import Domain


def finite_group_integrity_functional(
    domain: Domain,
    shift: int = 0,
) -> np.ndarray:
    """Construct the linear structural integrity functional for the finite group model:

        I(p) = c^T p

    where c(x_0, ..., x_{m-1}, y) = 1 if y == sum(x_0, ..., x_{m-1}) + shift (mod q),
    and 0 otherwise.

    Parameters
    ----------
    domain:
        The finite group product domain (m input variables + 1 target variable y).
    shift:
        The group shift in Z_q.

    Returns
    -------
    np.ndarray
        Binary indicator vector c of shape (domain.num_states,).
    """
    if domain.num_variables < 2:
        raise ValueError("Finite group domain must have at least 2 variables (inputs + target).")

    q = domain.cardinalities[-1]
    for idx, card in enumerate(domain.cardinalities):
        if card != q:
            raise ValueError(
                f"Variable {idx} has cardinality {card}, expected {q} for finite group Z_{q}."
            )

    states = domain.states
    inputs = states[:, :-1]
    target = states[:, -1]

    sum_inputs = np.sum(inputs, axis=1) % q
    expected_target = (sum_inputs + shift) % q

    c = (target == expected_target).astype(np.float64)
    return c


def state_indicator_functional(
    domain: Domain,
    state: Sequence[int] | tuple[int, ...],
) -> np.ndarray:
    """Construct an indicator functional c for a single target state: c^T p = p(state).

    Parameters
    ----------
    domain:
        The product domain.
    state:
        Target state tuple or sequence.

    Returns
    -------
    np.ndarray
        One-hot indicator vector of shape (domain.num_states,).
    """
    idx = domain.state_to_index(state)
    c = np.zeros(domain.num_states, dtype=np.float64)
    c[idx] = 1.0
    return c


def total_variation_distance(
    p1: np.ndarray,
    p2: np.ndarray,
) -> float:
    """Compute total variation distance 0.5 * ||p1 - p2||_1 between two PMFs."""
    p1_arr = np.asarray(p1, dtype=np.float64)
    p2_arr = np.asarray(p2, dtype=np.float64)
    return float(0.5 * np.sum(np.abs(p1_arr - p2_arr)))
