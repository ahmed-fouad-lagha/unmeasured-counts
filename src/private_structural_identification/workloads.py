from __future__ import annotations

from collections.abc import Sequence
from itertools import combinations, product

import numpy as np

from private_structural_identification.domains import Domain


def canonical_workload_scopes(
    num_variables_or_names: int | Sequence[int | str],
    max_order: int,
) -> list[tuple[int, ...]] | list[tuple[str, ...]]:
    """Generate all scope subsets up to max_order.

    Parameters
    ----------
    num_variables_or_names:
        Either the integer number of variables (producing integer scopes),
        or a sequence of variable names (producing string scopes).
    max_order:
        Maximum marginal order to include.

    Returns
    -------
    list of tuple
        All combination tuples of orders 1 .. max_order.
    """
    if max_order <= 0:
        raise ValueError("max_order must be positive.")

    if isinstance(num_variables_or_names, int):
        items = list(range(num_variables_or_names))
    else:
        items = list(num_variables_or_names)

    if max_order > len(items):
        raise ValueError(
            f"max_order ({max_order}) cannot exceed number of variables ({len(items)})."
        )

    scopes = []
    for order in range(1, max_order + 1):
        scopes.extend(combinations(items, order))
    return scopes


def marginal_operator(
    domain: Domain,
    scopes: Sequence[tuple[int, ...]] | Sequence[tuple[str, ...]],
) -> np.ndarray:
    """Construct the linear marginal operator matrix A.

    For a collection of marginal scopes, matrix A satisfies:
        A @ p = b
    where p is a joint PMF over the domain states (in lexicographical order)
    and b contains the marginal probabilities for every assignment to each scope.

    Parameters
    ----------
    domain:
        The finite product domain.
    scopes:
        Sequence of variable tuples defining the marginal scopes.
        Scopes may contain integer variable indices or variable name strings.

    Returns
    -------
    np.ndarray
        Binary indicator matrix of shape (num_constraints, domain.num_states).
    """
    if len(scopes) == 0:
        raise ValueError("scopes cannot be empty.")

    resolved_scopes: list[tuple[int, ...]] = []
    for s in scopes:
        if len(s) == 0:
            raise ValueError("Scope tuple cannot be empty.")
        resolved = tuple(domain.resolve_variable(v) for v in s)
        if len(set(resolved)) != len(resolved):
            raise ValueError(f"Scope {s} contains duplicate variables.")
        resolved_scopes.append(resolved)

    rows = []
    states = domain.states

    for scope in resolved_scopes:
        cardinalities_in_scope = [domain.cardinalities[v] for v in scope]
        scope_cols = np.array(scope, dtype=np.int64)
        sub_states = states[:, scope_cols]

        for val_tuple in product(*(range(q) for q in cardinalities_in_scope)):
            val_arr = np.array(val_tuple, dtype=np.int64)
            match_mask = np.all(sub_states == val_arr, axis=1)
            rows.append(match_mask.astype(np.float64))

    return np.vstack(rows)


def evaluate_workload(
    A: np.ndarray,
    p: np.ndarray,
) -> np.ndarray:
    """Evaluate the marginal workload b = A @ p.

    Parameters
    ----------
    A:
        Marginal operator matrix of shape (num_constraints, num_states).
    p:
        Joint PMF vector of shape (num_states,).

    Returns
    -------
    np.ndarray
        Marginal probabilities vector b of shape (num_constraints,).
    """
    p_arr = np.asarray(p, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.shape[0] != A.shape[1]:
        raise ValueError(
            f"Shape mismatch: A has {A.shape[1]} columns, but p has shape {p_arr.shape}."
        )
    return A @ p_arr
