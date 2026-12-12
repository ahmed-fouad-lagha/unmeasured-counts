"""Pilot-split release: learn certificate directions from a disjoint pilot release.

Design
    The curator splits the n records at random into a pilot part (n_pilot records)
    and a certification part (n_cert = n - n_pilot) and releases the workload of
    each part with its own noise. Each person is in one part only, so under the
    replace-one relation a change to one person changes one of the two releases:
    by parallel composition the pair is epsilon-DP (rho-zCDP) when each release is.
    The split is random and independent of the data.

Certification
    A reference distribution is fitted to the pilot release (Private-PGM: mirror
    descent on the Gaussian-weighted squared loss), and FACE directions are
    selected at that reference for the certification noise scale. The directions
    depend on the pilot records and pilot noise only, which are independent of the
    certification records and noise, so the fixed-direction guarantee applies to
    the certification release exactly as for a data-free reference.

A public sample can replace the pilot release: ``reference_from_records``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from private_structural_identification.factored import (
    FactoredWorkload,
    factored_intersected_endpoints,
    factored_noise_aware_directions,
)
from private_structural_identification.sampling import JointSamplingPrivacyBudget, NoiseDistribution
from private_structural_identification.target_aware import DirectionalBound, DualDirectionPair

UNIFORM_SHARE = 1e-6


def pilot_split(sample_size: int, fraction: float) -> tuple[int, int]:
    """(n_pilot, n_cert) for a pilot share ``fraction`` of ``sample_size`` records."""
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}.")
    n_pilot = int(np.floor(fraction * sample_size))
    if n_pilot < 1 or n_pilot >= sample_size:
        raise ValueError("Both parts of the split must be nonempty.")
    return n_pilot, sample_size - n_pilot


def measurement_stddev(scale: float, noise: NoiseDistribution) -> float:
    """Standard deviation of one noise coordinate (Laplace scale s has sd sqrt(2) s)."""
    return float(np.sqrt(2.0) * scale) if noise == "laplace" else float(scale)


def reference_from_release(
    model: FactoredWorkload,
    noisy_workload: np.ndarray,
    stddev: float,
    iterations: int = 3000,
) -> np.ndarray:
    """Clique marginals of a Private-PGM fit to a noisy release of ``model.scopes``.

    The fitted graphical model is a single distribution, so its clique marginals
    are consistent and form a valid reference for ``factored_noise_aware_directions``.
    """
    try:
        import jax
        jax.config.update("jax_enable_x64", True)
        import mbi
    except ImportError as exc:
        raise ImportError("The pilot reference needs the mbi package (Private-PGM).") from exc
    cards = model.cardinalities
    names = tuple(f"x{i}" for i in range(len(cards)))
    domain = mbi.Domain(names, cards)
    release = np.asarray(noisy_workload, dtype=np.float64)
    measurements = []
    for scope, start in zip(model.scopes, model.row_offsets):
        size = int(np.prod([cards[v] for v in scope]))
        measurements.append(mbi.LinearMeasurement(
            release[start:start + size], tuple(names[v] for v in scope), stddev=stddev))
    fitted = mbi.estimation.MirrorDescent().estimate(domain, measurements, known_total=1.0,
                                                     iters=iterations)
    parts = []
    for clique in model.cliques:
        table = np.asarray(fitted.project(tuple(names[v] for v in clique)).datavector(),
                           dtype=np.float64)
        table = np.clip(table, 0.0, None)
        parts.append(table / table.sum())
    # Mix in a tiny share of the uniform distribution: graphical-model fits can carry
    # probabilities near 1e-200, which break LP scaling. Both parts are consistent
    # clique marginals, so the mixture is one as well; the share uses no data.
    uniform = model.clique_marginals_of_product([np.full(q, 1.0 / q) for q in cards])
    return (1.0 - UNIFORM_SHARE) * np.concatenate(parts) + UNIFORM_SHARE * uniform


def reference_from_records(model: FactoredWorkload, records: np.ndarray) -> np.ndarray:
    """Empirical clique marginals of public records, as a reference."""
    return model.clique_marginals_of_records(records)


def pilot_directions(
    model: FactoredWorkload,
    reference: np.ndarray,
    certification_size: int,
    certification_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    noise: NoiseDistribution = "laplace",
    radius_model: str = "socp",
) -> list[DualDirectionPair]:
    """FACE directions at the pilot reference, for the certification release."""
    return [factored_noise_aware_directions(
        model, certification_size, certification_scale, reference, budget=budget,
        noise=noise, allow_inaccurate=True, radius_model=radius_model).dual_pair]


def pilot_certificate(
    model: FactoredWorkload,
    pilot_release: np.ndarray,
    certification_release: np.ndarray,
    pilot_scale: float,
    certification_size: int,
    certification_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    noise: NoiseDistribution = "laplace",
    bound: DirectionalBound = "one_sided_exact",
    extra_directions: Sequence[DualDirectionPair] = (),
) -> tuple[float, float]:
    """Interval for the identified interval from a pilot-split release (raw endpoints).

    ``extra_directions`` (fixed before either release, e.g. data-free candidates)
    are certified jointly with the pilot direction at alpha / K each.
    """
    reference = reference_from_release(model, pilot_release,
                                       measurement_stddev(pilot_scale, noise))
    pairs = pilot_directions(model, reference, certification_size, certification_scale,
                             budget=budget, noise=noise) + list(extra_directions)
    return factored_intersected_endpoints(model, pairs, certification_release,
                                          certification_size, certification_scale,
                                          budget=budget, bound=bound, noise=noise)


def half_budget(budget: JointSamplingPrivacyBudget | None) -> JointSamplingPrivacyBudget:
    budget = budget or JointSamplingPrivacyBudget.equal_split(0.05)
    return JointSamplingPrivacyBudget(total_alpha=budget.total_alpha / 2,
                                      alpha_samp=budget.alpha_samp / 2,
                                      alpha_priv=budget.alpha_priv / 2)


def combined_certificate(
    model: FactoredWorkload,
    directions: Sequence[DualDirectionPair],
    certification_release: np.ndarray,
    certification_size: int,
    certification_scale: float,
    budget: JointSamplingPrivacyBudget | None = None,
    noise: NoiseDistribution = "laplace",
    bound: DirectionalBound = "one_sided_exact",
) -> tuple[float, float]:
    """Intersection of a directional certificate and LOCAL-BOX-CP, each at half the budget.

    The directional part certifies ``directions`` jointly (alpha / (2K) each); the box
    part is ``FactoredWorkload.local_box_interval`` at alpha / 2. Each contains the
    identified interval with probability at least 1 - alpha / 2, so their
    intersection does with probability at least 1 - alpha. An empty local box
    contributes no constraint. Raw endpoints are returned (clip to the target range).
    """
    half = half_budget(budget)
    low, high = factored_intersected_endpoints(model, directions, certification_release,
                                               certification_size, certification_scale,
                                               budget=half, bound=bound, noise=noise)
    box_low, box_high, failed = model.local_box_interval(
        certification_release, certification_size, certification_scale, budget=half, noise=noise)
    if not failed:
        low, high = max(low, box_low), min(high, box_high)
    return low, high
