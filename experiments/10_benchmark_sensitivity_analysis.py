"""Benchmark sensitivity analyses over frozen shared-release artifacts.

This script does not rerun the certificate simulations.  It derives the
stratified comparisons, a Holm multiplicity analysis, matrix-rank diagnostics,
the directional-radius calibration ratio, and a small runtime diagnostic from
the saved trials and source matrices.  Outputs are written to
``results/benchmark_sensitivity_analysis``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import brentq

from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.laplace import laplace_simultaneous_radius
from private_structural_identification.noise_aware import find_noise_aware_dual_directions
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.sampling import hoeffding_simultaneous_radius
from private_structural_identification.seeding import stable_seed
from private_structural_identification.uncertainty import IntervalWorkload

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "results/noise_aware_certification/summary.csv"
TRIALS = ROOT / "results/noise_aware_certification/trials"
OUT = ROOT / "results/benchmark_sensitivity_analysis"
TOL = 1e-7


def trial_condition(path: Path) -> tuple[str, str, int, float]:
    parts = path.name.replace(".csv.gz", "").split("-")
    return parts[0], f"{parts[1]}-{parts[2]}", int(parts[3]), float(parts[4])


def stratified() -> pd.DataFrame:
    summary = pd.read_csv(SUMMARY)
    summary["stratum"] = np.where(summary.target.str.endswith("T1"), "T1", "T2")
    piv = summary.pivot_table(
        index=["dataset", "target", "n", "epsilon"], columns="method",
        values="mean_width").reset_index()
    piv["stratum"] = np.where(piv.target.str.endswith("T1"), "T1", "T2")
    rows = []
    for method in ("TA-UNIFORM", "FACE-UNIFORM", "REF-UNIFORM"):
        for comparator in ("BOX", "TA-UNIFORM"):
            if method == comparator:
                continue
            difference = piv[method] - piv[comparator]
            for stratum in ("T1", "T2", "all"):
                mask = np.ones(len(piv), dtype=bool) if stratum == "all" else piv.stratum == stratum
                rows.append({
                    "method": method, "comparator": comparator, "stratum": stratum,
                    "conditions": int(mask.sum()),
                    "wins": int((difference[mask] < -TOL).sum()),
                    "losses": int((difference[mask] > TOL).sum()),
                    "mean_difference": float(difference[mask].mean()),
                    "mean_width_method": float(piv.loc[mask, method].mean()),
                    "mean_width_comparator": float(piv.loc[mask, comparator].mean()),
                })
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "stratified_comparison.csv", index=False)
    return result


def multiplicity() -> pd.DataFrame:
    rows = []
    for path in sorted(TRIALS.glob("*.csv.gz")):
        dataset, target, n, epsilon = trial_condition(path)
        frame = pd.read_csv(path)
        for method, comparator in (("FACE-UNIFORM", "TA-UNIFORM"),
                                   ("FACE-UNIFORM", "BOX"),
                                   ("REF-UNIFORM", "BOX")):
            difference = ((frame[f"{method}:upper"] - frame[f"{method}:lower"])
                          - (frame[f"{comparator}:upper"] - frame[f"{comparator}:lower"]))
            rng = np.random.default_rng(stable_seed(
                "benchmark-comparison-multiplicity-v1", path.name, method, comparator))
            indices = rng.integers(0, len(difference), size=(2000, len(difference)))
            means = difference.values[indices].mean(axis=1)
            p_value = 2 * min((means >= 0).mean(), (means <= 0).mean())
            p_value = min(1.0, max(float(p_value), 1 / 2000))
            rows.append({
                "dataset": dataset, "target": target, "n": n, "epsilon": epsilon,
                "method": method, "comparator": comparator,
                "mean_difference": float(difference.mean()), "p_value": p_value,
            })
    raw = pd.DataFrame(rows)
    raw["holm_adjusted_p"] = np.nan
    raw["reject_holm_05"] = False
    for (method, comparator), group in raw.groupby(["method", "comparator"], sort=False):
        order = group.p_value.sort_values().index
        m = len(order)
        adjusted = np.maximum.accumulate(
            np.minimum(1.0, (m - np.arange(m)) * raw.loc[order, "p_value"].values))
        raw.loc[order, "holm_adjusted_p"] = adjusted
        raw.loc[order, "reject_holm_05"] = adjusted <= .05
    raw.to_csv(OUT / "multiplicity.csv", index=False)
    return raw


def rank_diagnostics() -> pd.DataFrame:
    frame = pd.read_csv(ROOT / "results/real_data_benchmark/dataset_summary.csv")
    frame["redundant_rows"] = frame.num_queries_k - frame.matrix_rank
    frame.to_csv(OUT / "rank_redundancy.csv", index=False)
    return frame


def _laplace_sum_cdf(x: float, weights: np.ndarray) -> float:
    """Evaluate the CDF of a symmetric weighted sum of unit Laplace variables."""
    if x <= 0:
        return 0.5
    weights = np.abs(np.asarray(weights, dtype=float))
    weights = weights[weights > 1e-14]
    if weights.size == 0:
        return 1.0

    def integrand(u: float) -> float:
        if u == 0:
            return 1.0
        characteristic = np.prod(1.0 / (1.0 + (weights * u / x) ** 2))
        return float(characteristic / u)

    # Gil--Pelaez inversion after u=t*x removes the singularity at zero.
    # QUADPACK's oscillatory rule avoids simulation and remains stable in the
    # far tail of the characteristic function.
    integral, _ = quad(
        integrand,
        0.0,
        np.inf,
        weight="sin",
        wvar=1.0,
        epsabs=2e-9,
        epsrel=2e-9,
        limit=500,
    )
    return float(0.5 + integral / np.pi)


def exact_laplace_sum_quantile(
    direction: np.ndarray, scale: float, alpha: float
) -> float:
    """Compute a two-sided numerical quantile for a weighted Laplace sum."""
    weights = np.abs(np.asarray(direction, dtype=float).ravel()) * scale
    if not 0.0 < alpha < 1.0 or scale <= 0:
        raise ValueError("scale must be positive and alpha must be in (0, 1).")
    if np.max(weights, initial=0.0) == 0:
        return 0.0
    target = 1.0 - alpha / 2.0
    upper = float(
        scale
        * (
            np.log(2.0 / alpha) * np.max(np.abs(direction))
            + np.sqrt(
                np.log(2.0 / alpha) ** 2 * np.max(np.abs(direction)) ** 2
                + 4.0 * np.log(2.0 / alpha) * np.sum(np.asarray(direction) ** 2)
            )
        )
    )
    return float(
        brentq(
            lambda x: _laplace_sum_cdf(x, weights) - target,
            0.0,
            max(upper, scale),
            xtol=1e-8,
            rtol=1e-10,
        )
    )


def radius_ratio(alpha: float = .0125) -> dict[str, float]:
    """Exact scalar Laplace quantile versus the Bernstein directional radius."""
    gamma = float(np.log(2 / alpha))
    exact = float(np.log(1 / alpha))
    bernstein = gamma + float(np.sqrt(gamma ** 2 + 4 * gamma))
    return {"alpha": alpha, "exact_scalar_quantile": exact,
            "bernstein_radius": bernstein, "ratio": bernstein / exact}


def directional_calibration(alpha: float = .0125) -> pd.DataFrame:
    """Compare exact and Bernstein privacy radii on benchmark-selected directions."""
    rows = []
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        scale = 2 * benchmark.num_scopes / (2000 * 1.0)
        uniform = np.full(len(benchmark.P_pop), 1 / len(benchmark.P_pop))
        for target, c in benchmark.target_vectors.items():
            for selection in ("reference_optimal", "reference_radius"):
                selected = find_noise_aware_dual_directions(
                    benchmark.A_workload,
                    c,
                    2000,
                    scale,
                    uniform,
                    selection=selection,
                )
                for endpoint, direction, bernstein in (
                    ("upper", selected.dual_pair.lambda_upper, selected.radius_upper),
                    ("lower", selected.dual_pair.mu_lower, selected.radius_lower),
                ):
                    exact = exact_laplace_sum_quantile(direction, scale, alpha)
                    rows.append({
                        "dataset": benchmark.name,
                        "target": target,
                        "selection": selection,
                        "endpoint": endpoint,
                        "bernstein_radius": float(bernstein),
                        "exact_radius": exact,
                        "bernstein_to_exact": float(bernstein / exact) if exact else 1.0,
                    })
    frame = pd.DataFrame(rows)
    frame.to_csv(OUT / "directional_calibration.csv", index=False)
    return frame


def runtime() -> pd.DataFrame:
    rows = []
    for loader in (load_adult_benchmark, load_bank_benchmark, load_credit_benchmark):
        benchmark = loader()
        A, p = benchmark.A_workload, benchmark.P_pop
        k = A.shape[0]
        scale = 2 * benchmark.num_scopes / (2000 * 1.0)
        radius = (hoeffding_simultaneous_radius(k, 2000, .025)
                  + laplace_simultaneous_radius(scale, k, .025))
        release = A @ p
        uniform = np.full(len(p), 1 / len(p))
        for target, c in benchmark.target_vectors.items():
            find_noise_aware_dual_directions(
                A, c, 2000, scale, uniform, selection="reference_optimal")
            selection_times, box_times = [], []
            for _ in range(5):
                started = perf_counter()
                find_noise_aware_dual_directions(
                    A, c, 2000, scale, uniform, selection="reference_optimal")
                selection_times.append(perf_counter() - started)
                started = perf_counter()
                interval_structural_bounds(IntervalWorkload(
                    A, release - radius, release + radius, benchmark.domain), c)
                box_times.append(perf_counter() - started)
            rows.append({
                "dataset": benchmark.name, "target": target, "k": k, "m": len(p),
                "face_selection_seconds": float(np.median(selection_times)),
                "box_lp_seconds": float(np.median(box_times)),
            })
    frame = pd.DataFrame(rows)
    frame["selection_to_lp_ratio"] = frame.face_selection_seconds / frame.box_lp_seconds
    frame.to_csv(OUT / "runtime.csv", index=False)
    return frame


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    stratified_frame = stratified()
    multiplicity_frame = multiplicity()
    rank_frame = rank_diagnostics()
    ratio = radius_ratio()
    calibration_frame = directional_calibration()
    runtime_frame = runtime()
    nonzero_calibration = calibration_frame[calibration_frame.exact_radius > 1e-6]
    (OUT / "radius_calibration.json").write_text(json.dumps(ratio, indent=2) + "\n")
    manifest = {
        "source": "frozen results/noise_aware_certification and real_data_benchmark artifacts",
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "bootstrap_resamples": 2000,
        "multiplicity_family": "54 conditions per method/comparator pair",
        "summary_rows": len(stratified_frame),
        "multiplicity_rows": len(multiplicity_frame),
        "rank_rows": len(rank_frame),
        "runtime_rows": len(runtime_frame),
        "radius_ratio": ratio,
        "directional_calibration_rows": len(calibration_frame),
        "directional_calibration_nonzero_rows": len(nonzero_calibration),
        "directional_calibration_min_ratio": float(
            nonzero_calibration.bernstein_to_exact.min()
        ),
        "directional_calibration_max_ratio": float(
            nonzero_calibration.bernstein_to_exact.max()
        ),
        "directional_calibration_mean_ratio": float(
            nonzero_calibration.bernstein_to_exact.mean()
        ),
        "runtime_median_seconds": {
            "face_selection": float(runtime_frame.face_selection_seconds.median()),
            "box_lp": float(runtime_frame.box_lp_seconds.median()),
        },
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
