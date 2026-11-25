"""Collect every number quoted in the manuscript's experiments section.

Reads only committed result artifacts (no simulation, no fitting) and writes
``results/paper_numbers/numbers.json``, with the source file of every entry, and
the LaTeX table bodies ``table_widths.tex`` and ``table_comparisons.tex``. The
manuscript copies these by hand; this script never writes into ``manuscript/``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification.seeding import stable_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from study_tools import bootstrap_p_value, holm_adjust

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = RESULTS / "paper_numbers"
KEYS = ["mechanism", "dataset", "target", "n", "epsilon"]
TARGETS = ["Adult-T1", "Bank-T1", "Credit-T1", "Adult-T2", "Bank-T2", "Credit-T2"]
MECHANISMS = ("laplace", "gaussian")
REPRESENTATIVE = {"n": 2000, "epsilon": 1.0}
# Names used in the paper for methods whose result files carry internal labels.
DISPLAY_NAMES = {
    "FACE-UNION-KL": "FACE-JOINT-KL",
    "FACE-UNIFORM-KL": "FACE-KL",
    "FACE-UNIFORM": "FACE (Hoeffding--Bernstein)",
    "REF-UNIFORM-KL": "REF-KL",
    "FACE-REF-JOINT-KL": "FACE+REF-JOINT-KL",
}
TRIALS = {
    "laplace": {"FACE-UNION-KL": "reference_adaptation/laplace/trials",
                "default": "shared_release_extensions/trials"},
    "gaussian": {"FACE-UNION-KL": "reference_adaptation/gaussian/trials",
                 "default": "gaussian_releases/trials"},
}
PAIRED_RESAMPLES = 2000
NOMINAL_COVERAGE = 0.95


def display(method: str) -> str:
    """Paper name of a method; result files keep their internal labels."""
    return DISPLAY_NAMES.get(method, method)


def load(relative: str, mechanism: str | None = None) -> pd.DataFrame:
    """Read a results CSV, normalizing the Gaussian study's epsilon column and the mechanism."""
    frame = pd.read_csv(RESULTS / relative)
    if "epsilon_equivalent" in frame:
        frame = frame.rename(columns={"epsilon_equivalent": "epsilon"})
    if mechanism is not None:
        frame["mechanism"] = mechanism
    if "method" in frame and frame["method"].str.contains(r" \(").any():
        frame["method"] = frame["method"].str.replace(r" \((laplace|gaussian)\)", "", regex=True)
    return frame


def summaries() -> pd.DataFrame:
    """Per-condition summaries of every reported method, both mechanisms."""
    frames = [
        load("noise_aware_certification/summary.csv", "laplace"),
        load("shared_release_extensions/summary.csv", "laplace"),
        load("gaussian_releases/summary.csv", "gaussian"),
        load("reference_adaptation/summary.csv"),
        load("ellipsoid_baseline/summary.csv"),
        load("reference_adaptation_ref/summary.csv"),
    ]
    columns = KEYS + ["method", "A_ID", "mean_width", "identified_set_coverage", "failures"]
    frame = pd.concat([f[columns] for f in frames], ignore_index=True)
    frame["stratum"] = np.where(frame.A_ID > 1e-9, "T2", "T1")
    return frame.drop_duplicates(KEYS + ["method"])


def comparisons() -> pd.DataFrame:
    """Paired, Holm-adjusted comparisons from the studies that record them."""
    frames = [
        load("shared_release_extensions/paired_comparison.csv", "laplace"),
        load("gaussian_releases/paired_comparison.csv", "gaussian"),
        load("reference_adaptation/paired_comparison.csv"),
        load("ellipsoid_baseline/paired_comparison.csv"),
        load("reference_adaptation_ref/paired_comparison.csv"),
    ]
    columns = KEYS + ["method", "comparator", "mean_difference", "reject_holm_05"]
    return pd.concat([f[columns] for f in frames], ignore_index=True)


def trial_widths(mechanism: str, method: str, stem: str) -> np.ndarray:
    """Per-release widths of a method from the committed trial file of one condition."""
    folder = TRIALS[mechanism].get(method, TRIALS[mechanism]["default"])
    frame = pd.read_csv(RESULTS / folder / f"{stem}.csv.gz")
    return (frame[f"{method}:upper"] - frame[f"{method}:lower"]).to_numpy()


def paired_from_trials(method: str, comparator: str, mechanism: str) -> pd.DataFrame:
    """Paired bootstrap comparisons over the 54 conditions, from committed trials only."""
    rows = []
    for dataset, targets in (("adult", ("Adult-T1", "Adult-T2")), ("bank", ("Bank-T1", "Bank-T2")),
                             ("credit", ("Credit-T1", "Credit-T2"))):
        for target in targets:
            for n in (500, 2000, 10000):
                for epsilon in (0.25, 1.0, 4.0):
                    stem = f"{dataset}-{target}-{n}-{epsilon:g}"
                    differences = (trial_widths(mechanism, method, stem)
                                   - trial_widths(mechanism, comparator, stem))
                    rng = np.random.default_rng(stable_seed(
                        "paper-numbers-paired-v1", mechanism, stem, method, comparator))
                    indices = rng.integers(0, len(differences),
                                           size=(PAIRED_RESAMPLES, len(differences)))
                    rows.append({"mechanism": mechanism, "dataset": dataset, "target": target,
                                 "n": n, "epsilon": epsilon, "method": method,
                                 "comparator": comparator,
                                 "mean_difference": float(differences.mean()),
                                 "p_value": bootstrap_p_value(differences, indices)})
    return holm_adjust(pd.DataFrame(rows))


def comparison_counts(paired: pd.DataFrame, strata: pd.Series, method: str,
                      comparator: str, mechanism: str, source: str) -> dict:
    rows = paired[(paired.method == method) & (paired.comparator == comparator)
                  & (paired.mechanism == mechanism)].copy()
    if len(rows) != 54:
        raise RuntimeError(f"{method} vs {comparator} ({mechanism}): {len(rows)} rows, expected 54.")
    rows["stratum"] = [strata[tuple(r[k] for k in KEYS)] for _, r in rows.iterrows()]
    wins = rows.mean_difference < 0
    return {
        "narrower": int(wins.sum()), "conditions": len(rows),
        "narrower_T1": int(wins[rows.stratum == "T1"].sum()),
        "narrower_T2": int(wins[rows.stratum == "T2"].sum()),
        "holm_favor": int((rows.reject_holm_05 & wins).sum()),
        "holm_oppose": int((rows.reject_holm_05 & (rows.mean_difference > 0)).sum()),
        "holm_not_rejected": int((~rows.reject_holm_05.astype(bool)).sum()),
        "mean_difference": float(rows.mean_difference.mean()),
        "losses": rows.loc[rows.mean_difference >= 0, ["target", "n", "epsilon", "mean_difference"]]
                      .round(4).to_dict("records"),
        "source": source,
    }


def finite_population_numbers() -> dict:
    """Coverage and width summaries of the finite-population study (experiment 16)."""
    from scipy.stats import beta

    summary = pd.read_csv(RESULTS / "finite_population/summary.csv")
    paired = pd.read_csv(RESULTS / "finite_population/paired_comparison.csv")
    summary["stratum"] = np.where(summary.A_ID > 1e-9, "T2", "T1")
    replicates = 500
    coverage = {}
    for (mechanism, method), rows in summary.groupby(["mechanism", "method"]):
        hits = np.round(rows.identified_set_coverage * replicates).astype(int)
        upper = [beta.ppf(0.975, h + 1, replicates - h) if h < replicates else 1.0 for h in hits]
        coverage[f"{display(method)} ({mechanism})"] = {
            "minimum": float(rows.identified_set_coverage.min()),
            "conditions_below_095": int((rows.identified_set_coverage < 0.95).sum()),
            "all_clopper_pearson_upper_at_least_095": bool(min(upper) >= 0.95),
            "failures": int(rows.failures.sum()),
        }
    comparisons = {}
    for (mechanism, method, comparator), rows in paired.groupby(["mechanism", "method", "comparator"]):
        wins = rows.mean_difference < 0
        comparisons[f"{display(method)} vs {display(comparator)} ({mechanism})"] = {
            "narrower": int(wins.sum()), "conditions": len(rows),
            "holm_favor": int((rows.reject_holm_05 & wins).sum()),
            "holm_oppose": int((rows.reject_holm_05 & (rows.mean_difference > 0)).sum()),
            "mean_difference": float(rows.mean_difference.mean()),
        }
    t2 = summary[summary.stratum == "T2"].assign(excess=lambda f: f.mean_width - f.A_ID)
    excess = {f"{display(m)} ({mech})": float(v)
              for (mech, m), v in t2.groupby(["mechanism", "method"]).excess.mean().items()}
    return {"coverage": coverage, "comparisons": comparisons,
            "mean_excess_width_over_A_ID_T2": excess,
            "source": "finite_population/{summary,paired_comparison}.csv"}


def parametric_bootstrap_numbers() -> dict:
    """Coverage and width summaries of the parametric-bootstrap study (experiment 17).

    A condition's shortfall below 0.95 is tested by the exact one-sided binomial
    p-value P(X <= hits | Binomial(releases, 0.95)), adjusted by Holm's procedure
    over the conditions of each noise law, as for the width comparisons. Coverage
    pooled over the conditions of each target stratum is tested the same way.
    """
    from scipy.stats import binom

    summary = pd.read_csv(RESULTS / "parametric_bootstrap/summary.csv")
    paired = load("parametric_bootstrap/paired_comparison.csv")
    summary["stratum"] = np.where(summary.A_ID > 1e-9, "T2", "T1")
    coverage = {}
    for mechanism, rows in summary.groupby("mechanism"):
        hits = np.round(rows.identified_set_coverage * rows.replicates).astype(int)
        p_values = binom.cdf(hits, rows.replicates, NOMINAL_COVERAGE)
        order = np.argsort(p_values)
        holm = np.empty_like(p_values)
        holm[order] = np.maximum.accumulate(
            np.minimum(1.0, p_values[order] * (len(p_values) - np.arange(len(p_values)))))
        pooled = {}
        for stratum, group in rows.assign(hits=hits).groupby("stratum"):
            total, releases = int(group.hits.sum()), int(group.replicates.sum())
            pooled[stratum] = {"coverage": total / releases,
                               "p_value_below_095": float(binom.cdf(total, releases,
                                                                    NOMINAL_COVERAGE))}
        coverage[mechanism] = {
            "minimum": float(rows.identified_set_coverage.min()),
            "conditions_below_095": int((rows.identified_set_coverage < 0.95).sum()),
            "unadjusted_p_below_0025": int((p_values < 0.025).sum()),
            "holm_significant_below_095": int((holm < 0.05).sum()),
            "minimum_holm_p_value": float(holm.min()),
            "pooled_by_stratum": pooled,
        }
    comparisons = {}
    for (mechanism, comparator), rows in paired.groupby(["mechanism", "comparator"]):
        wins = rows.mean_difference < 0
        comparisons[f"PARAM-BOOT vs {display(comparator)} ({mechanism})"] = {
            "narrower": int(wins.sum()), "conditions": len(rows),
            "holm_favor": int((rows.reject_holm_05 & wins).sum()),
            "holm_oppose": int((rows.reject_holm_05 & (rows.mean_difference > 0)).sum()),
            "mean_difference": float(rows.mean_difference.mean()),
        }
    return {"coverage": coverage, "comparisons": comparisons, "releases_per_condition": 100,
            "source": "parametric_bootstrap/{summary,paired_comparison}.csv"}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary, paired = summaries(), comparisons()
    strata = summary.drop_duplicates(KEYS).set_index(KEYS).stratum
    trial_pairs = [("REF-UNIFORM-KL", "FACE-UNIFORM-KL"), ("REF-UNIFORM-KL", "FACE-UNION-KL")]
    paired = pd.concat([paired] + [paired_from_trials(m, c, mech) for mech in MECHANISMS
                                   for m, c in trial_pairs], ignore_index=True)
    numbers: dict = {"coverage": {}, "comparisons": {}}

    for mechanism in MECHANISMS:
        for method in ("BOX", "BOX-CP", "ELLIPSOID", "FACE-UNIFORM-KL", "REF-UNIFORM-KL",
                       "FACE-UNION-KL"):
            rows = summary[(summary.mechanism == mechanism) & (summary.method == method)]
            if len(rows) != 54:
                raise RuntimeError(f"{method} ({mechanism}): {len(rows)} summary rows, expected 54.")
            numbers["coverage"][f"{method} ({mechanism})"] = {
                "minimum_identified_set_coverage": float(rows.identified_set_coverage.min()),
                "conditions_below_095": int((rows.identified_set_coverage < 0.95).sum()),
                "failures": int(rows.failures.sum()),
            }

    pairs = [
        ("FACE-UNION-KL", "BOX-CP", "reference_adaptation/paired_comparison.csv"),
        ("FACE-UNION-KL", "BOX", "reference_adaptation/paired_comparison.csv"),
        ("FACE-UNION-KL", "FACE-UNIFORM-KL", "reference_adaptation/paired_comparison.csv"),
        ("ELLIPSOID", "FACE-UNION-KL", "ellipsoid_baseline/paired_comparison.csv"),
        ("ELLIPSOID", "BOX-CP", "ellipsoid_baseline/paired_comparison.csv"),
        ("FACE-REF-JOINT-KL", "FACE-UNION-KL", "reference_adaptation_ref/paired_comparison.csv"),
        ("FACE-REF-JOINT-KL", "REF-UNIFORM-KL", "reference_adaptation_ref/paired_comparison.csv"),
        ("FACE-REF-JOINT-KL", "BOX-CP", "reference_adaptation_ref/paired_comparison.csv"),
        ("BOX-CP", "BOX", None),
    ]
    for mechanism in MECHANISMS:
        local = {"laplace": "shared_release_extensions/paired_comparison.csv",
                 "gaussian": "gaussian_releases/paired_comparison.csv"}[mechanism]
        for method, comparator, source in pairs + [
                ("FACE-UNIFORM-KL", "BOX-CP", None), ("FACE-UNIFORM-KL", "FACE-UNIFORM", None),
                ("REF-UNIFORM-KL", "BOX-CP", None),
                ("REF-UNIFORM-KL", "FACE-UNIFORM-KL", "trial files (paper_numbers.py)"),
                ("REF-UNIFORM-KL", "FACE-UNION-KL", "trial files (paper_numbers.py)")]:
            numbers["comparisons"][f"{method} vs {comparator} ({mechanism})"] = comparison_counts(
                paired, strata, method, comparator, mechanism, source or local)

    union = load("reference_adaptation/summary.csv")
    numbers["candidates"] = {
        "range": [int(union.candidates.min()), int(union.candidates.max())],
        "point_identified": sorted(union.loc[union.A_ID <= 1e-9, "candidates"].unique().tolist()),
        "source": "reference_adaptation/summary.csv",
        "num_references": json.loads((RESULTS / "reference_adaptation/config.json").read_text())
        ["num_references"],
    }
    pgm = load("private_pgm_baseline/summary.csv")
    pgm["stratum"] = np.where(pgm.A_ID > 1e-9, "T2", "T1")
    pgm["relative_mae"] = pgm.mean_absolute_error / pgm.truth
    worst = pgm.sort_values("relative_mae", ascending=False).iloc[0]
    numbers["private_pgm"] = {
        "mean_absolute_error": pgm.groupby(["mechanism", "stratum"]).mean_absolute_error.mean()
                                 .round(4).to_dict().__repr__(),
        "median_relative_mae_by_epsilon": {
            m: pgm[pgm.mechanism == m].groupby("epsilon").relative_mae.median().round(3).to_dict()
            for m in MECHANISMS},
        "inside_identified_interval_T2_mean": pgm[pgm.stratum == "T2"].groupby("mechanism")
            .inside_identified_interval.mean().round(3).to_dict(),
        "inside_identified_interval_T2_min": pgm[pgm.stratum == "T2"].groupby("mechanism")
            .inside_identified_interval.min().round(3).to_dict(),
        "t2_conditions_outside_more_than_5pct": int(
            (pgm[pgm.stratum == "T2"].inside_identified_interval < 0.95).sum()),
        "worst_relative_mae": {k: (float(worst[k]) if isinstance(worst[k], (float, np.floating))
                                   else worst[k]) for k in
                               ("mechanism", "target", "n", "epsilon", "truth",
                                "mean_absolute_error", "relative_mae")},
        "source": "private_pgm_baseline/summary.csv",
    }
    numbers["finite_population"] = finite_population_numbers()
    numbers["parametric_bootstrap"] = parametric_bootstrap_numbers()
    numbers["calibration_ratio"] = {
        key: json.loads((RESULTS / "benchmark_sensitivity_analysis/manifest.json").read_text())[key]
        for key in ("directional_calibration_min_ratio", "directional_calibration_max_ratio")}

    # Representative-condition widths, n = 2000 and epsilon (equivalent) = 1.
    methods = ["BOX", "BOX-CP", "ELLIPSOID", "FACE-UNIFORM-KL", "REF-UNIFORM-KL", "FACE-UNION-KL"]
    rep = summary[(summary.n == REPRESENTATIVE["n"]) & (summary.epsilon == REPRESENTATIVE["epsilon"])]
    # PARAM-BOOT is not in the table (100 releases per condition, not 500); count the
    # rows in which it is narrower than every tabulated method, for the caption.
    boot = pd.read_csv(RESULTS / "parametric_bootstrap/summary.csv")
    boot = boot[(boot.n == REPRESENTATIVE["n"]) & (boot.epsilon == REPRESENTATIVE["epsilon"])]
    boot_narrower = 0
    lines = []
    for mechanism in MECHANISMS:
        lines.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{mechanism.capitalize()}}}}} \\")
        for target in TARGETS:
            values = [float(rep[(rep.mechanism == mechanism) & (rep.target == target)
                                & (rep.method == m)].mean_width.iloc[0]) for m in methods]
            boot_width = float(boot[(boot.mechanism == mechanism)
                                    & (boot.target == target)].mean_width.iloc[0])
            boot_narrower += boot_width < min(values)
            # Bold every entry that displays as the minimum at three decimals.
            shown = [f"{v:.3f}" for v in values]
            best = min(shown, key=float)
            cells = [rf"\textbf{{{x}}}" if x == best else x for x in shown]
            lines.append(f"{target} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    (OUT / "table_widths.tex").write_text("\n".join(lines[:-1]) + "\n")
    numbers["parametric_bootstrap"]["width_table_rows_narrower_than_all"] = {
        "rows": boot_narrower, "of": len(MECHANISMS) * len(TARGETS), **REPRESENTATIVE}

    rows = []
    for method, comparator in (("FACE-UNION-KL", "BOX-CP"), ("REF-UNIFORM-KL", "BOX-CP"),
                               ("FACE-UNION-KL", "FACE-UNIFORM-KL"),
                               ("REF-UNIFORM-KL", "FACE-UNIFORM-KL"),
                               ("REF-UNIFORM-KL", "FACE-UNION-KL"),
                               ("FACE-UNIFORM-KL", "FACE-UNIFORM"), ("ELLIPSOID", "FACE-UNION-KL")):
        cells = []
        for mechanism in MECHANISMS:
            c = numbers["comparisons"][f"{method} vs {comparator} ({mechanism})"]
            # A difference that rounds to zero is shown without a sign.
            difference = c["mean_difference"] if abs(c["mean_difference"]) >= 5e-4 else 0.0
            cells.append(f"{c['narrower_T1']}/27 & {c['narrower_T2']}/27 & {c['narrower']}/54 & "
                         + (f"{difference:+.3f}" if difference else "0.000"))
        rows.append(f"{display(method)} vs {display(comparator)} & " + " & ".join(cells) + r" \\")
    (OUT / "table_comparisons.tex").write_text("\n".join(rows) + "\n")
    numbers["display_names"] = DISPLAY_NAMES
    (OUT / "numbers.json").write_text(json.dumps(numbers, indent=2, default=str) + "\n")
    print(json.dumps({k: numbers[k] for k in ("coverage", "candidates")}, indent=1))


if __name__ == "__main__":
    main()
