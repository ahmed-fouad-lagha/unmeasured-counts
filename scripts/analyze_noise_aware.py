"""Audit saved noise-aware certificates and summarize the added comparison study."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import (
    directional_laplace_radius,
    directional_sampling_radius,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/noise_aware_certification"


def main():
    config = json.loads((RESULTS / "config.json").read_text())
    manifest = json.loads((RESULTS / "manifest.json").read_text())
    if not manifest["completed"]:
        raise RuntimeError("Study is incomplete.")
    source_commit = config.get("source_commit")
    for path, expected in config["source_sha256"].items():
        current = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
        if current == expected:
            continue
        if source_commit:
            historical = subprocess.run(
                ["git", "show", f"{source_commit}:{path}"], cwd=ROOT,
                check=False, capture_output=True,
            )
            if historical.returncode == 0 and hashlib.sha256(historical.stdout).hexdigest() == expected:
                continue
        raise RuntimeError(f"Study source does not match its recorded hash: {path}")
    summary = pd.read_csv(RESULTS / "summary.csv")
    paired = pd.read_csv(RESULTS / "paired_comparison.csv")
    pivot = summary.pivot(index=["target", "n", "epsilon"], columns="method", values="mean_width")
    representative = pivot[(pivot.index.get_level_values("n") == 2000)
                           & (pivot.index.get_level_values("epsilon") == 1.)]
    representative.to_csv(RESULTS / "representative_table.csv")
    numerical = []
    models = {b.name: b for b in (load_adult_benchmark(), load_bank_benchmark(), load_credit_benchmark())}
    for row in json.loads((RESULTS / "directions.json").read_text()):
        b = models[row["dataset"]]
        A, c, pair = b.A_workload, b.target_vectors[row["target"]], row["dual_pair"]
        lam, mu = np.array(pair["lambda_upper"]), np.array(pair["mu_lower"])
        nu, eta = pair["nu_upper"], pair["eta_lower"]
        pref = b.P_pop if row["method"].endswith("ORACLE") else np.full(len(c), 1 / len(c))
        scale = 2 * b.num_scopes / (row["n"] * row["epsilon"])
        radii = [directional_sampling_radius(A, v, row["n"], .0125)
                 + directional_laplace_radius(v, scale, .0125) for v in (lam, mu)]
        numerical.append({
            **{key: row[key] for key in ("dataset", "target", "n", "epsilon", "method")},
            "post_repair_violation": float(max(0., np.max(c - A.T @ lam - nu),
                                                np.max(A.T @ mu + eta - c))),
            "reference_value_error": float(max(abs(lam @ (A @ pref) + nu - row["reference_upper"]),
                                                 abs(mu @ (A @ pref) + eta - row["reference_lower"]))),
            "radius_error": float(max(abs(radii[0] - row["radius_upper"]),
                                        abs(radii[1] - row["radius_lower"]))),
            "reference_slack": max(row["upper_reference_slack"], row["lower_reference_slack"]),
            "optimal": all(status == "optimal" for status in row["solver_statuses"]),
        })
    numeric = pd.DataFrame(numerical)
    if numeric.post_repair_violation.max() > 0 or numeric.radius_error.max() > 1e-12:
        raise RuntimeError("Saved certificate audit failed.")
    numeric.to_csv(RESULTS / "solver_audit.csv", index=False)

    sensitivity = []
    for path in sorted((RESULTS / "trials").glob("*.csv.gz")):
        trials = pd.read_csv(path)
        if not trials["BOX:failed"].any():
            continue
        # Locate condition by the stable filename rather than guessing split fields.
        condition = next(row for row in summary[summary.method == "BOX"].to_dict("records")
                         if path.name == f'{row["dataset"]}-{row["target"]}-{row["n"]}-{row["epsilon"]:g}.csv.gz')
        for method in config["methods"][1:]:
            keep = ~(trials["BOX:failed"] | trials[f"{method}:failed"])
            diff = (trials[f"{method}:upper"] - trials[f"{method}:lower"]
                    - trials["BOX:upper"] + trials["BOX:lower"])[keep].to_numpy()
            rng = np.random.default_rng(stable_seed("noise-aware-success", path.name, method))
            means = diff[rng.integers(0, len(diff), size=(1000, len(diff)))].mean(axis=1)
            sensitivity.append({
                **{key: condition[key] for key in ("dataset", "target", "n", "epsilon")},
                "method": method, "successful_pairs": len(diff),
                "mean_difference_successful": float(diff.mean()),
                "ci_lower_successful": float(np.quantile(means, .025)),
                "ci_upper_successful": float(np.quantile(means, .975)),
            })
    pd.DataFrame(sensitivity).to_csv(RESULTS / "successful_pair_sensitivity.csv", index=False)
    against_box = paired[paired.comparator == "BOX"]
    audit = {
        "study_source_hashes_verified": True,
        "conditions": len(pivot),
        "strictly_smaller_mean_width_than_box": against_box.assign(
            smaller=against_box.mean_difference < -1e-7).groupby("method").smaller.sum().to_dict(),
        "ci_excludes_zero_favoring_method_over_box": against_box.assign(
            excludes=against_box.ci_upper < 0).groupby("method").excludes.sum().to_dict(),
        "min_point_coverage_by_method": summary.groupby("method").point_coverage.min().to_dict(),
        "min_identified_set_coverage_by_method": summary.groupby("method").identified_set_coverage.min().to_dict(),
        "flagged_failures_by_method": summary.groupby("method").failures.sum().to_dict(),
        "maximum_post_repair_violation": float(numeric.post_repair_violation.max()),
        "maximum_radius_recomputation_error": float(numeric.radius_error.max()),
        "maximum_face_reference_slack": float(numeric[numeric.method.str.startswith("FACE")].reference_slack.max()),
        "all_conic_statuses_optimal": bool(numeric.optimal.all()),
    }
    (RESULTS / "audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))
    print(representative.round(6).to_string())


if __name__ == "__main__":
    main()
