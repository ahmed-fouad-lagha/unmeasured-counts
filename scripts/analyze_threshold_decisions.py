"""Read saved intervals only; never simulate, refit, or write into manuscript/."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from private_structural_identification.decisions import (
    binomial_interval,
    certify_thresholds,
    decision_outcomes,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "results/noise_aware_certification"
DEFAULT_OUTPUT = ROOT / "results/threshold_decisions"
KEYS = ["dataset", "target", "n", "epsilon"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(input_dir: Path, output_dir: Path):
    input_dir, output_dir = input_dir.resolve(), output_dir.resolve()
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("Analysis output must be separate from source artifacts.")
    if (ROOT / "manuscript").resolve() in (output_dir, *output_dir.parents):
        raise ValueError("Never write analysis outputs into manuscript/.")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {output_dir}")
    manifest = json.loads((input_dir / "manifest.json").read_text())
    config = json.loads((input_dir / "config.json").read_text())
    if not manifest["completed"] or not config["common_release"]:
        raise ValueError("Requires the completed identical-release study.")
    source_commit = config.get("source_commit")
    for name, expected in config["source_sha256"].items():
        current = digest(ROOT / name)
        if current == expected:
            continue
        if source_commit:
            historical = subprocess.run(
                ["git", "show", f"{source_commit}:{name}"],
                cwd=ROOT,
                check=False,
                capture_output=True,
            )
            if historical.returncode == 0 and hashlib.sha256(historical.stdout).hexdigest() == expected:
                continue
        raise ValueError(f"Study implementation changed: {name}")
    sources = [input_dir / name for name in ("summary.csv", "config.json", "manifest.json")]
    sources += sorted((input_dir / "trials").glob("*.csv.gz"))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in sources}
    summary = pd.read_csv(input_dir / "summary.csv")
    methods, total = config["methods"], config["replicates"]
    groups = list(summary.groupby(KEYS, sort=True))
    if len(groups) != 54 or len(sources) != 57 or total != 500:
        raise ValueError("Expected the complete 54-condition, 500-replicate study.")
    integer_grid = np.arange(1, 100)
    thresholds = integer_grid / 100
    ci_low, ci_up = binomial_interval(np.arange(total + 1), total)
    rows, pairs = [], []
    releases, failures, roundoff_hulls = 0, 0, 0
    max_roundoff_crossing = 0.
    for values, condition_rows in groups:
        condition = dict(zip(KEYS, values))
        if len(condition_rows) != len(methods) or set(condition_rows.method) != set(methods):
            raise ValueError("Missing or duplicated condition/method rows.")
        filename = (f'{condition["dataset"]}-{condition["target"]}-'
                    f'{condition["n"]}-{condition["epsilon"]:g}.csv.gz')
        trials = pd.read_csv(input_dir / "trials" / filename)
        if len(trials) != total or trials.replicate.tolist() != list(range(total)):
            raise ValueError("Unexpected replicate count or ordering.")
        truth, id_low, id_up = trials[["truth", "identified_lower", "identified_upper"]].iloc[0]
        metadata = trials[["truth", "identified_lower", "identified_upper"]].to_numpy()
        if (not np.isfinite(metadata).all() or not np.allclose(metadata, metadata[0],
                atol=1e-12, rtol=0) or id_low < -1e-12 or id_up > 1 + 1e-12
                or id_low > truth + 1e-12 or truth > id_up + 1e-12):
            raise ValueError("Invalid constant population metadata.")
        if id_low - id_up > 1e-12:
            raise ValueError("Substantially crossed population identified endpoints.")
        if id_low > id_up:
            roundoff_hulls += 1
            max_roundoff_crossing = max(max_roundoff_crossing, float(id_low - id_up))
        # Outward numerical hull for a diagnostic only; saved artifacts stay unchanged.
        diag_low, diag_up = min(id_low, id_up), max(id_low, id_up)
        exact_decision = certify_thresholds([diag_low], [diag_up], thresholds)[0]
        exact_labels = np.array(["unresolved", "no", "yes"])[exact_decision + 1]
        outcomes = {}
        for method in methods:
            low, up = (trials[f"{method}:{key}"].to_numpy() for key in ("lower", "upper"))
            flags = trials[f"{method}:failed"].to_numpy()
            if np.any(low < -1e-9) or np.any(up > 1 + 1e-9):
                raise ValueError("Unexpected endpoint support.")
            decisions = certify_thresholds(low, up, thresholds, flags)
            out = decision_outcomes(decisions, truth, thresholds)
            if not np.all(sum(mask.astype(int) for mask in out.values()) == 1):
                raise AssertionError("Outcome categories do not partition releases.")
            saved = condition_rows[condition_rows.method == method].iloc[0]
            point = np.mean((low <= truth + 1e-9) & (up >= truth - 1e-9) & ~flags)
            whole = np.mean((low <= id_low + 1e-9) & (up >= id_up - 1e-9) & ~flags)
            if (abs(np.mean(up - low) - saved.mean_width) > 1e-10
                    or abs(point - saved.point_coverage) > 1e-12
                    or abs(whole - saved.identified_set_coverage) > 1e-12
                    or flags.sum() != saved.failures):
                raise AssertionError("Saved summary and trial artifacts disagree.")
            contains = (low <= diag_low) & (up >= diag_up) & ~flags
            claimed = decisions[contains] != -1
            if np.any(claimed & (decisions[contains] != exact_decision)):
                raise AssertionError("Identified-set containing certificate made an incompatible decision.")
            counts = {key: mask.sum(axis=0) for key, mask in out.items()}
            outcomes[method] = out
            failures += int(flags.sum())
            for j, key in enumerate(integer_grid):
                resolved = int(counts["correct"][j] + counts["incorrect"][j])
                row = {**condition, "method": method, "threshold_percent": int(key),
                       "threshold": thresholds[j], "replicates": total, "truth": truth,
                       "identified_lower": id_low, "identified_upper": id_up,
                       "exact_workload_decision": exact_labels[j], "failures": int(flags.sum()),
                       "conditional_error_rate": counts["incorrect"][j] / resolved if resolved else np.nan}
                for outcome, count in counts.items():
                    count = int(count[j])
                    row.update({f"{outcome}_count": count, f"{outcome}_rate": count / total,
                                f"{outcome}_ci_lower": ci_low[count],
                                f"{outcome}_ci_upper": ci_up[count]})
                rows.append(row)
        box = outcomes["BOX"]["correct"]
        for method in methods[1:]:
            correct = outcomes[method]["correct"]
            for j, key in enumerate(integer_grid):
                only_method = int(np.sum(correct[:, j] & ~box[:, j]))
                only_box = int(np.sum(box[:, j] & ~correct[:, j]))
                pairs.append({**condition, "method": method, "comparator": "BOX",
                              "threshold_percent": int(key), "threshold": thresholds[j],
                              "replicates": total, "method_only_correct": only_method,
                              "box_only_correct": only_box,
                              "both_correct": int(np.sum(box[:, j] & correct[:, j])),
                              "neither_correct": int(np.sum(~box[:, j] & ~correct[:, j])),
                              "correct_rate_difference": (only_method - only_box) / total})
        releases += total
    # Verify that analysis has not altered any source artifact.
    if any(digest(ROOT / name) != expected for name, expected in hashes.items()):
        raise AssertionError("Source artifact changed during analysis.")
    result, paired = pd.DataFrame(rows), pd.DataFrame(pairs)
    output_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_dir / "rates.csv", index=False)
    paired.to_csv(output_dir / "paired_correct_decisions.csv", index=False)
    selected = result[(result.target == "Credit-T2") & (result.n == 2000)
                      & (result.epsilon == 1.) & result.threshold_percent.isin([5, 10, 20])]
    selected.to_csv(output_dir / "credit_worked_example.csv", index=False)
    analysis_files = [
        "scripts/analyze_threshold_decisions.py",
        "src/private_structural_identification/decisions.py",
    ]
    if (ROOT / "reports/threshold_decision_protocol.md").exists():
        analysis_files.append("reports/threshold_decision_protocol.md")
    record = {"completed": True, "analysis_type": "exploratory secondary analysis",
              "conditions": len(groups), "saved_releases": releases,
              "threshold_integer_keys": integer_grid.tolist(), "methods": methods,
              "rate_rows": len(result), "source_artifact_sha256": hashes,
              "analysis_sha256": {name: digest(ROOT / name) for name in analysis_files},
              "pointwise_interval": "two-sided Clopper-Pearson 95%, denominator 500",
              "total_method_failures": failures,
              "diagnostic_roundoff_hulls": roundoff_hulls,
              "maximum_identified_endpoint_crossing": max_roundoff_crossing,
              "max_incorrect_rate": float(result.incorrect_rate.max()),
              "no_simulation_or_refitting": True, "source_hashes_unchanged": True}
    (output_dir / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")
    print(selected[["threshold", "method", "correct_count", "incorrect_count", "unresolved_count"]]
          .to_string(index=False))
    print(f"Completed {len(result)} rate rows from {releases} saved releases; "
          f"maximum per-threshold wrong-decision rate {result.incorrect_rate.max():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    run(DEFAULT_INPUT, arguments.output_dir)
