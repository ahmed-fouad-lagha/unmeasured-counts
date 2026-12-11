"""Fair simple baselines against the target-aware certificate, on the saved releases.

For every condition of both release studies (Laplace and Gaussian, 54 each,
500 releases), regenerated from their seeds (each release must reproduce the
saved BOX interval):

- FACE-JOINT-EXACT: FACE-JOINT (the candidates of ``13_reference_adaptation``,
  regenerated from the same seeds) with ``bound="one_sided_exact"``: the certified
  exact Laplace tail (Gaussian tails are already exact) and the exact binomial
  sampling bound for two-valued directions;
- CELL-CP: for released-cell targets (T1), the exact interval from that cell alone;
- LOCAL-BOX-CP: BOX-CP restricted to the released scopes inside the target's
  variables;
- BOX-CP and FACE-JOINT-KL: read from the saved trials.

Coverage is containment of the identified interval with the solver slack of
``study_tools.CONTAINMENT_TOLERANCE``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy

from private_structural_identification.baselines import cell_interval, local_box_interval
from private_structural_identification.bounds import interval_structural_bounds
from private_structural_identification.factored import target_factor
from private_structural_identification.gaussian import GaussianPrivacyAccounting
from private_structural_identification.noise_aware import candidate_dual_directions
from private_structural_identification.real_data import (
    load_adult_benchmark,
    load_bank_benchmark,
    load_credit_benchmark,
)
from private_structural_identification.sampling import (
    box_confidence_region,
    sample_empirical_distribution,
)
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import intersected_endpoints

from study_tools import CONTAINMENT_TOLERANCE, clip, source_commit

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SIZES = (500, 2000, 10000)
EPSILONS = (0.25, 1.0, 4.0)
REPLICATES = 500
NUM_REFERENCES = 300
CONCENTRATION = 1.0
LOADERS = {"adult": load_adult_benchmark, "bank": load_bank_benchmark,
           "credit": load_credit_benchmark}
MECHANISMS = {
    "laplace": {"seed_namespace": "noise-aware-v1",
                "box_trials": ROOT / "results/noise_aware_certification/trials",
                "boxcp_trials": ROOT / "results/shared_release_extensions/trials",
                "union_trials": ROOT / "results/reference_adaptation/laplace/trials"},
    "gaussian": {"seed_namespace": "gaussian-release-v1",
                 "box_trials": ROOT / "results/gaussian_releases/trials",
                 "boxcp_trials": ROOT / "results/gaussian_releases/trials",
                 "union_trials": ROOT / "results/reference_adaptation/gaussian/trials"},
}
SOURCE_PATHS = (
    "experiments/19_fair_baselines.py",
    "experiments/study_tools.py",
    "src/private_structural_identification/baselines.py",
    "src/private_structural_identification/noise_aware.py",
    "src/private_structural_identification/target_aware.py",
)


def noise_scale(mechanism: str, num_scopes: int, n: int, epsilon: float) -> float:
    if mechanism == "laplace":
        return 2 * num_scopes / (n * epsilon)
    return GaussianPrivacyAccounting(epsilon ** 2 / 2, n, num_scopes).scale


def draw_noise(mechanism: str, rng: np.random.Generator, scale: float, k: int) -> np.ndarray:
    if mechanism == "laplace":
        return rng.laplace(0, scale, size=k)
    return rng.normal(0.0, scale, size=k)


def evaluate(task: tuple[str, str, str, int, float]) -> dict:
    mechanism, dataset, target, n, epsilon = task
    spec = MECHANISMS[mechanism]
    benchmark = LOADERS[dataset]()
    A, p, domain = benchmark.A_workload, benchmark.P_pop, benchmark.domain
    c, k = benchmark.target_vectors[target], A.shape[0]
    cards = domain.cardinalities
    scope, table = target_factor(c, cards)
    released = [j for j in range(k) if np.array_equal(A[j], c)]
    cell = released[0] if released else None
    c_min, c_max = float(c.min()), float(c.max())
    scale = noise_scale(mechanism, benchmark.num_scopes, n, epsilon)
    stem = f"{benchmark.name}-{target}-{n}-{epsilon:g}"
    saved_box = pd.read_csv(spec["box_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
    saved_cp = pd.read_csv(spec["boxcp_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
    saved_union = pd.read_csv(spec["union_trials"] / f"{stem}.csv.gz").iloc[:REPLICATES]
    bound = "one_sided_exact"

    started = perf_counter()
    candidates = candidate_dual_directions(
        A, c, n, scale, domain,
        np.random.default_rng(stable_seed("reference-candidates-v1", mechanism, benchmark.name,
                                          target, n, epsilon)),
        num_references=NUM_REFERENCES, concentration=CONCENTRATION, noise=mechanism)
    selection_seconds = perf_counter() - started

    rows = []
    for rep in range(REPLICATES):
        rng = np.random.default_rng(stable_seed(spec["seed_namespace"], benchmark.name, target,
                                                n, epsilon, rep))
        release = A @ sample_empirical_distribution(p, n, rng=rng) + draw_noise(
            mechanism, rng, scale, k)
        box = interval_structural_bounds(box_confidence_region(
            A, release, n, scale, domain=domain, noise=mechanism), c)
        saved = saved_box.iloc[rep]
        if (not box.success) != bool(saved["BOX:failed"]) or (
                box.success and (box.lower != saved["BOX:lower"] or box.upper != saved["BOX:upper"])):
            raise RuntimeError(f"{mechanism} {stem} replicate {rep}: release not reproduced.")
        lo, up, failed = clip(*intersected_endpoints(A, candidates, release, n, scale,
                                                     bound=bound, noise=mechanism), c_min, c_max)
        row = {"replicate": rep, "FACE-JOINT-EXACT:lower": lo, "FACE-JOINT-EXACT:upper": up,
               "FACE-JOINT-EXACT:failed": failed}
        lo, up, failed = local_box_interval(cards, benchmark.scopes, release, scope, table, n,
                                            scale, noise=mechanism)
        row.update({"LOCAL-BOX-CP:lower": lo, "LOCAL-BOX-CP:upper": up,
                    "LOCAL-BOX-CP:failed": failed})
        if cell is not None:
            lo, up = cell_interval(release[cell], n, scale, noise=mechanism)
            row.update({"CELL-CP:lower": lo, "CELL-CP:upper": up, "CELL-CP:failed": False})
        rows.append(row)
    trials = pd.DataFrame(rows)
    for method, source in (("BOX-CP", saved_cp), ("FACE-JOINT-KL", saved_union)):
        name = "FACE-UNION-KL" if method == "FACE-JOINT-KL" else method
        for part in ("lower", "upper", "failed"):
            trials[f"{method}:{part}"] = source[f"{name}:{part}"].values

    id_low, id_up = saved_box.identified_lower.values, saved_box.identified_upper.values
    summaries = []
    for method in ("FACE-JOINT-EXACT", "FACE-JOINT-KL", "BOX-CP", "LOCAL-BOX-CP", "CELL-CP"):
        if f"{method}:lower" not in trials:
            continue
        lower, upper = trials[f"{method}:lower"].values, trials[f"{method}:upper"].values
        failed = trials[f"{method}:failed"].values.astype(bool)
        width = upper - lower
        covered = ((lower <= id_low + CONTAINMENT_TOLERANCE) & (upper >= id_up - CONTAINMENT_TOLERANCE)
                   & ~failed)
        summaries.append({"mechanism": mechanism, "dataset": benchmark.name, "target": target,
                          "n": n, "epsilon": epsilon, "method": method,
                          "A_ID": float(id_up[0] - id_low[0]), "candidates": len(candidates),
                          "mean_width": float(width.mean()),
                          "width_se": float(width.std(ddof=1) / np.sqrt(len(width))),
                          "identified_set_coverage": float(covered.mean()),
                          "failures": int(failed.sum())})
    print(f"{mechanism} {stem}: " + ", ".join(f"{s['method']}={s['mean_width']:.4f}"
                                              for s in summaries), flush=True)
    return {"mechanism": mechanism, "stem": stem, "trials": trials, "summaries": summaries,
            "selection_seconds": selection_seconds}


def main(output_dir: Path, workers: int) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite a nonempty study directory: {output_dir}")
    started = perf_counter()
    tasks = [(mechanism, dataset, f"{dataset.capitalize()}-{t}", n, eps)
             for mechanism in MECHANISMS for dataset in LOADERS for t in ("T1", "T2")
             for n in SAMPLE_SIZES for eps in EPSILONS]
    config = {
        "replicates": REPLICATES, "num_references": NUM_REFERENCES,
        "concentration": CONCENTRATION, "alpha_samp": .025, "alpha_priv": .025,
        "local_scopes": "released scopes contained in the target's variables",
        "containment_tolerance": CONTAINMENT_TOLERANCE,
        "python": platform.python_version(), "numpy": np.__version__,
        "scipy": scipy.__version__, "source_commit": source_commit(),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
                          for name in SOURCE_PATHS},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    with ProcessPoolExecutor(workers) as pool:
        results = list(pool.map(evaluate, tasks))
    summaries = []
    for result in results:
        trials_dir = output_dir / result["mechanism"] / "trials"
        trials_dir.mkdir(parents=True, exist_ok=True)
        result["trials"].to_csv(trials_dir / f"{result['stem']}.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
        summaries.extend(dict(s, selection_seconds=result["selection_seconds"])
                         for s in result["summaries"])
    summary = pd.DataFrame(summaries)
    summary.to_csv(output_dir / "summary.csv", index=False)
    manifest = {
        "completed": True, "conditions": len(tasks), "releases_per_condition": REPLICATES,
        "minimum_identified_set_coverage": summary.groupby(["mechanism", "method"])
        .identified_set_coverage.min().unstack().to_dict(),
        "elapsed_seconds": perf_counter() - started, "source_commit": config["source_commit"],
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/fair_baselines")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    main(args.output_dir, args.workers)
