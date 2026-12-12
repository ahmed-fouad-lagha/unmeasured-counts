"""Large benchmark: certifying releases of the marginal-release literature.

Each condition is (noise, dataset, workload, target, n, epsilon). The population
is the full dataset; records are drawn i.i.d. from it.

Release designs
- Pilot split (ours): a random 10% of the n records forms a pilot release and the
  rest a certification release, each at the full budget (parallel composition).
- Single release (baselines): all n records in one release at the same budget.
  The baselines see the same n records, with independent noise.

Methods
- PILOT: FACE directions at a Private-PGM fit to the pilot release, certified on
  the certification release (``pilot.pilot_certificate``).
- PUBLIC: FACE directions at the empirical marginals of a public sample of 1,000
  records drawn from the population independently of the private data, certified
  on the full single release.
- DATA-FREE: FACE-JOINT candidates from the uniform and ``--data-free-refs``
  Dirichlet product references, certified jointly on the full single release.
- PILOT+LOCAL, PILOT+DF+LOCAL: the pilot directions (alone, or jointly with the
  DATA-FREE candidates) at alpha/2, intersected with LOCAL-BOX-CP at alpha/2, all on
  the certification release (``pilot.combined_certificate``).
- BOX-CP, LOCAL-BOX-CP, CELL-CP (released cells only) on the single release.

Directions are learned once per pilot (``--pilots``); each pilot is followed by
``--releases-per-pilot`` certification releases. Coverage holds for every fixed
pilot, so this estimates it on pilots x releases certification releases.

Workloads are pruned of dangling leaves for each target (``factored.prune_scopes``),
which leaves the identified interval unchanged on tree workloads and can only
widen it otherwise; the noise scale always counts every released scope.
Conditions whose pruned clique tables exceed ``--max-cells`` are recorded as
skipped. Each condition is written to its own file, so the study can resume.
"""

from __future__ import annotations

import argparse
import json
import platform
import traceback
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from private_structural_identification.baselines import cell_interval
from private_structural_identification.benchmarks import (
    DATASETS,
    TARGET_KINDS,
    draw_targets,
    load_population,
    workload_scopes,
)
from private_structural_identification.factored import (
    FactoredWorkload,
    factored_candidate_directions,
    factored_intersected_endpoints,
    factored_noise_aware_directions,
    prune_scopes,
)
from private_structural_identification.gaussian import GaussianPrivacyAccounting
from private_structural_identification.pilot import (
    combined_certificate,
    measurement_stddev,
    pilot_split,
    reference_from_release,
)
from private_structural_identification.seeding import stable_seed

from study_tools import CONTAINMENT_TOLERANCE, source_commit

ROOT = Path(__file__).resolve().parents[1]
PILOT_FRACTION = 0.1
PUBLIC_SIZE = 1000
METHODS = ("PILOT", "PILOT+LOCAL", "PILOT+DF+LOCAL", "PUBLIC", "DATA-FREE", "BOX-CP",
           "LOCAL-BOX-CP", "CELL-CP")


def noise_scale(noise: str, num_scopes: int, n: int, epsilon: float) -> float:
    if noise == "laplace":
        return 2 * num_scopes / (n * epsilon)
    return GaussianPrivacyAccounting(epsilon ** 2 / 2, n, num_scopes).scale


def draw_noise(noise: str, rng: np.random.Generator, scale: float, size: int) -> np.ndarray:
    return rng.laplace(0.0, scale, size) if noise == "laplace" else rng.normal(0.0, scale, size)


def local_rows(model: FactoredWorkload, scopes: list, target_scope) -> np.ndarray:
    """Rows of the pruned model whose scope lies inside the target's variables."""
    variables = set(target_scope)
    rows = []
    for scope, start in zip(model.scopes, model.row_offsets):
        if set(scope) <= variables:
            size = int(np.prod([model.cardinalities[v] for v in scope]))
            rows.extend(range(start, start + size))
    return np.asarray(rows, dtype=np.int64)


def evaluate(task: dict) -> dict:
    warnings.filterwarnings("ignore")
    noise, dataset, workload = task["noise"], task["dataset"], task["workload"]
    kind, index, n, epsilon = task["kind"], task["index"], task["n"], task["epsilon"]
    args = task["args"]
    population = load_population(dataset)
    cards = population.cardinalities
    scopes = workload_scopes(population, workload)
    target = draw_targets(population, scopes, kind, args["targets"], workload)[index]
    kept = [scopes[i] for i in prune_scopes(scopes, target.scope)]
    model = FactoredWorkload(cards, kept, target.scope, target.table(cards))
    info = {**{k: task[k] for k in ("noise", "dataset", "workload", "kind", "index", "n",
                                     "epsilon")},
            "target": target.label, "released_scopes": len(scopes), "kept_scopes": len(kept),
            "clique_cells": model.N, "released_cells_kept": model.k}
    if model.N > args["max_cells"]:
        return {**info, "skipped": "clique tables exceed max_cells"}
    started = perf_counter()
    truth = model.clique_marginals_of_records(population.records)
    id_low, id_up = model.identified_interval(model.workload(truth))
    truth_value = model.target_value(truth)
    c_min, c_max = float(model.target_table.min()), float(model.target_table.max())
    total_cells = sum(int(np.prod([cards[v] for v in s])) for s in scopes)

    n_pilot, n_cert = pilot_split(n, PILOT_FRACTION)
    s_full = noise_scale(noise, len(scopes), n, epsilon)
    s_pilot = noise_scale(noise, len(scopes), n_pilot, epsilon)
    s_cert = noise_scale(noise, len(scopes), n_cert, epsilon)
    key = (noise, dataset, workload, target.label, n, epsilon)

    data_free = factored_candidate_directions(
        model, n, s_full, np.random.default_rng(stable_seed("large-data-free-v1", *key)),
        num_references=args["data_free_refs"], noise=noise, allow_inaccurate=True)
    cell = None
    if kind == "released-2way":
        position = kept.index(tuple(target.scope))
        cell = model.row_offsets[position] + int(np.ravel_multi_index(
            target.cell, tuple(cards[v] for v in target.scope)))
    local = local_rows(model, kept, target.scope)

    rows = []
    for pilot_index in range(args["pilots"]):
        rng = np.random.default_rng(stable_seed("large-pilot-v1", *key, pilot_index))
        pilot_records = population.records[rng.integers(population.size, size=n_pilot)]
        pilot_release = model.workload(model.clique_marginals_of_records(pilot_records)) + \
            draw_noise(noise, rng, s_pilot, model.k)
        reference = reference_from_release(model, pilot_release,
                                           measurement_stddev(s_pilot, noise))
        pilot_pairs = [factored_noise_aware_directions(
            model, n_cert, s_cert, reference, noise=noise, allow_inaccurate=True).dual_pair]
        public = population.records[np.random.default_rng(stable_seed(
            "large-public-v1", *key, pilot_index)).integers(population.size, size=PUBLIC_SIZE)]
        public_pairs = [factored_noise_aware_directions(
            model, n, s_full, model.clique_marginals_of_records(public), noise=noise,
            allow_inaccurate=True).dual_pair]
        for release_index in range(args["releases_per_pilot"]):
            rng = np.random.default_rng(stable_seed("large-release-v1", *key, pilot_index,
                                                    release_index))
            cert_records = population.records[rng.integers(population.size, size=n_cert)]
            cert_marginals = model.clique_marginals_of_records(cert_records)
            cert_release = model.workload(cert_marginals) + draw_noise(noise, rng, s_cert, model.k)
            # Single release of the same n records (pilot + certification), fresh noise.
            full_marginals = (n_pilot * model.clique_marginals_of_records(pilot_records)
                              + n_cert * cert_marginals) / n
            full_release = model.workload(full_marginals) + draw_noise(noise, rng, s_full, model.k)
            row = {"pilot": pilot_index, "release": release_index}
            for method, pairs, release, size, scale in (
                    ("PILOT", pilot_pairs, cert_release, n_cert, s_cert),
                    ("PUBLIC", public_pairs, full_release, n, s_full),
                    ("DATA-FREE", data_free, full_release, n, s_full)):
                low, high = factored_intersected_endpoints(model, pairs, release, size, scale,
                                                           noise=noise)
                row[f"{method}:lower"], row[f"{method}:upper"] = max(low, c_min), min(high, c_max)
            # Combined: the pilot directions (alone, or with the data-free candidates)
            # at alpha/2, intersected with LOCAL-BOX-CP at alpha/2, on the certification release.
            for method, pairs in (("PILOT+LOCAL", pilot_pairs),
                                  ("PILOT+DF+LOCAL", pilot_pairs + list(data_free))):
                low, high = combined_certificate(model, pairs, cert_release, n_cert, s_cert,
                                                 noise=noise)
                row[f"{method}:lower"], row[f"{method}:upper"] = max(low, c_min), min(high, c_max)
            # BOX-CP: Bonferroni over every released cell, LP over the kept scopes.
            lower, upper = _box_over_all_cells(full_release, n, s_full, total_cells, noise)
            low, high, failed = model.interval_over_box(lower, upper)
            row["BOX-CP:lower"], row["BOX-CP:upper"], row["BOX-CP:failed"] = low, high, failed
            # LOCAL-BOX-CP: Bonferroni over the local cells only, same LP restricted to them.
            lower, upper = _box_over_all_cells(full_release[local], n, s_full, local.size, noise)
            lo_full = np.full(model.k, -np.inf)
            up_full = np.full(model.k, np.inf)
            lo_full[local], up_full[local] = lower, upper
            low, high, failed = model.interval_over_box(np.maximum(lo_full, -1.0),
                                                        np.minimum(up_full, 2.0))
            row["LOCAL-BOX-CP:lower"], row["LOCAL-BOX-CP:upper"] = low, high
            row["LOCAL-BOX-CP:failed"] = failed
            if cell is not None:
                low, high = cell_interval(full_release[cell], n, s_full, noise=noise)
                row["CELL-CP:lower"], row["CELL-CP:upper"] = low, high
            rows.append(row)
    trials = pd.DataFrame(rows)
    summary = {**info, "identified_lower": id_low, "identified_upper": id_up,
               "truth": truth_value, "A_ID": id_up - id_low, "data_free_candidates": len(data_free),
               "releases": len(trials), "seconds": perf_counter() - started}
    for method in METHODS:
        if f"{method}:lower" not in trials:
            continue
        low, high = trials[f"{method}:lower"].values, trials[f"{method}:upper"].values
        failed = trials.get(f"{method}:failed", pd.Series(False, index=trials.index)).values
        width = high - low
        covered = ((low <= id_low + CONTAINMENT_TOLERANCE) & (high >= id_up - CONTAINMENT_TOLERANCE)
                   & ~failed.astype(bool))
        summary[f"{method}:mean_width"] = float(width.mean())
        summary[f"{method}:width_se"] = float(width.std(ddof=1) / np.sqrt(len(width)))
        summary[f"{method}:coverage"] = float(covered.mean())
    return {**summary, "trials": trials}


def _box_over_all_cells(release: np.ndarray, n: int, scale: float, cells: int,
                        noise: str) -> tuple[np.ndarray, np.ndarray]:
    """Clopper-Pearson box for the given rows with the Bonferroni split over ``cells``."""
    from private_structural_identification.sampling import (
        JointSamplingPrivacyBudget,
        _clopper_pearson_bounds,
        simultaneous_privacy_radius,
    )
    budget = JointSamplingPrivacyBudget.equal_split(0.05)
    r_priv = simultaneous_privacy_radius(scale, cells, budget.alpha_priv, noise)
    count_low = np.clip(np.floor(n * (release - r_priv)), 0, n).astype(np.int64)
    count_high = np.clip(np.ceil(n * (release + r_priv)), 0, n).astype(np.int64)
    lower, _ = _clopper_pearson_bounds(count_low, n, budget.alpha_samp / cells)
    _, upper = _clopper_pearson_bounds(count_high, n, budget.alpha_samp / cells)
    return lower, upper


def condition_name(task: dict) -> str:
    return (f"{task['noise']}-{task['dataset']}-{task['workload']}-{task['kind']}-"
            f"{task['index']:02d}-{task['n']}-{task['epsilon']:g}")


def main(args: argparse.Namespace) -> None:
    out = args.output_dir
    (out / "conditions").mkdir(parents=True, exist_ok=True)
    (out / "trials").mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items() if k not in ("output_dir", "workers")}
    config_path = out / "config.json"
    config = {**settings, "pilot_fraction": PILOT_FRACTION, "public_size": PUBLIC_SIZE,
              "containment_tolerance": CONTAINMENT_TOLERANCE, "python": platform.python_version(),
              "numpy": np.__version__, "source_commit": source_commit()}
    if config_path.exists():
        previous = json.loads(config_path.read_text())
        if {k: previous.get(k) for k in settings} != settings:
            raise RuntimeError("Settings differ from the run in this directory; use a new one.")
    else:
        config_path.write_text(json.dumps(config, indent=2, default=str) + "\n")

    tasks = []
    for noise in args.noises:
        for dataset in args.datasets:
            population = load_population(dataset)
            for n in args.sample_sizes:
                if n > population.size and not args.allow_oversampling:
                    continue
                for workload in args.workloads:
                    for kind in args.kinds:
                        for index in range(args.targets):
                            for epsilon in args.epsilons:
                                task = {"noise": noise, "dataset": dataset, "workload": workload,
                                        "kind": kind, "index": index, "n": n, "epsilon": epsilon}
                                if not (out / "conditions" / f"{condition_name(task)}.json").exists():
                                    tasks.append({**task, "args": settings})
    print(f"{len(tasks)} conditions to run", flush=True)
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(evaluate, task): task for task in tasks}
        for future in as_completed(futures):
            task = futures[future]
            name = condition_name(task)
            try:
                result = future.result()
            except Exception:  # noqa: BLE001  log any failure, keep the run going
                (out / "conditions" / f"{name}.error").write_text(traceback.format_exc())
                print(f"ERROR {name}", flush=True)
                continue
            trials = result.pop("trials", None)
            if trials is not None:
                trials.to_csv(out / "trials" / f"{name}.csv.gz", index=False,
                              compression={"method": "gzip", "mtime": 0})
            (out / "conditions" / f"{name}.json").write_text(json.dumps(result, default=float) + "\n")
            print(f"done {name} " + " ".join(f"{m}={result.get(f'{m}:mean_width', float('nan')):.3f}"
                                             for m in METHODS), flush=True)
    rows = [json.loads(p.read_text()) for p in sorted((out / "conditions").glob("*.json"))]
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/large_benchmark")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--noises", nargs="+", default=["laplace", "gaussian"])
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS))
    parser.add_argument("--workloads", nargs="+", default=["mst", "mst+3"])
    parser.add_argument("--kinds", nargs="+", default=list(TARGET_KINDS))
    parser.add_argument("--targets", type=int, default=10)
    parser.add_argument("--sample-sizes", type=int, nargs="+", default=[10000])
    parser.add_argument("--epsilons", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--pilots", type=int, default=10)
    parser.add_argument("--releases-per-pilot", type=int, default=50)
    parser.add_argument("--data-free-refs", type=int, default=10)
    parser.add_argument("--max-cells", type=int, default=60000)
    parser.add_argument("--allow-oversampling", action="store_true",
                        help="Allow n above the population size (i.i.d. draws repeat records).")
    main(parser.parse_args())
