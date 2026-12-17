"""NAPSU-MQ intervals for the coverage study's targets (runs in .venv-napsu; see
requirements-napsu.txt).

NAPSU-MQ (Raisa et al., AISTATS 2023; twinify 2.0.0) measures marginal queries with the
Gaussian mechanism, samples the posterior of a maximum-entropy model, and forms intervals
by Rubin's rules over synthetic datasets. For a cell proportion the per-dataset estimate
is q = p_hat with variance u = p_hat (1 - p_hat) / n.

Same privacy as the MST runs. Both methods get the zCDP budget rho of (epsilon, delta)
(Canonne-Kamath-Steinke conversion, releases.cdp_rho), split as MST splits it:
- selection (twinify's MST_selection) spends 2 rho_s / 3, where rho_s is twinify's own
  conversion of the (epsilon, delta) it is given; we pass the epsilon whose conversion is rho;
- measurement gets rho / 3. Under add/remove neighbours the q measured marginals have L2
  sensitivity sqrt(q), so the noise is sqrt(q) sqrt(3 / (2 rho)), MST's second log. twinify
  calibrates noise from (epsilon, delta) with sensitivity sqrt(2 q) (substitution
  neighbours), so we pass the epsilon that yields that noise. Its likelihood uses this noise.
Inference is the package's plain MCMC (4 chains, 800 warm-up, 2000 draws): its Laplace
approximation does not converge on nltcs. R-hat and bulk ESS are recorded per release.
With --include-targets, each target's own marginal is added to the measured queries (same
rho / 3, so more noise per query): this separates misspecification from missing measurements.
With --workload DIR (from experiments/same_marginals.py), the queries are fixed to
DIR/workload.json instead of selected, measured with the same rho / 3; with --records PATH
the records are replaced by another dataset over the same domain (e.g. DIR/records.csv).

Usage: .venv-napsu/bin/python experiments/napsu_mq.py OUT.csv DATASET EPSILON FIRST_SEED NUM_SEEDS
       [--include-targets] [--workload DIR] [--records PATH]
Releases already in OUT.csv are skipped, so an interrupted run resumes.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from private_structural_identification import datasets  # needs numpy and pandas only
from private_structural_identification.releases import cdp_rho

DELTA, NUM_DATASETS = 1e-9, 100


def selection_epsilon(rho: float, delta: float) -> float:
    """Inverse of twinify's eps_delta_budget_to_rho_budget."""
    beta = np.sqrt(-np.log(delta))
    return float((np.sqrt(rho) + beta) ** 2 - beta ** 2)


def measurement_epsilon(rho: float, delta: float, num_queries: int) -> float:
    """The epsilon for which twinify's sigma(epsilon, delta, sqrt(2q)) is sqrt(q) sqrt(3/(2 rho))."""
    from scipy.optimize import brentq
    from twinify.napsu_mq import privacy_accounting

    sens_per_sigma = np.sqrt(2 * num_queries) / (np.sqrt(num_queries) * np.sqrt(3 / (2 * rho)))
    return float(brentq(lambda e: privacy_accounting.delta(e, sens_per_sigma) - delta, 1e-12, 30.0))


def diagnostics(posterior: np.ndarray, chains: int = 4) -> tuple[float, float]:
    import arviz as az

    draws = az.convert_to_dataset({"lambdas": posterior.reshape(chains, -1, posterior.shape[1])})
    return float(az.rhat(draws)["lambdas"].max()), float(az.ess(draws)["lambdas"].min())


def one_release(data, targets, rho, seed, include_targets, fixed_queries=None):
    import d3p.random
    import jax
    from twinify.mst import MST_selection
    from twinify.napsu_mq import NapsuMQModel
    from twinify.napsu_mq.private_pgm.dataset import Dataset
    from twinify.napsu_mq.private_pgm.domain import Domain
    from twinify.napsu_mq.rubins_rules import conf_int

    n, names = data.size, [f"x{i}" for i in range(len(data.cardinalities))]
    frame = pd.DataFrame(data.records, columns=names).astype("category")
    np.random.seed(seed)  # twinify's selection draws from numpy's global generator
    started = time.perf_counter()
    domain = Domain(names, list(data.cardinalities))
    if fixed_queries is None:
        queries = [tuple(q) for q in MST_selection(Dataset(pd.DataFrame(data.records, columns=names), domain),
                                                   selection_epsilon(rho, DELTA), DELTA)]
    else:
        queries = [tuple(names[v] for v in q) for q in fixed_queries]
    if include_targets:
        covered = [set(q) for q in queries]
        for scope, _ in targets:
            named = {names[a] for a in scope}
            if not any(named <= c for c in covered):
                queries.append(tuple(names[a] for a in scope))
                covered.append(named)
    fit_rng, gen_rng = d3p.random.split(d3p.random.PRNGKey(seed), 2)
    model = NapsuMQModel(column_feature_set=[], use_laplace_approximation=False)
    result = model.fit(frame, fit_rng, measurement_epsilon(rho, DELTA, len(queries)), DELTA,
                       query_sets=queries)
    rhat, ess = diagnostics(np.asarray(result.posterior_values))
    fit_seconds = time.perf_counter() - started
    synthetic = [s.astype(int).to_numpy() for s in result.generate(
        gen_rng, num_parameter_samples=NUM_DATASETS, num_data_per_parameter_sample=n, single_dataframe=False)]
    measured_sets = [{names.index(c) for c in q} for q in queries]
    rows = []
    for index, (scope, cell) in enumerate(targets):
        q = np.array([np.mean(np.all(s[:, list(scope)] == np.asarray(cell), axis=1)) for s in synthetic])
        low, high = conf_int(q, q * (1 - q) / n, 0.95)
        rows.append({"dataset": data.name, "seed": seed, "target": index, "scope": scope, "cell": cell,
                     "truth": data.count(scope, cell), "low": n * low, "high": n * high,
                     "measured": any(set(scope) <= m for m in measured_sets),
                     "include_targets": include_targets, "queries": len(queries),
                     "rhat_max": rhat, "ess_min": ess, "fit_seconds": fit_seconds,
                     "total_seconds": time.perf_counter() - started})
    jax.clear_caches()
    return rows


def main():
    warnings.filterwarnings("ignore")
    out, dataset, epsilon = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3])
    first, count = int(sys.argv[4]), int(sys.argv[5])
    options = sys.argv[6:]
    include = "--include-targets" in options
    value = {k: options[i + 1] for i, k in enumerate(options[:-1]) if k in ("--workload", "--records")}
    data = datasets.load(dataset)
    targets = datasets.targets(data)  # fixed by the original data, so both datasets share them
    fixed = None
    if "--workload" in value:
        fixed = json.loads((Path(value["--workload"]) / "workload.json").read_text())["queries"]
    if "--records" in value:
        records = np.loadtxt(value["--records"], delimiter=",", dtype=np.int64)
        data = datasets.Dataset(Path(value["--records"]).stem, data.cardinalities, records)
    rho = cdp_rho(epsilon, DELTA)
    done = set(pd.read_csv(out)["seed"]) if out.exists() else set()
    for seed in range(first, first + count):
        if seed in done:
            continue
        rows = one_release(data, targets, rho, seed, include, fixed)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"done seed {seed} ({rows[0]['total_seconds']:.0f}s, rhat {rows[0]['rhat_max']:.3f})", flush=True)


if __name__ == "__main__":
    main()
