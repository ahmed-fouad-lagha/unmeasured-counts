"""Coverage of NAPSU-MQ intervals for count targets (runs in .venv-napsu, not the project venv).

NAPSU-MQ (Räisä et al., AISTATS 2023; twinify 2.0.0) measures marginal queries with
the Gaussian mechanism, samples the posterior of a maximum-entropy model, and forms
intervals by Rubin's rules over synthetic datasets. For a cell proportion the
per-dataset estimate is q = p_hat with variance u = p_hat (1 - p_hat) / n.

Same privacy as our MST runs. Both methods get one zCDP budget rho (computed by the
caller with the Canonne-Kamath-Steinke conversion of (epsilon, delta)), split as MST
splits it:
- selection: twinify's MST_selection spends 2 rho_s / 3 (1-way log and exponential
  mechanism), where rho_s is its own conversion of the (epsilon, delta) it is given.
  We pass the epsilon whose conversion is rho, so selection costs 2 rho / 3.
- measurement: rho / 3. Under add/remove neighbours the q selected 2-way marginals have
  L2 sensitivity sqrt(q), so the noise is sigma = sqrt(q) sqrt(3 / (2 rho)), the noise
  of MST's second log. twinify calibrates sigma from (epsilon, delta) with sensitivity
  sqrt(2 q) (substitution neighbours), so we pass the epsilon that yields this sigma.
  twinify's likelihood uses that sigma, so its posterior is unaffected by the choice.
Inference is the package's plain MCMC (4 chains, 800 warm-up, 2000 draws): its Laplace
approximation does not converge on nltcs. R-hat and bulk ESS of the model parameters
are recorded per release.

Input .npz: records (n x d int), scopes, cells (object arrays), rho, delta, num_datasets,
and optionally include_targets: if true, every target scope not already covered by the
selected tree is added to the measured queries (the measurement still costs rho / 3, so
each query gets more noise). This separates misspecification from missing measurements.
Usage: .venv-napsu/bin/python theory/napsu_intervals.py IN.npz OUT.csv FIRST_SEED NUM_SEEDS
Releases already in OUT.csv are skipped, so an interrupted run resumes.
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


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

    draws = posterior.reshape(chains, -1, posterior.shape[1])
    data = az.convert_to_dataset({"lambdas": draws})
    return float(az.rhat(data)["lambdas"].max()), float(az.ess(data)["lambdas"].min())


def one_release(frame, records, scopes, cells, rho, delta, num_datasets, seed, include_targets=False):
    import d3p.random
    import jax
    from twinify.mst import MST_selection
    from twinify.napsu_mq import NapsuMQModel
    from twinify.napsu_mq.private_pgm.dataset import Dataset
    from twinify.napsu_mq.private_pgm.domain import Domain
    from twinify.napsu_mq.rubins_rules import conf_int

    n = len(records)
    np.random.seed(seed)  # twinify's selection draws from numpy's global generator
    started = time.perf_counter()
    names = list(frame.columns)
    domain = Domain(names, [int(records[:, i].max()) + 1 for i in range(len(names))])
    queries = MST_selection(Dataset(pd.DataFrame(records, columns=names), domain),
                            selection_epsilon(rho, delta), delta)
    queries = [tuple(q) for q in queries]
    if include_targets:  # measure each target's own marginal too, within the same rho / 3
        covered = [set(q) for q in queries]
        for scope in scopes:
            names_s = {names[a] for a in scope}
            if not any(names_s <= c for c in covered):
                queries.append(tuple(names[a] for a in scope))
                covered.append(names_s)
    eps_m = measurement_epsilon(rho, delta, len(queries))
    fit_rng, gen_rng = d3p.random.split(d3p.random.PRNGKey(seed), 2)
    model = NapsuMQModel(column_feature_set=[], use_laplace_approximation=False)
    result = model.fit(frame, fit_rng, eps_m, delta, query_sets=queries)
    rhat, ess = diagnostics(np.asarray(result.posterior_values))
    fit_seconds = time.perf_counter() - started
    synthetic = result.generate(gen_rng, num_parameter_samples=num_datasets,
                                num_data_per_parameter_sample=n, single_dataframe=False)
    synthetic = [s.astype(int).to_numpy() for s in synthetic]
    edges = [tuple(sorted(names.index(c) for c in q)) for q in queries]
    rows = []
    for scope, cell in zip(scopes, cells):
        q = np.array([np.mean(np.all(s[:, list(scope)] == np.asarray(cell), axis=1)) for s in synthetic])
        low, high = conf_int(q, q * (1 - q) / n, 0.95)
        truth = int(np.sum(np.all(records[:, list(scope)] == np.asarray(cell), axis=1)))
        rows.append({"seed": seed, "scope": tuple(int(a) for a in scope),
                     "cell": tuple(int(v) for v in cell), "truth": truth,
                     "low": n * low, "high": n * high,
                     "measured": any(set(scope) <= set(e) for e in edges),
                     "rhat_max": rhat, "ess_min": ess, "fit_seconds": fit_seconds,
                     "total_seconds": time.perf_counter() - started, "edges": edges})
    jax.clear_caches()
    return rows


def main():
    warnings.filterwarnings("ignore")
    data = np.load(sys.argv[1], allow_pickle=True)
    out = Path(sys.argv[2])
    first, count = int(sys.argv[3]), int(sys.argv[4])
    records = data["records"]
    names = [f"x{i}" for i in range(records.shape[1])]
    frame = pd.DataFrame(records, columns=names).astype("category")
    done = set(pd.read_csv(out)["seed"]) if out.exists() else set()
    for seed in range(first, first + count):
        if seed in done:
            continue
        include = bool(data["include_targets"]) if "include_targets" in data else False
        rows = one_release(frame, records, data["scopes"], data["cells"], float(data["rho"]),
                           float(data["delta"]), int(data["num_datasets"]), seed, include)
        pd.DataFrame(rows).to_csv(out, mode="a", header=not out.exists(), index=False)
        print(f"done seed {seed} ({rows[0]['total_seconds']:.0f}s, rhat {rows[0]['rhat_max']:.3f})",
              flush=True)


if __name__ == "__main__":
    main()
