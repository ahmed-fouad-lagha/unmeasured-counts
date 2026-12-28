"""Trial of the latent class model of Nixon, Barrientos, Reiter and Slavkovic (2022) on NLTCS.

Their model gives posterior intervals for any count of the confidential table, also for counts that
no released table measures. This trial asks whether its posterior can be sampled well enough on
MST's 15 pair tables to study such intervals. It could not: the chains disagree on unmeasured
counts, so the paper reports no comparison and draws no conclusion about the model.

The model: records fall into CLASSES classes with weights pi ~ Dirichlet(1 / CLASSES), and in class g
attribute j is 1 with probability psi_gj ~ Beta(1/2, 1/2), independently. Each released count is binomial
given its cell probability, plus two-sided geometric noise at epsilon = 1 split over the tables. We
sample it with NUTS in numpyro, not with the authors' code: the counts are treated as continuous (a
normal approximation of the binomial and Laplace noise), with 8 chains of 1,500 warm-up steps and 1,000 samples.

``tables`` writes the trees of the first MST releases of coverage.py on NLTCS with their exact pair
tables, and the first ten targets. ``fit`` adds the noise, samples the posterior and writes for every target
its 95% interval over all chains, the split R-hat, and how many of the 8 single-chain intervals
contain the true count. ``fit`` needs numpyro, so it runs in the environment of napsu_mq.py.

Usage: PYTHONPATH=src python experiments/latent_class.py tables TABLES.json RUNS
       .venv-napsu/bin/python experiments/latent_class.py fit OUT.csv TABLES.json CLASSES RUN [RUN ...]
       python experiments/latent_class.py summary OUT.csv [OUT.csv ...]
"""
from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

EPSILON, DELTA, CHAINS, WARMUP, SAMPLES = 1.0, 1e-9, 8, 1500, 1000


def write_tables(out: Path, runs: int) -> None:
    from unmeasured_counts import datasets
    from unmeasured_counts.releases import run_mst

    data = datasets.load("nltcs")
    releases = []
    for run in range(runs):
        rng = np.random.default_rng(zlib.crc32(f"mst-coverage-nltcs-{EPSILON}-{run}".encode()))
        edges = run_mst(data.records, data.cardinalities, EPSILON, DELTA, rng).edges
        releases.append({"edges": [list(map(int, edge)) for edge in edges], "tables": [
            np.bincount(2 * data.records[:, a] + data.records[:, b], minlength=4).tolist() for a, b in edges]})
    targets = [{"scope": scope, "cell": cell, "truth": data.count(scope, cell)}
               for scope, cell in datasets.targets(data, 10)]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n": data.size, "targets": targets, "releases": releases}))


def fit(content: dict, classes: int, run: int) -> list[dict]:
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.diagnostics import split_gelman_rubin
    from numpyro.infer import MCMC, NUTS
    jax.config.update("jax_enable_x64", True)

    n, release = content["n"], content["releases"][run]
    a, b = np.array(release["edges"]).T
    tables = np.array(release["tables"], dtype=float)
    attributes = 1 + max(a.max(), b.max())
    rate = EPSILON / (2 * len(tables))  # one record replaced by another changes two cells of a table
    rng = np.random.default_rng([7, run])
    success = 1 - np.exp(-rate)
    noisy = tables + (rng.geometric(success, tables.shape) - rng.geometric(success, tables.shape))

    def model():
        pi = numpyro.sample("pi", dist.Dirichlet(jnp.ones(classes) / classes))
        psi = numpyro.sample("psi", dist.Beta(0.5, 0.5).expand([classes, attributes]).to_event(2))
        first = jnp.stack([1 - psi[:, a], psi[:, a]])
        second = jnp.stack([1 - psi[:, b], psi[:, b]])
        p = jnp.einsum("g,ige,jge->eij", pi, first, second).reshape(-1, 4)
        z = numpyro.sample("z", dist.Normal(0, 1).expand(p.shape).to_event(2))
        counts = n * p + jnp.sqrt(n * p * (1 - p) + 1e-6) * z
        numpyro.sample("noisy", dist.Laplace(counts, 1 / rate).to_event(2), obs=noisy)

    sampler = MCMC(NUTS(model, target_accept_prob=0.9, max_tree_depth=9), num_warmup=WARMUP,
                   num_samples=SAMPLES, num_chains=CHAINS, chain_method="vectorized", progress_bar=False)
    sampler.run(jax.random.PRNGKey(run))
    samples = sampler.get_samples(group_by_chain=True)
    pi, psi = np.array(samples["pi"]), np.array(samples["psi"])
    rows = []
    for index, target in enumerate(content["targets"]):
        share = pi.copy()
        for v, value in zip(target["scope"], target["cell"]):
            share = share * (psi[..., v] if value else 1 - psi[..., v])
        count, truth = n * share.sum(axis=-1), target["truth"]
        low, high = np.quantile(count, [0.025, 0.975])
        chain_low, chain_high = np.quantile(count, [0.025, 0.975], axis=1)
        rows.append({"classes": classes, "run": run, "target": index,
                     "measured": any(set(target["scope"]) <= set(edge) for edge in release["edges"]),
                     "truth": truth, "low": low, "high": high, "r_hat": float(split_gelman_rubin(count)),
                     "chains_covering": int(((chain_low <= truth) & (truth <= chain_high)).sum())})
    return rows


def main() -> None:
    task, path = sys.argv[1], Path(sys.argv[2])
    if task == "tables":
        write_tables(path, int(sys.argv[3]))
    elif task == "fit":
        content = json.loads(Path(sys.argv[3]).read_text())
        rows = [row for run in sys.argv[5:] for row in fit(content, int(sys.argv[4]), int(run))]
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
    elif task == "summary":
        data = pd.concat([pd.read_csv(p) for p in sys.argv[2:]])
        data["covered"] = (data["low"] <= data["truth"]) & (data["truth"] <= data["high"])
        data["chain_share"] = data["chains_covering"] / CHAINS
        print(data.groupby("measured").agg(
            cases=("run", "size"), r_hat_median=("r_hat", "median"), r_hat_max=("r_hat", "max"),
            covered=("covered", "sum"), chain_share=("chain_share", "mean")).round(3).to_string())
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
