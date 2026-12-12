"""Check of face identification (theory draft 2) on nltcs, MST workload.

For each target, the oracle FACE direction (reference = population) is compared with
FACE directions from (a) a public sample of m records and (b) a Private-PGM fit to
a private pilot release of m records (Gaussian, epsilon = 1). A direction is on the
right face when its value at the true marginals equals the identified endpoint,
gap = lambda^T b0 + nu - U(b0) ~ 0 (upper) and likewise for the lower endpoint.
Selection is Gaussian, privacy-only, so the chosen direction is unique and does not
depend on the noise scale.

Records per draw: target, source, m, distance ||b_ref - b0||_2, gaps, lengths.
Usage: PYTHONPATH=src:experiments python theory/check_face_identification.py OUT.csv [DATASET]
"""
from __future__ import annotations

import os
import sys
import warnings
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from private_structural_identification.benchmarks import (
    draw_targets,
    load_population,
    workload_scopes,
)
from private_structural_identification.factored import (
    FactoredWorkload,
    factored_noise_aware_directions,
    prune_scopes,
)
from private_structural_identification.gaussian import GaussianPrivacyAccounting
from private_structural_identification.pilot import measurement_stddev, reference_from_release
from private_structural_identification.sampling import JointSamplingPrivacyBudget

SIZES = (100, 300, 1000, 3000, 10000)
PILOT_SIZES = (300, 1000, 3000)
DRAWS = int(os.environ.get("FACE_DRAWS", "20"))
EPSILON = 1.0
GAP_TOL = 1e-6
BUDGET = JointSamplingPrivacyBudget.finite_population(0.05)


def face(model, reference):
    pair = factored_noise_aware_directions(model, 10**9, 0.01, reference, budget=BUDGET,
                                           noise="gaussian", allow_inaccurate=True).dual_pair
    return pair


def run(task):
    warnings.filterwarnings("ignore")
    dataset, kind, index = task
    pop = load_population(dataset)
    cards = pop.cardinalities
    scopes = workload_scopes(pop, "mst")
    target = draw_targets(pop, scopes, kind, 5, "mst")[index]
    kept = [scopes[i] for i in prune_scopes(scopes, target.scope)]
    model = FactoredWorkload(cards, kept, target.scope, target.table(cards))
    truth = model.clique_marginals_of_records(pop.records)
    b0 = model.workload(truth)
    low0, up0 = model.identified_interval(b0)
    oracle = face(model, truth)
    base = {"dataset": dataset, "kind": kind, "target": target.label, "kept_scopes": len(kept),
            "released_cells": model.k, "A_ID": up0 - low0,
            "kappa_up": float(np.linalg.norm(oracle.lambda_upper)),
            "kappa_low": float(np.linalg.norm(oracle.mu_lower))}
    rows = []
    rng = np.random.default_rng(zlib.crc32(f"{dataset}-{kind}-{index}".encode()))
    for source, sizes in (("public", SIZES), ("pilot", PILOT_SIZES)):
        for m in sizes:
            for draw in range(DRAWS):
                records = pop.records[rng.integers(pop.size, size=m)]
                if source == "public":
                    reference = model.clique_marginals_of_records(records)
                else:
                    s = GaussianPrivacyAccounting(EPSILON ** 2 / 2, m, len(scopes)).scale
                    release = model.workload(model.clique_marginals_of_records(records)) + \
                        rng.normal(0, s, model.k)
                    reference = reference_from_release(model, release, measurement_stddev(s, "gaussian"))
                pair = face(model, reference)
                gap_up = float(pair.lambda_upper @ b0 + pair.nu_upper - up0)
                gap_low = float(low0 - (pair.mu_lower @ b0 + pair.eta_lower))
                rows.append({**base, "source": source, "m": m, "draw": draw,
                             "distance": float(np.linalg.norm(model.workload(reference) - b0)),
                             "gap_up": gap_up, "gap_low": gap_low,
                             "len_up": float(np.linalg.norm(pair.lambda_upper)),
                             "len_low": float(np.linalg.norm(pair.mu_lower))})
    return rows


def main():
    out = sys.argv[1]
    dataset = sys.argv[2] if len(sys.argv) > 2 else "nltcs"
    tasks = [(dataset, kind, i) for kind in ("unreleased-2way", "unreleased-3way") for i in range(5)]
    with ProcessPoolExecutor(10) as pool:
        frames = [pd.DataFrame(r) for r in pool.map(run, tasks)]
    data = pd.concat(frames, ignore_index=True)
    data["right_face"] = (data.gap_up.abs() < GAP_TOL) & (data.gap_low.abs() < GAP_TOL)
    data.to_csv(out, index=False)
    print(data.groupby(["source", "m"]).agg(right_face=("right_face", "mean"),
                                            distance=("distance", "median")).round(3).to_string())


if __name__ == "__main__":
    main()
