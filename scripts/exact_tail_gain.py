"""FACE-UNION-KL widths with the Chernoff vs certified-exact Laplace tail, on saved releases."""
import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd(); sys.path.insert(0, str(ROOT / "experiments"))
spec = importlib.util.spec_from_file_location("e13", ROOT / "experiments/13_reference_adaptation.py")
e13 = importlib.util.module_from_spec(spec); spec.loader.exec_module(e13)
from private_structural_identification.noise_aware import candidate_dual_directions
from private_structural_identification.sampling import sample_empirical_distribution
from private_structural_identification.seeding import stable_seed
from private_structural_identification.target_aware import intersected_endpoints

from study_tools import CONTAINMENT_TOLERANCE, clip

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 100
LOADERS = {"adult": e13.load_adult_benchmark, "bank": e13.load_bank_benchmark, "credit": e13.load_credit_benchmark}

def job(args):
    name, target, n, eps = args
    b = LOADERS[name](); A, p, domain = b.A_workload, b.P_pop, b.domain; c = b.target_vectors[target]
    k = A.shape[0]; scale = e13.noise_scale("laplace", b.num_scopes, n, eps)
    stem = f"{b.name}-{target}-{n}-{eps:g}"
    saved = pd.read_csv(e13.MECHANISMS["laplace"]["union_trials"] / f"{stem}.csv.gz")
    box = pd.read_csv(e13.MECHANISMS["laplace"]["box_trials"] / f"{stem}.csv.gz")
    cands = candidate_dual_directions(A, c, n, scale, domain, np.random.default_rng(stable_seed(
        "reference-candidates-v1", "laplace", b.name, target, n, eps)),
        num_references=e13.NUM_REFERENCES, concentration=e13.CONCENTRATION, noise="laplace")
    out = []
    for rep in range(REPS):
        rng = np.random.default_rng(stable_seed("noise-aware-v1", b.name, target, n, eps, rep))
        release = A @ sample_empirical_distribution(p, n, rng=rng) + e13.draw_noise("laplace", rng, scale, k)
        row = {}
        for bound in ("one_sided_kl", "one_sided_exact"):
            lo, up, failed = clip(*intersected_endpoints(A, cands, release, n, scale, bound=bound, noise="laplace"),
                                  float(c.min()), float(c.max()))
            row[bound] = (lo, up, failed)
        s = saved.iloc[rep]
        assert row["one_sided_kl"][0] == s["FACE-UNION-KL:lower"] and row["one_sided_kl"][1] == s["FACE-UNION-KL:upper"], stem
        lo, up, failed = row["one_sided_exact"]
        cov = (lo <= box.identified_lower[rep] + CONTAINMENT_TOLERANCE) and (up >= box.identified_upper[rep] - CONTAINMENT_TOLERANCE) and not failed
        out.append({"w_kl": row["one_sided_kl"][1] - row["one_sided_kl"][0], "w_exact": up - lo, "covered": cov})
    f = pd.DataFrame(out)
    r = {"dataset": b.name, "target": target, "n": n, "epsilon": eps, "K": len(cands),
         "width_kl": f.w_kl.mean(), "width_exact": f.w_exact.mean(), "coverage_exact": f.covered.mean()}
    print(r, flush=True); return r

if __name__ == "__main__":
    tasks = []
    for name in LOADERS:
        for target in (f"{name.capitalize()}-T1", f"{name.capitalize()}-T2"):
            for n in e13.SAMPLE_SIZES:
                for eps in e13.EPSILONS:
                    tasks.append((name, target, n, eps))
    with ProcessPoolExecutor(12) as ex:
        res = pd.DataFrame(list(ex.map(job, tasks)))
    res["saving_pct"] = 100 * (1 - res.width_exact / res.width_kl)
    res.to_csv(Path(sys.argv[2]) if len(sys.argv) > 2 else "results/exact_laplace_tail/summary.csv", index=False)
    print(res.round(4).to_string(index=False))
    print("saving % median", res.saving_pct.median().round(2), "min", res.saving_pct.min().round(2), "max", res.saving_pct.max().round(2))
    print(res.groupby("epsilon").saving_pct.median().round(2)); print(res.groupby("target").saving_pct.median().round(2))
    print("min coverage", res.coverage_exact.min())
