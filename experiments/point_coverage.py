"""How much an interval that covers only the true count could save over the certificates
of Table 3, which cover the whole identified interval.

Each endpoint of a certificate is certified at alpha / 2 with multiplier z_{alpha/2}. An
interval that needs to cover only the true count may use, at both endpoints, the root c of
    Phi_bar(c) + Phi_bar(c + width / sigma_max) = alpha,
where sigma_max is the larger noise scale of the two endpoints; c falls from z_{alpha/2}
to z_alpha as the identified width grows (Imbens and Manski, 2004). We take the best case:
the oracle directions and the identified width known exactly. The saving is then the
oracle's expected excess with z_{alpha/2} minus that with c, where the excess of the lower
end is at most L(b) because that end is clipped at zero. It is an upper bound on what any version
that estimates the width from the release could save, reported relative to the expected
width of the oracle certificate, the identified width plus its expected excess. The realized
width would not do: noise can bring it close to zero.

Usage: python experiments/point_coverage.py OUT.csv results/coverage/*_eps1.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from unmeasured_counts import datasets
from unmeasured_counts.releases import cdp_rho

sys.path.insert(0, str(Path(__file__).resolve().parent))
from table import unmeasured_cases

ALPHA, DELTA = 0.05, 1e-9


def point_multiplier(ratio: float, alpha: float = ALPHA) -> float:
    """Root c in [z_alpha, z_{alpha/2}] of Phi_bar(c) + Phi_bar(c + ratio) = alpha. The ends
    are roots for ratio = infinity and ratio = 0; rounding can put the root just outside."""
    def f(c: float) -> float:
        return norm.sf(c) + norm.sf(c + ratio) - alpha

    low, high = norm.isf(alpha), norm.isf(alpha / 2)
    if f(low) <= 0:
        return low
    if f(high) >= 0:
        return high
    return brentq(f, low, high)


def savings(path: Path) -> pd.DataFrame:
    cases, _ = unmeasured_cases(path)
    data = datasets.load(cases["dataset"].iloc[0])
    epsilon = float(cases["epsilon"].iloc[0])
    sigma = np.sqrt(3 / (2 * cdp_rho(epsilon, DELTA)) * (len(data.cardinalities) - 1))  # MST's two-way noise
    width = cases["id_up"] - cases["id_low"]
    ratio = width / (sigma * np.maximum(cases["kappa_up"], cases["kappa_low"]))
    c = np.array([point_multiplier(r) for r in ratio])
    expected = cases["oracle_excess_low"] + cases["oracle_excess_high"]
    saved = expected - (np.minimum(cases["id_low"], c * sigma * cases["kappa_low"]) + c * sigma * cases["kappa_up"])
    total = width + expected
    return pd.DataFrame({"dataset": cases["dataset"], "run": cases["run"], "target": cases["target"],
                         "width_over_noise": ratio, "multiplier": c, "saved_share": saved / total})


def main() -> None:
    out, paths = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    frame = pd.concat([savings(p) for p in paths], ignore_index=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)
    summary = frame.groupby("dataset", sort=False).agg(
        width_over_noise=("width_over_noise", "median"),
        saved_median=("saved_share", "median"), saved_max=("saved_share", "max"))
    print(summary.to_string(float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
