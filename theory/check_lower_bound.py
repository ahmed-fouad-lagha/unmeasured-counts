"""Usage: PYTHONPATH=src python theory/check_lower_bound.py SEED DIRICHLET_CONCENTRATION

Check of the local lower bound (Gaussian, privacy only) on a 4-cycle instance.

kappa* = min over optimal duals lambda of ||Pi_V lambda||_2, V = A (1-perp).
Claims checked:
 (1) U(b0 + t v*) - U0 = t * kappa* for small t, v* the least-favourable unit direction in V;
 (2) the oracle FACE direction has ||Pi_V lambda|| = kappa*;
 (3) the oracle certificate's median excess = z_alpha * s * kappa* (simulated).
"""
import sys

import cvxpy as cp
import numpy as np
from scipy.optimize import linprog
from scipy.stats import norm

from private_structural_identification.domains import Domain
from private_structural_identification.factored import (
    FactoredWorkload,
    factored_noise_aware_directions,
)
from private_structural_identification.sampling import JointSamplingPrivacyBudget
from private_structural_identification.workloads import marginal_operator

CARDS = (2, 3, 2, 3); SCOPES = [(0,), (1,), (2,), (3,), (1, 0), (2, 1), (3, 2), (0, 3)]; TS = (0, 2, 3)
table = np.zeros((2, 2, 3)); table[1, 0, 2] = 1.0
A = marginal_operator(Domain(CARDS), SCOPES); k, d = A.shape
c = np.zeros(CARDS); c[1, :, 0, 2] = 1.0; c = c.ravel()
rng = np.random.default_rng(int(sys.argv[1]))
p0 = rng.dirichlet(np.full(d, float(sys.argv[2])))          # interior point
b0 = A @ p0

def U(b):
    r = linprog(-c, A_eq=np.vstack([A, np.ones(d)]), b_eq=np.r_[b, 1], bounds=(0, None), method="highs")
    return -r.fun
U0 = U(b0)
# V = A (1-perp): orthonormal basis
W = np.linalg.svd(np.eye(d) - 1 / d)[0][:, :d - 1]          # basis of 1-perp
Q, s_, _ = np.linalg.svd(A @ W, full_matrices=False); Q = Q[:, s_ > 1e-10]
P = Q @ Q.T
lam, nu = cp.Variable(k), cp.Variable()
cons = [A.T @ lam + nu >= c, b0 @ lam + nu <= U0 + 1e-10]
prob = cp.Problem(cp.Minimize(cp.norm(P @ lam)), cons); prob.solve(solver="CLARABEL")
kappa = prob.value; lam_star = P @ lam.value
print(f"U0={U0:.6f}  kappa*={kappa:.6f}")
# (1) least favourable direction: v* = Pi_V lam* / ||.|| (Sion saddle point)
v = lam_star / np.linalg.norm(lam_star)
for t in (1e-4, 1e-3, 5e-3):
    print(f"  t={t}: (U(b0+tv)-U0)/t = {(U(b0 + t * v) - U0) / t:.6f}")
# (2) oracle FACE direction, privacy only
model = FactoredWorkload(CARDS, SCOPES, TS, table)
ref = model.clique_marginals_of_joint(p0)
budget = JointSamplingPrivacyBudget(total_alpha=0.05, alpha_samp=0.0, alpha_priv=0.05)
s = 0.01
pair = factored_noise_aware_directions(model, 10**9, s, ref, budget=budget, noise="gaussian").dual_pair
# map factored rows -> joint rows: same scopes, same order, check by evaluating workloads
assert np.allclose(model.workload(ref), b0, atol=1e-12)
lf = pair.lambda_upper
print(f"  FACE ||Pi_V lambda|| = {np.linalg.norm(P @ lf):.6f}  (raw ||lambda|| {np.linalg.norm(lf):.6f})")
# (3) oracle certificate median excess, Gaussian release b0 + s Z, upper endpoint at level alpha
alpha = 0.05; z = norm.isf(alpha)
Z = rng.normal(size=(50_000, k))
excess = (b0 + s * Z) @ lam_star + (U0 - b0 @ lam_star) + z * s * np.linalg.norm(lam_star) - U0
print(f"  median excess / (z s kappa*) = {np.median(excess) / (z * s * kappa):.4f}, "
      f"coverage {np.mean(excess >= 0):.4f}")
