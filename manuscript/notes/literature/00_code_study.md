# Study of public code (2026-12-12)

> Written 2026-12-11/12, before the refactor. "Experiment 20", the pilot and BOX-CP refer to code kept at tag `pre-icml-refactor`. Papers are in `.references/` (git-ignored).

The repositories were cloned read-only into `.references/code/` with `--depth 1`; nothing was run:
- `ryan112358/private-pgm` @ca1f286: mbi, plus the MST, AIM and JAM mechanisms.
- `DPBayes/twinify` @c522a90: NAPSU-MQ.
- `mayank64ce/mbi` @0edc37b: the FHAIM link. It is a plain mbi fork with no FHAIM experiment code, so there is nothing to use.

## 1. How the real mechanisms release marginals

### MST (`mechanisms/mst.py`)

**Privacy.** $(\varepsilon,\delta)$-DP through zCDP, with $\rho$ = `cdp_rho(eps, delta)` and default $\delta=10^{-9}$. Neighbours are add/remove (unbounded). **Gaussian noise on counts**, not proportions; $n$ is not assumed public.

**Three equal budget parts of $\rho/3$ each:**
1. All 1-way marginals. Each of the $d$ cliques gets noise $\sigma\sqrt d$, with $\sigma=\sqrt{3/(2\rho)}$.
2. **Private** tree selection. The exponential mechanism picks edges by the L1 error of a PGM fit to the 1-ways. It does *not* use mutual information on the true data.
3. The 2-way marginals of the selected tree, each at $\sigma\sqrt{d-1}$.

**Domain compression.** Values whose noisy 1-way count is below $3\sigma$ are merged into one "other" value. The 2-way measurements are then taken on the compressed domain.

### AIM (`mechanisms/aim.py`)

**Privacy.** zCDP and Gaussian, unbounded neighbours, $\delta=10^{-9}$.

**Rounds.** It runs $T = 16d$ rounds:
- Each round spends $0.9$ of its share on measurement, with $\sigma=\sqrt{T/(1.8\rho)}$, and $0.1$ on selection.
- Cliques are chosen adaptively from the workload's downward closure (1-, 2- and 3-way).
- $\sigma$ is **halved** when a round brings little improvement.
- The output is a list of `LinearMeasurement(y, clique, stddev)` with **heterogeneous noise scales**; a clique may be measured more than once.

### JAM (`mechanisms/jam.py`; Fuentes et al., AISTATS 2024)

JAM adaptively chooses between *public* and *private* measurements. It uses bounded DP. This is the closest published "public + private marginals" mechanism, so it is the reference for our public-data framing.

## 2. NAPSU-MQ (twinify `napsu_mq/napsu_mq.py`): the uncertainty competitor

- Gaussian mechanism on counts of the query set. The sensitivity is $\sqrt{2\cdot\#\text{queries}}$ (bounded DP), with analytic $(\varepsilon,\delta)$ calibration in `privacy_accounting.py`.
- If no queries are given, they are chosen by MST selection.
- It computes a Bayesian posterior over maximum-entropy model parameters (MCMC or a Laplace approximation), generates several synthetic datasets, and builds **confidence intervals with Rubin's rules**.
- These intervals are only right if the maximum-entropy model is right. For *unmeasured* cells they assume the model's conditional independences. This is exactly where our assumption-free certificate should show its value: NAPSU-MQ's coverage of unmeasured targets should drop when the model is misspecified.

## 3. AIM's own guarantees (paper §5; notes `vldb22_aim_mckenna.md`)

- **Theorem 3 ("easy case", measured marginals):** a Gaussian confidence bound around the averaged measurements.
- **Theorem 4 ("hard case", unsupported workload marginals):** with probability $\ge 1-e^{-\lambda_1^2/2}-e^{-\lambda_2}$,
  $\|M_r(D)-M_r(\hat p_{t-1})\|_1 \le w_r^{-1}B_r + \lambda_1\sigma_t\sqrt{n_{r_t}} + \lambda_2\,2\Delta_t/\epsilon_t$.
  It is computable from AIM's outputs, and holds per round $t$ for candidates $r\in C_t$.
- On fire with all-3-way at $\varepsilon=10$, the bounds always held. The median ratio bound / true error was 4.4 for supported marginals (looser for unsupported ones).


- AIM gives high-probability error bounds only for marginals inside the workload's downward closure. Its paper (p.8) says: "guarantees for marginals outside this set is an area for future work." **That is precisely our contribution.**
- Its targets are quantities of the **finite dataset**, not population parameters.
- Its protocol:
  - six datasets (adult, salary, msnbc, fire, nltcs, titanic);
  - all-3-way, target and skewed workloads;
  - $\varepsilon$ from 0.01 to 100, $\delta=10^{-9}$;
  - 5 trials.

## 4. Where our current experiment 20 departs from this, and why it matters

| Our experiment 20 | The real mechanisms | Consequence |
|---|---|---|
| Tree chosen by mutual information on the **true** data, outside the privacy budget | Tree chosen privately, inside the budget | Our "MST" is not MST; a reviewer will notice |
| Laplace on proportions with $\varepsilon$-DP, or Gaussian from our zCDP formula | Gaussian on counts, $(\varepsilon,\delta)$ through zCDP, unbounded | Our noise scales differ from the real releases |
| $n$ known | $n$ unknown (add/remove) | We must normalise by a noisy or public total and say so |
| Fixed, equal noise per scope | AIM: different $\sigma$ per measurement, repeated cliques | The certificate needs per-row noise scales |
| No domain compression | MST merges rare values | Released cells differ |
| Population target with i.i.d. sampling | Finite-dataset targets | See below |

**Selection and validity.** The marginals that are released are *chosen using the data*.
- For **finite-dataset targets**, only the measurement noise is random. That noise is fresh and independent of the selection, so a certificate computed *given* the selected cliques remains valid.
- For **population targets**, the sample was used both to select and to measure. A sampling bound conditional on the selection is then not automatically valid.

→ Main claim: certify **dataset-level** quantities (as AIM does). Population targets become a secondary result, valid only for fixed (non-adaptive) workloads, or with a selection correction.

My own notes from the reading days already said "take the measured cliques from a real AIM or MST run". I did not follow that in experiment 20. It should be corrected.

## 5. Consequences for the plan

1. **Certify real releases.** Run the actual MST and AIM code to produce measurement logs (cliques, $y$, $\sigma$), then certify unmeasured cells from those logs. This is the "certify this release" scenario.
2. **Noise model.** Gaussian with per-row $\sigma$ as the main case. Laplace becomes secondary.
3. **Main target: dataset-level.** Population targets are an extension.
4. **Baselines to add:**
   - **NAPSU-MQ** intervals (Rubin's rules), for coverage of unmeasured cells;
   - **AIM's own error bounds** where they apply.
5. **Public data:** position against JAM (Fuentes et al. 2024).
