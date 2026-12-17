# AIM: McKenna, Mullins, Sheldon, Miklau. PVLDB 15(11), 2022 (page numbers from arXiv 2201.12677 v2)

## 1. Claim
A workload- and budget-aware select–measure–generate mechanism on top of Private-PGM beats prior work by 1.6× on average and up to 5.7× (p.2). It gives "analytic expressions to bound per-query error with high probability" (p.1).

## 2. Theory presentation
- Thm 1: AIM is ρ-zCDP, proved inline (p.7).
- §5, Uncertainty Quantification (p.8):
  - Thm 2–3: weighted-average estimator plus Gaussian L1 tail bound, for **supported** marginals (contained in some measured clique).
  - Thm 4: **unsupported** candidates, bounded through the exponential mechanism: unselected marginals scored lower than the chosen one.
  - Corollaries move the bounds onto D̂ by the triangle inequality. Proofs are in App. B.
- **Stated caveats:**
  - Choosing the round with the tightest bound "invalidates the bound" (p.8).
  - Only the workload's downward closure is covered: "guarantees for marginals outside this set is an area for future work" (p.8).
  - "no guarantees on the error in each individual cell" (p.12).
- The target is the L1 error of a whole marginal of the finite dataset D, not a population parameter.

## 3. Experiments
- **Datasets (Table 3, p.9):** adult (15 attributes, 4e16), salary (9, 1e13), msnbc (990k rows, 16 attributes, 1e20), fire (15, 4e15), nltcs (16 binary, 7e4), titanic (9, 9e7).
- **Preprocessing (App. A):** domain taken from observed values ("we 'cheat'"), 32 equal-width bins, attribute domains mostly ≤50.
- **Workloads:** all-3way, target (contains the label), skewed (256 weighted triples); all-2way in App. K; seeds fixed.
- **Baselines:** PrivMRF, MST, PrivBayes+PGM, MWEM+PGM, RAP, GEM, plus trivial Independent and Gaussian. Defaults throughout; private tuning would cost more than it gains (App. I).
- **Privacy:** 9 values of ε from 0.01 to 100, δ=1e-9, zCDP. Add/remove neighbouring, argued for (p.4).
- **Repetitions:** 5 trials, mean with min/max bars, log–log error-vs-ε grids.
- **Compute:** 1 core, 4 GB, 24 h. A JT-SIZE ≤ 80 MB cap keeps runs tractable; runs reach about 20 h at large ε (App. E).
- **Ablations:** 7 elements over 162 settings, error-ratio box plots, Stouffer-combined p-values.

## 4. How they convince
- Win rates: "best in 76% of settings … 100% for ε ≥ 1" (p.11).
- **UQ check:** a scatter of true error vs bound (fire, ε=10, 95%). "the error bound is always greater than true error" (p.11). The median looseness is 4.4× for supported and 8.3× for unsupported marginals.
- **Subsampling equivalence (App. C):** the price of privacy, stated as a number of non-private records.
- A frank limitations section.

## 5. Weaknesses a reviewer could raise
- The UQ check is **one run, one dataset, one ε**; coverage is never estimated over repetitions.
- The bounds are loose and only cover the workload closure.
- Active-domain discretization; only 5 trials.

## 6. Lessons for our paper
- **Position against Thm 4.** AIM certifies unmeasured marginals through selection, and only within the closure. Ours certifies *any* linear target through identification. Run both on the same AIM release.
- **Adopt their setup:** the six datasets, 32 bins, add/remove DP, δ=1e-9, ε from 0.01 to 100. Take the measured cliques from a real AIM or MST run, a "certify this release" scenario. Targets: unmeasured 3-way cells.
- **Reach 1e13–1e20 domains** with an LP over clique marginals and a junction-tree size cap.
- **Beat their validation:** coverage from ≥500 Monte Carlo repetitions with Wilson intervals, plus width relative to the identified set. Keep their scatter as a secondary figure.
- **Borrow the subsampling device** to express interval width in records.
- Use Stouffer-style ablations, e.g. Laplace vs Gaussian noise and known vs unknown n.
