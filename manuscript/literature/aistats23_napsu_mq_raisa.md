# Räisä, Jälkö, Kaski, Honkela — Noise-Aware Statistical Inference with DP Synthetic Data (NAPSU-MQ)

## 1. Claim; venue/year
Analysing DP synthetic data as if it were real gives over-confident CIs. A noise-aware Bayesian generator (NAPSU-MQ: max-entropy model on noisy marginals) combined with multiple imputation (Rubin's rules) gives calibrated CIs for downstream population parameters. AISTATS 2023 (arXiv 2205.14485v3).

## 2. Theory in the main text
- Minimal: Thm 4.1 (NAPSU-MQ is (ε,δ)-DP by post-processing) plus a sensitivity lemma ("We defer the proof to Supplemental Section A", p.4).
- **No coverage theorem.** Rubin's-rules conditions are in Supp. B and "asymptotic in nature. Our experiments ... show that NAPSU-MQ is robust to these asymptotics" (p.6).
- Directly relevant to us: with all marginals "the parametrisation of MEDθ is not identifiable", so they prune queries (p.6). The max-entropy model picks one distribution from the identified set.

## 3. Experiments
- **Toy with known truth**: n=2000, 3 binary variables, logistic coefficients (1,0), full 3-way marginals, ε ∈ [0.1,100], δ=n⁻². "We repeated all steps 100 times" (p.7); m=100 synthetic datasets.
- **Real**: UCI Adult (10 columns, n=46,043, 1.79M cells), 20 repeats, with "truth" = the real-data estimate. US Census 1990 in the supplement.
- Baselines: PGM, PEP, RAP, PrivBayes, PrivLCM (toy); PGM, RAP, PEP and a constructed **PGM-repeat** (m independent PGM runs with a split budget, then Rubin's rules) on Adult. Run with "the published implementations of their authors" (p.8); exclusions justified.
- Metrics: coverage; width **relative to the real-data CI** (dashed line at 1); runtime (PGM 15 s vs NUTS "up to ten hours", p.9).
- Coverage display: Fig 1 shows coverage vs ε with a 95% line. Fig 4 shows **observed-vs-nominal curves** with "bootstrap 95% confidence intervals of the average over the 20 repeats" (p.8).
- **Ablation** (Fig 3b): no NA, no MI, neither. Both are needed except at ε≥1.

## 4. How they convince
- **Page-2 Figure 1 shows every popular generator failing**: "PGM, PEP, RAP and PrivBayes are overconfident, even with almost no privacy (ε = 100)" (p.2), with a diagnosis: "PGM is unbiased, but it produces too narrow confidence intervals" (p.7).
- Progression from known-truth toy to real data to a supplement dataset.
- Ablation isolates the source of validity. PGM-repeat pre-empts "why not just repeat PGM?".
- Code (twinify library + replication repo); candid limitations (discrete only, query selection, runtime, small cells).

## 5. Weaknesses a reviewer could raise
- No formal coverage guarantee.
- Few repetitions (100 / 20). The Adult "truth" is a sample estimate.
- "NA+MI cannot guarantee confidence interval coverage if the selected queries do not contain enough information" (p.9). This is precisely the **partial-identification gap our paper fills**.
- Heavy compute.

## 6. Lessons for our paper
- Use NAPSU-MQ (or max-entropy PGM) as a foil: build a case where the marginals do not identify c'p. These methods cover the max-entropy value but not the identified interval; ours contains it.
- Copy the **page-2 "everyone fails" figure**: coverage vs ε for Private-PGM, BOX-CP, ellipsoid, bootstrap and ours, including very large ε, to show that the failure comes from ignoring identification, not noise.
- Report width relative to the non-private identified interval (dashed line at 1).
- Ablate our components (noise-calibrated feasible set vs plug-in LP; Laplace vs Gaussian calibration; union bound vs joint calibration).
- Add an "obvious fix" baseline (e.g., bootstrap of plug-in LP endpoints).
- Use ≥1000 synthetic repetitions with binomial/bootstrap bands.
