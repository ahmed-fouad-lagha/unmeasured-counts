# Biswas, Dong, Kamath, Ullman — CoinPress: Practical Private Mean and Covariance Estimation

## 1. Claim; venue/year
Iterative "confidence-ball shrinking" estimators for multivariate sub-Gaussian mean and covariance under zCDP match the state-of-the-art asymptotic rates and "concretely outperform all previous methods" at small n, even with very loose prior bounds R, K (abstract). NeurIPS 2020 (arXiv 2006.06618v3).

## 2. Theory in the main text
- Two headline theorems (3.1 mean, 3.3 covariance), each stating privacy (Σρᵢ-zCDP) plus the sample size needed for error α w.p. 1−β. One lemma with an explicit constant (3.2, covariance sensitivity), justified by "the optimal constant is important in practice" (p.9).
- Explicitly not new rates: "these do not result in improved asymptotic sample complexity bounds" (p.6). Intuition (accuracy / progress / privacy) plus a picture of shrinking balls (Fig 2); proofs and univariate warm-ups in the appendix. Lower bounds are only cited.

## 3. Experiments
- Synthetic N(0,I) and skewed N(0,Σ); heavy-tailed misspecification (Laplace, Student-t3, Fig 8); one real dataset (POPRES genetic PCA, n=1387, d=20).
- Baselines: non-private, naive clip-and-noise, Karwa–Vadhan coordinatewise, Du et al. SYMQ (with *their* code). KLSU19 is omitted as "too difficult to tune the numerous intertwined hyperparameters" (p.14).
- Metric: ℓ2/Mahalanobis error and excess error over non-private (an estimation paper, so no coverage).
- "We run each method 100 times, and report the trimmed mean, with trimming parameter 0.1. We trim because a single failure can significantly inflate the average error" (p.11). Runtime: minutes on a laptop.
- Sweeps: n, prior looseness R/K over orders of magnitude, d ∈ {2,50,500}, ρ, and iterations t (the ablation). Line plots, with key numbers stated in the text.

## 4. How they convince
- **Headline Fig 1 on page 2**: cost of privacy as the ratio to non-private error, approaching 1 ("about 27% for n = 1,000 ... just 2% for n = 10,000", p.12).
- **Robustness to the prior**: error "essentially independent of R ... even when we increase R by three orders of magnitude" (p.12), while every baseline degrades.
- **Fairness**: SYMQ run with its own code and even "advantaged" with 2x samples, and it still loses.
- Visual real-data demo with numbers (PC alignment 0.48/0.28 naive vs 0.96/0.92 ours). Code released (p.1, p.10).
- Candid about t: "we do not know how to predict the best choice of hyperparameter in a data-independent way".

## 5. Weaknesses a reviewer could raise
- The trimmed mean hides the failure probability; no error bars. The reason for trimming is stated.
- t is tuned per experiment, not privately; this is acknowledged.
- Weak covariance baselines; the omission is justified.
- Only one small real dataset.

## 6. Lessons for our paper
- A **page-2 headline figure** with one normalized quantity: our width / true identified-interval width (or / non-private CI width), approaching 1 as n grows.
- Sweep the nuisance factor baselines are sensitive to (number/overlap of marginals, ε, identified width) over orders of magnitude.
- State theorems as "privacy + validity + width at explicit n", and be candid about what is new (finite-sample set containment) vs borrowed (LP duality, concentration).
- Fairness: official Private-PGM code, equal tuning budgets, one sentence justifying each omitted baseline.
- Report runtime, since an LP solve per CI endpoint is an obvious reviewer worry.
- One interpretable real-data demo with quantitative summaries.
