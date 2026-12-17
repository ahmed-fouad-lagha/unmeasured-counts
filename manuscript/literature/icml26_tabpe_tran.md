# Tab-PE (DP Synthetic Data via APIs 4: Tabular): Tran, Backurs, Lin, Reis, Xiong, Yekhanin. ICML 2026

## 1. Claim
Standard benchmarks hide the fact that marginal-based DP synthesizers cannot capture high-order correlations. Private Evolution with simple, model-free variation operators does capture them, "improves classification accuracy by up to 10% while running 28× faster" than AIM (p.1).

## 2. Theory presentation
- Almost none in the main text. Eq. (1) defines a k-way correlation as a total-correlation gap.
- Proposition A.1 (appendix, p.14): if a depth-(k−1) tree predictor clearly beats depth-(k−2), there is a k-way correlation. This justifies their dataset-screening heuristic.
- Privacy is "reused from" the original PE paper (App. B.1): Gaussian histogram with sensitivity 1, composed T times.

## 3. Experiments
- **Four dataset categories (p.6):**
  1. XOR stress test: features uniform on (−10, 10), label = parity, 50k rows, 1–7 features.
  2. Simulations from structural causal models, using TabPFN-style priors (tree, NN, random Fourier features).
  3. Real data with high-order structure: Artificial Characters (10k rows, 8 features) and Person Activity (165k rows, 8 features).
  4. Data with low-order structure (Adult, Breast Cancer; App. D.4).
  - Plus flattened MNIST with 196 attributes.
- **Dataset screening:** compare XGBoost accuracy at depth 2–7. Common benchmarks show a "<1%" gap (p.2, App. C.1).
- **Baselines:** PrivSyn, PrivMRF, GEM, RAP++, PrivGSD and AIM, "following a recent benchmark" with its code (p.6). Marginal degree is tuned from 2 to 5 for each baseline and the best is reported (Table 1 caption). A non-private upper bound is shown.
- **Metrics:** TabICL downstream accuracy and F1; k-way Wasserstein distance (k=5–7); embedding precision/recall.
- **Privacy:** ε ∈ {0.2, 0.5, 1, 3, 10}, δ=1/(n ln n). Add/remove neighbouring (p.3).
- **Repetitions:** 3 data splits, mean ± std.
- **Scalability:** runtime vs ε, vs data size (up to 500k rows), and vs query degree (App. D.5).
- **Ablations:** variation operator, two-stage selection, hyperparameter sensitivity, noisy class counts.

## 4. How they convince
- **Headline stress test on page 2 (Fig. 1):** every baseline falls to chance by 5 features, while Tab-PE reaches AUC 0.8. Baselines get the "ideal degree" K = features+1 (p.6), which pre-empts mis-configuration complaints.
- **Benchmark critique:** "Datasets widely used in the literature appear to be dominated by low-order dependencies" (p.1). The paper redefines what a fair test is.
- **Generous baselines:** tuned degree, best-of reporting, shared numerical bounds.
- **Concedes where it loses:** about 1% below AIM on low-order data; worse low-order fidelity (p.7, App. E).

## 5. Weaknesses a reviewer could raise
- **Untracked tuning:** "We generally do not account for the privacy budget for hyperparameter tuning" (p.20). This applies to both their method and the baselines.
- Class counts and numerical bounds are assumed known (p.4–5); App. D.11 partly addresses this.
- Only 3 seeds.
- Few real high-order datasets.

## 6. Lessons for our paper
- **Build an XOR-style headline figure.** With parity data, every measured lower-order marginal is uniform and the target is the full-order cell. The identified interval is then wide, and the truth sits at an endpoint while max-entropy sits in the middle. PGM point estimates and bootstraps centred on them should miss coverage; ours should hold.
- **Split datasets by identification width:** "near-identified" (low-order, Adult-like) vs "weakly identified" (high-order). Screen them with a cheap, reproducible statistic such as the non-private identified-set width, mirroring their XGBoost-depth screen.
- **Be generous to baselines:** Bonferroni box and ellipsoid at their best calibration, and a bootstrap with many replicates. Say so in captions.
- **Account for privacy end to end.** Any tuning (LP relaxation, split of α) must be data-independent or budgeted. Avoid their p.20 weakness.
- **Add a 100+ attribute showcase** solved through the clique LP.
