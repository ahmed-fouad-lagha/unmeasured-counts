# Prediction-Powered Inference (Angelopoulos, Bates, Fannjiang, Jordan, Zrnic)

PDF: arXiv:2301.09633v4 (long version); published in *Science* 382, 2023.

## 1. Claim
ML predictions on a large unlabeled set, combined with a few gold labels, give CIs that are "provably valid ... without making any assumptions on the machine-learning algorithm" and that narrow as predictions improve (p1).

## 2. Theory
- The 3-step recipe comes first, as a graphic (rectifier → CI for rectifier → rectify) (p2). A **warm-up** follows: mean estimation, with the classical and PP intervals side by side (p3).
- There is **one main theorem** (Thm 1, p5). It is a short composition statement: CIs for two means imply {θ : 0 ∈ R+T} covers θ*.
- Propositions 1–4 (mean, quantile, logistic, OLS) are stated asymptotically (p6–7). Each comes with **pseudocode** (Alg. 1–5) and a lookup table (Table 1, p8). Proofs are in App. D, and nonasymptotic variants in App. C.2.
- There is no optimality result. Efficiency is argued informally (width driven by σ²_{f−Y}, p3).

## 3. Experiments
- There are 7 real applications (AlphaFold, galaxies, gene expression, deforestation, census logistic/OLS with covariate shift, plankton with label shift).
- Each fully labeled dataset is randomly split into n labeled / N unlabeled, with **100 trials per n** (p11). Truth is the full-data estimand.
- Baselines: "classical" (valid, wide) and "imputation" (narrow, invalid). The appendix adds Wang et al., which under-covers (p34–35).
- Metrics: width vs n (mean plus 5 scatter draws), and **labels needed to reject a null** (Table 2: e.g. 316 vs 799, p10).
- Coverage is shown **visually**: 5 random intervals against a ground-truth line (Fig. 1, p9). There is no coverage table.

## 4. How they convince
- **Headline Fig. 1**: one row per application, each with an "intervals vs truth" panel and a "width vs n" panel.
- **Two bracketing straw men**, framed as "best of both worlds" (p1).
- Width is translated into **sample-size savings**.
- Package plus one notebook per application (p10).
- **Honest failures** (App. G, p35–38): with a poor model or a small N, the classical approach wins, "corroborating the theory".

## 5. Reviewer weaknesses
- Main-text guarantees are CLT-based while the abstract says "provably valid". This is pre-empted by App. C.2.
- No Monte Carlo coverage table, and only 5 intervals are drawn. This is partly offset by the number of applications.
- The estimator is classical (difference estimator, AIPW). They pre-empt this by citing that literature openly and claiming generality (p4).
- Random splits of real data are effectively iid simulations.

## 6. Lessons for us
- **Build a Fig. 1 analogue.** Shade the true identified interval and overlay ~5 random CIs from ours, BOX-CP, ellipsoid, bootstrap and the PGM point, with misses visible. Pair it with a width-vs-ε (or n) panel.
- **Bracket with baselines**: PGM point and parametric bootstrap are "narrow but invalid for the whole set", BOX-CP is "valid but wide", and ours sits between.
- **Report a budget currency**: the ε (or n) needed to certify sign(target), ours vs BOX-CP, like their Table 2.
- Keep **one short composition theorem** in the main text (duality → scalar projection → one-sided tails → α/K union). Use algorithm boxes for the rest.
- Add a **"when ours loses"** appendix (tiny K, or ε large enough that noise is negligible).
- Ship a package and per-dataset notebooks.
