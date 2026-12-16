# Ferrando, Wang, Sheldon — Parametric Bootstrap for DP Confidence Intervals

## 1. Claim; venue/year
The parametric bootstrap, run as post-processing of a DP estimator, gives consistent CIs that account for both sampling and privacy noise, with good coverage "even at modest sample sizes" (abstract). AISTATS 2022 (arXiv 2006.07749v2).

## 2. Theory in the main text
- Short and largely borrowed: a generic bootstrap-consistency framework (Def 4; Lemmas 1–2 from Van der Vaart), then **3 theorems**: Thm 1 (consistency under asymptotic equivariance, from Beran 1997), Thm 2 (SSP-MLE in exponential families), Thm 3 (novel hybrid OLS bootstrap).
- Asymptotic only; no finite-sample result and no lower bound. "All proofs are provided in the appendix" (p.5). For OPS they "do not give a formal proof" (p.5).
- The theory also yields the baseline: asymptotic normal laws from Thms 2–3 give the "Fisher CI" baseline (p.7).

## 3. Experiments
- **All synthetic** (Poisson, Bernoulli, Gamma, Gaussian, 5-d Gaussian, OLS); n from about 10 to 10,000.
- Baselines: private Fisher (Wald) CI; non-private Fisher CI as a reference ceiling; subsample & aggregate (D'Orazio et al.). Appendix Fig 7 compares widths with Karwa–Vadhan, Brawner–Honaker and Du et al., run through Du et al.'s public code.
- Metrics: coverage, mean width, bias, upper- vs lower-tail failure rates (App. Fig 5).
- "coverage is computed over T = 1000 trials" (p.8). No Monte Carlo error bands.
- Coverage is shown as **observed vs nominal over levels {0.5,…,0.99}** against the diagonal (Figs 1–2), not only at 95%.
- Sweeps: n (main), ε (App. Fig 4: increasing ε has "qualitatively similar" effect to increasing n), dimension (App. Fig 6), clamping threshold. All plots, no tables.

## 4. How they convince
- **Calibration plot** as the headline: PB sits on the diagonal; private Fisher under-covers at small n "due to the fact that it ignores privacy noise" (p.8). The baseline's failure comes with its mechanism.
- **Width converges to the non-private width** as n or ε grows (Fig 2 centre), so the price of privacy vanishes.
- Tail-balance diagnostic explains a small clamping bias at large n and how to fix it.
- Strong positioning: "an excellent default choice (to our knowledge, the best)" (p.3), with limitations stated up front (needs a fully parametric model; compute grows with n).

## 5. Weaknesses a reviewer could raise
- Consistency only, with no finite-sample guarantee. Partly answered by small-n experiments.
- No real data. No misspecification robustness (correct model assumed).
- Comparisons with specialised CI methods are confined to one appendix figure.
- 1000 trials, but no error bars.

## 6. Lessons for our paper
- Use **observed-vs-nominal calibration curves across levels** for every method; it is the clearest single CI figure.
- Show *why* each baseline fails (Private-PGM ignores identified-set width; the bootstrap assumes point identification and asymptotics), visibly in the plot.
- Plot width / non-private identified width → 1 as n, ε grow (the "price of privacy").
- Report **separate lower-endpoint and upper-endpoint miss rates**, since our target has two ends.
- For our bootstrap baseline, cite its consistency conditions and exhibit the regime where they break (small n/ε, target near a vertex of the polytope).
- State the limitations up front and back the "default choice" claim with a when-to-use rule.
