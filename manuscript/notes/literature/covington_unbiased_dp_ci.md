# Covington, He, Honaker, Kamath — Unbiased Statistical Estimation and Valid CIs Under DP

## 1. Claim; venue/year
GVDP (bag of little bootstraps + generalized CoinPress + precision weighting) turns any bootstrap-friendly estimator into a zCDP estimator that is unbiased and has valid CIs w.h.p., even with very loose analyst bounds. arXiv 2110.14465v2 (Feb 2024, stat.ME); no venue in the PDF (journal style, online supplement).

## 2. Theory in the main text
- Five short theorems woven into the algorithm walk-through (Sec 2): 2.8 (CoinPress outputs Gaussian around the empirical mean w.h.p.), 2.9 (multivariate precision weighting is minimum-covariance, "first proof of multivariate optimality", p.5), 2.10 (inflated covariance is a Löwner upper bound w.h.p.), 2.11, 2.12 (region valid w.h.p.). Proofs in the supplement.
- Validity is relative to the **BLB-induced** distribution and transferred to the truth through Assumption 2.4. A one-display summary (p.11) shows which assumption carries each step. No lower bounds.

## 3. Experiments
- Motivating demo (Fig 1, 10,000 sims, non-private OLS with outcome clipping): "At 0.1% clipping, approximately half of our confidence intervals do not contain the true parameter value; at higher levels of clipping, none of them do" (p.3).
- Main: synthetic OLS, d=5, n ∈ {10k,50k,100k}, k ∈ {250,1000}, ρ=0.1, bounds ≈100x too loose. "We run this entire experiment 100 times" (p.12). Noise is scaled so the non-private width is constant in n, which isolates the privacy effect.
- Coverage shown with **caterpillar plots**: runs sorted by error, CI bars, and dotted lines at the 2.5/97.5% quantiles where calibrated CIs should cross. No numeric coverage or binomial CI in the main text.
- Table 1 vs UnbiasedPrivacy (authors' code, 1,000 sims): sweep over **bound misspecification** (20%/10% clipped, tight, 3x, 1000x). UP coverage falls to 0.237 at 20% clipping; GVDP stays at 0.96–0.975.
- Supplement: AdaSSP (ℓ2 error vs overestimation factor), logistic regression, a **deliberate failure case** (sparse binary data, where BLB fails at n=100k and works at 1M), real-data Card (1999) replication on CPS (ε=5, 200 runs).

## 4. How they convince
- **Problem demonstration before the method**, framed as "silent failure" (p.5).
- The headline sweep is over the nuisance knob they are robust to (bound looseness), which shows exactly where the competitor breaks.
- Honest failure case; the real-data result admits residual bias.
- A "when to use" discussion (p.14): "GVDP be considered primarily when the analyst is not confident in their ability to set 'good' bounds"; "likely to work well only for reasonably large n".

## 5. Weaknesses a reviewer could raise
- Validity rests on Assumption 2.4, which they call "onerous" (Supp. G.1). This is discussed, not removed.
- Needs n ≥ 10⁴–10⁵; small n is not shown. Only 100 repetitions in the main figure; no Monte Carlo error.
- One CI competitor; no ε sweep in the main text.

## 6. Lessons for our paper
- Open with a **one-figure problem demonstration**: Private-PGM, or a naive CI around it, misses the identified interval most of the time even at large n.
- Sweep the property we are robust to (identified-set width, or how far c is from point identification) and mark where BOX-CP, the ellipsoid and the bootstrap break.
- Add a compact table (error / width / coverage per method per regime) alongside the plots.
- Adapt the caterpillar plot to interval targets: sorted runs with their CI over the true [L,U] band, so containment is visible.
- Include a conservative or failure regime and a "when to use" paragraph (n, ε, number of marginals).
- Use ≥1000 repetitions with Monte Carlo error; 100 looks thin.
