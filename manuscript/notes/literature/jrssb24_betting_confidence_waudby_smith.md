# Estimating means of bounded random variables by betting (Waudby-Smith & Ramdas)

PDF: arXiv:2010.09686v7; published in *JRSSB* 86(1), 2024 (discussion paper).

## 1. Claim
Betting (nonnegative-martingale) CIs and CSs for bounded means are nonasymptotic, nonparametric and variance-adaptive, and they "empirically vastly outperform" Hoeffding and empirical-Bernstein bounds, a "new state-of-the-art for four fundamental problems" (p1).

## 2. Theory
- **Intuition comes first**: "if we make a lot of money ... we can safely exclude m" (p3), followed by a boxed game description.
- **Theorem 1 is a generic 4-step recipe** (p7): a test supermartingale per m, then Ville's inequality, then inversion. Its 3-line proof is given inline. All other proofs are in App. A.
- Each construction (Prop. 1, Thms 2–4) is followed by a **recommended default** tuning (p10, 17, 21).
- **Width limit**: PrPl-EB half-width·√n → σ√(2 log(2/α)), equal to oracle Bernstein, versus σ√(2 log(4/α)) for Maurer–Pontil (eq. 17, p11). Optimal rates are shown in App. E.2 (p57). There are no lower bounds.
- They frame the work as "a generalization and improvement of the celebrated Chernoff method" (p1).

## 3. Experiments
- These are **purely synthetic**: Beta(10,30), Bernoulli(1/2), and four "themes" in App. C (p45).
- There are many classical baselines: Hoeffding, Maurer–Pontil, Bentkus, Anderson, Howard et al., Phan et al.
- **Width vs n only** (log axis), averaged over **just 5 draws** (p50). **No empirical coverage is reported**, since validity is proved.
- The paper is figure-driven. There is a runtime table (Table 2, p50).

## 4. How they convince
- **Headline Fig. 1 (p4)**: one example, CS and CI rows, with betting visibly lowest.
- **A fair stress case**: on Bernoulli(1/2) it "roughly matches the others", and it "shines in the low-variance, asymmetric scenario" (Fig. 4, p17).
- Every tuning knob has a default, and there is a code repo.
- A history section places the work in an established tradition.

## 5. Reviewer weaknesses
- No coverage check, which an ML reviewer may still ask for. This is not addressed.
- 5 replicates is thin. This is not discussed.
- The hedged CI needs a grid or root search. Runtimes are reported, and quasiconvexity is noted (p17).
- The recommended CI falls outside the assumptions of the rate proof. This is admitted in App. E (p61).

## 6. Lessons for us
- Our validity is a theorem, so the **coverage table is a sanity check** (≥1000 reps, with a CI on the coverage estimate). Spend the figures on **width**.
- **State a width-limit proposition.** Give our endpoint half-width as the noise or n varies, and compare it analytically to BOX-CP (‖λ‖₁ × Bonferroni cell width) and the χ² ellipsoid (√χ²_d·‖Σ^{1/2}λ‖). This gives reviewers a mechanism, not just plots.
- Present our tails as **a generalisation of Chernoff/LP duality**, and keep the inversion argument visible in the main text.
- **Show a no-gain regime honestly** (target whose dual direction is a single cell, or very small K).
- **Give a default for every knob** (K, α split between sampling and noise, direction rule). Add a runtime table vs baselines.
