# Partial Identification of Individual-Level Parameters Using Aggregate Data in a Nonparametric Model (Sarah Moon)

PDF: arXiv:2403.07236v8 (Dec 2025). The acknowledgements thank "Editor Yuya Sasaki ... two anonymous referees" (p24), so it is accepted at an econometrics journal. The journal name is not printed.

## 1. Claim
Sharp bounds on Σ λ_k E[Y|X=x_k] when only per-group **marginals** of each covariate plus group mean outcomes are released. Such data are common "due to privacy concerns" (p3). The paper also gives a consistent estimator and a "valid, albeit conservative" CI for the identified set (p2).

## 2. Theory
- There are three propositions and no theorems.
- **Prop. 1** (p6) gives sharpness. D = [L, U] solves a **bilevel nonconvex** program, because of the bilinear c_kg·p_kg terms; it is an LP for fixed p. The recommended solver is "a nonconvex solver with a coarse grid of different starting points" (p7). There is no global certificate.
- **Prop. 2** gives consistency (Berge).
- **Prop. 3** (p11): **lim P[D ⊆ D̂_CI] ≥ 1−α**. The CI comes from a **Bonferroni box**: a level-1−α/M CI per released statistic (Clopper–Pearson, or Bhatia–Davis for non-binary Y), then optimisation over the box. It is **finite-sample valid for binary Y with Clopper–Pearson** (p12).
- She admits "it is not immediately clear how to obtain confidence intervals that are meaningfully tighter" (p10).

## 3. Experiments
- 3 DGPs, each with binary Y, three binary X, 5 groups and a probit latent model, with **500 datasets** each (p13).
- Tables 4–6 report the identified set, coverage of D, and relative estimate and CI widths, with and without monotonicity.
- **Coverage is 1 in every cell.** Many sets are [0,1] or [−1,1], so relative CI width is ≈1.00–1.07 (p14).
- Table 7 shows sharp bounds vs the non-sharp Cross–Manski product bounds.
- Real data: Rhode Island 2019 exam pass rates across 5 counties. Bounds are layered by restriction (none, monotonicity, subgroup pass rates, both), with CIs in braces (Tables 8–11).

## 4. How they convince
- A real application where the data truly are released as marginals.
- **Assumption layering** shows identifying power step by step. A homogeneity restriction gives empty sets, which acts as a falsification test (p18–19).
- Sharpness gain is shown numerically.

## 5. Reviewer weaknesses
- The M-fold Bonferroni correction is very conservative, and coverage = 1 everywhere is uninformative because most sets are near-trivial. This is not pre-empted.
- Multistart nonconvex solving gives no certificate that the bounds are global, which threatens validity.
- Asymptotic in general, **no DP noise**, and G=5 is small.

## 6. Lessons and positioning
**What she covers:** the **identified set** D, the same target type as ours. Validity is asymptotic in general and **finite-sample** in the binary-Y Clopper–Pearson case. Noise is from sampling only, with no DP. Her CI is essentially our **BOX-CP baseline**.

**How we position:**
- Cite her as the closest precedent and the source of BOX-CP. Our additions are (a) **DP noise** with exact or Chernoff tails, and (b) **direction-aware** duality bounds that avoid paying the M-fold Bonferroni price.
- **Run a head-to-head on her design** (binary Y, 3 binary X, 5 groups, her λ's), first at ε=∞ and then with DP noise. Choose informative regimes (her study 3), because [0,1] sets hide differences.
- Our LP over the joint cell vector is convex, so its endpoints have **dual certificates**. Contrast this with her multistart solver.
- Reuse the **assumption-layering table** for our real example, and treat empty sets as falsification.
- Report coverage **with its margin**. Flag cells where BOX-CP is valid only because it is trivially wide.
