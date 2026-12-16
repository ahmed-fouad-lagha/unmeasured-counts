# Karwa & Vadhan — Finite Sample Differentially Private Confidence Intervals

## 1. Claim; venue/year
For a normal mean (known or unknown variance) there are (ε,δ)-DP CIs with **finite-sample** coverage ≥ 1−α for all n and all parameters, without bounded data. Their length is within polylog factors of matching lower bounds. ITCS 2018 (TPDP 2017; arXiv 1711.03908).

## 2. Theory in the main text
- Pure theory paper (51 pp.). The intro (pp.1–10) works as an extended abstract: three motivating goals (population inference, **conservative** inference, "rigorous analysis of the inherent price of privacy", p.2), a precise definition of a (1−α) confidence set with nuisance parameters (Def 2, p.5), then **4 headline theorems**: 1.1 (known σ), 1.2 (only an *additive* privacy cost over the non-private length), 1.3 (unknown σ), 1.4 (lower bound).
- Each theorem is followed by a plain-English reading: the first term equals the non-private length, the privacy term vanishes at Õ(1/n), the dependence on R is only logarithmic, and R=∞ is allowed if δ>0 (p.6).
- A "Techniques" sketch (pp.8–9): private range finding via histogram bins, the |X₁−X₂| trick for σ, and a lower bound via distributional "group privacy".
- Full proofs in Secs 3–6. Lower bounds (Sec 6): "Our algorithms come quite close to this lower bound with an extra factor of polylog(n/α)" (p.8). A future-work section lists the remaining gaps (p.10).

## 3. Experiments
- **None.** They concede: "our algorithms are not optimized for practical performance ... Initial experiments indicate that alternative approaches (not just tuning of parameters) may be needed" at n in the thousands (p.10).
- Implicit baseline: the naive Laplace interval with data bound B. They analyse it in the text (p.4) to show that its width grows linearly in B.

## 4. How they convince
- **Normative manifesto**: "we advocate that differentially private inference procedures should be conservative ... even at small sample sizes" (p.1); a huge interval is "preferable to producing a small interval that does not actually contain the true parameter" (p.4).
- **Asymptotics are not enough**: "σ/√n ≫ B/εn only when n ≫ (B/εσ)², which means that the asymptotics only kick in at a very large value of n" (p.4). Real-world harm example (warfarin dosing).
- **Matching upper and lower bounds** make the result read as settling the problem. Length is 1+o(1) times the non-private length (p.5).
- Relevance through a deployed tool (PSI).

## 5. Weaknesses a reviewer could raise
- No empirics; constants unoptimized; impractical at moderate n by their own account. Later work beats it empirically (e.g., Ferrando App. Fig 7).
- Covers only the univariate Gaussian mean, and coverage depends on the parametric model.
- Polylog gaps between the bounds; acknowledged.

## 6. Lessons for our paper
- **Lead with the definition**: P(C ⊇ [L(p),U(p)]) ≥ 1−α for *all* p in the simplex, n and ε, with no asymptotics. This is our selling point against the bootstrap and ellipsoid baselines; make it as prominent as their "conservative inference" manifesto.
- Mirror their theorem set: validity; width split into "non-private identified width + sampling term + privacy term"; ideally a **lower bound** (even a two-point argument) showing that the privacy term is needed. ICML reviewers will ask "is this tight?".
- Follow each theorem with a plain-language reading and keep a short techniques sketch in the main text.
- Analyse the naive alternative explicitly (e.g., BOX-CP's Bonferroni width growing with the number of marginals).
- Their admitted impracticality is a warning: show that our finite-sample guarantee does not cost useless width at realistic n.
