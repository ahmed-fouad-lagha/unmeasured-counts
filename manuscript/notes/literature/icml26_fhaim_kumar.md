# FHAIM: Kumar, Lou, Barreto, De Cock, Pentyala. ICML 2026 (PMLR 306)

## 1. Claim
AIM can be trained on fully homomorphically encrypted (CKKS) data, so the service provider sees only DP outputs. The paper reports that it "preserves the performance of AIM while maintaining feasible runtimes" (p.1).

## 2. Theory presentation
- The main text has **no numbered theorems**. It gives a system and threat model (four entities, semi-honest), three protocols as pseudocode (π_COMP, π_SELECT, π_MEASURE), and complexity in prose (depth depends only on marginal degree; O(d²ω̄²N/L)).
- Everything formal is in the appendix:
  - Thm D.1: sensitivity of the squared-L2 quality score, |α_w|(2N+1).
  - Thm D.2: expected noise penalty σ²ω_w.
  - Thm G.2: simulation-based security proof.
  - Thm G.3: DP of the server's view.
- Privacy otherwise defers to AIM ("Privacy Guarantee (McKenna et al., 2022)", p.4).

## 3. Experiments
- **Datasets (p.8, Table 3):** tiny.
  - breast-cancer: 285 rows, 10 attributes, |Ω|=598,752
  - COMPAS: 7,214 rows, 7 attributes, |Ω|=5,832
  - diabetes: 768 rows, 9 attributes, |Ω|=375,000
  - 80/20 split; Adult only as a runtime test.
- **Workload:** 1- and 2-way marginals only.
- **Baselines:** plaintext AIM with L1 and L2 scores. These isolate the effect of encryption, not compete with other mechanisms.
- **Metrics:** workload error, logistic-regression accuracy and F1.
- **Privacy:** ε ∈ {∞, 1} only. Add/remove neighbouring (p.3).
- **Repetitions:** a single seed ("random seed of 42", p.16). No error bars.
- **Format:** bar charts (Fig. 3); runtime and memory breakdowns (Fig. 4, Tables 2, 5).
- **Scalability:** Adult at ring dimension 2^17 takes 5.5 h, against 19 min in plaintext (p.9).
- **Ablations:** L1 polynomial approximation vs exact squared L2; trusted-party argmax vs scheme-switching (6.5× slower, Table 4).

## 4. How they convince
- **"First" framing** plus a comparison table against MPC and FL variants (Table 1).
- **ε=∞ as a diagnostic:** removing DP noise isolates pure approximation error (Fig. 3a), showing why L1 fails and L2 works.
- **Practicality numbers:** each iteration takes 1–2 minutes, peak memory is under 32 MB, upload size is reported.
- **Honest security caveat:** "the CKKS scheme possesses specific vulnerabilities in this decryption-feedback setting" (p.6).
- **Code is public** on GitHub.

## 5. Weaknesses a reviewer could raise
- **Sensitivity grows with N.** The squared-L2 score has sensitivity α(2N+1) (Thm D.1). Selection noise therefore grows with N, so selection may be close to random, and this is never discussed. Utility could come from the 1-way initialisation alone.
- **Thin evaluation:** one seed, two ε values, three toy datasets with domains at most 6e5, and only 2-way marginals.
- The trusted crypto-service party weakens the single-server story.

## 6. Lessons for our paper
- **Do not copy their evaluation scale.** This paper shows what ICML tolerated for a systems-first contribution. A coverage-guarantee paper will be judged on Monte Carlo rigour: many seeds, an ε grid, error bars.
- **Copy the ε=∞ diagnostic.** Run noise-free and n→∞ limits where our interval must collapse to the exact identified set [min, max]. This separates statistical width from identification width and also checks solver correctness.
- **Check every sensitivity claim end to end,** including any data-dependent tuning or score in our pipeline. A sensitivity that scales with N is the sort of thing a careful reviewer catches.
- **State the threat model and its limits up front,** as they do. For us: add/remove vs replace neighbouring, whether n is public, and Laplace vs Gaussian noise.
- **Report a runtime and memory breakdown per stage** (LP size, solve time), even if small. Reviewers read cost tables as evidence of practicality.
