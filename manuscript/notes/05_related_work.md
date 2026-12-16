# Related work and how we differ (2026-12-16)

Sources: PDFs in `.references/` (git-ignored), reading notes in `literature/`; code in `.references/code/` (read-only, not run).

## Our problem in one sentence
From a noisy DP release $y = Ax + \sigma Z$ of marginal counts (with $\sigma$ known, because the mechanism is public), give an interval that contains the whole identified interval $[\min, \max\{c^\top x : Ax = b,\ x \ge 0\}]$ of an unmeasured target with probability at least $1-\alpha$, in finite samples, and as narrow as possible.

## 1. Inference on linear programs with estimated constraints (closest mathematics)

**Papers and code.**
- Fang, Santos, Shaikh & Torgovitsky, *Econometrica* 2023 (`ecta23_fang_santos_shaikh_torgovitsky.pdf`). Code: R package `lpinfer` (`code/conroylau_lpinfer`).
- Cho & Russell, *JBES* 2024 (note in `literature/`).

**What they do.**
- They test $H_0: \beta(P) = Ax$ for some $x \ge 0$, with $A$ known and $\beta$ estimated from an i.i.d. sample. This is exactly our feasibility structure.
- A confidence set for a target $\gamma = c^\top x$ comes from inverting the test, adding the row $c^\top x = \gamma$.
- The critical values come from the bootstrap. The guarantees are asymptotic and uniform, with $p^2/n \to 0$.

**Where we differ.** This section, and the risks below, decide whether the paper contributes something.

| | Fang et al. / Cho–Russell | Ours |
|---|---|---|
| Noise | sampling noise, unknown distribution, bootstrap | DP noise, known Gaussian law (the mechanism is public) |
| Guarantee | asymptotic | exact in finite samples |
| What is covered | each point of the identified set (test inversion) | the whole identified interval, jointly |
| Data needed | microdata, to resample | only the release; microdata are private |
| Optimality | none, as far as we read | lower bound $z_\alpha s \kappa^*$; the oracle attains it; fission is within $\sqrt{1+\tau^{-2}}$ |
| Mechanism | a fixed estimator | real MST: adaptive selection, compression, unknown $n$ |

**Confirmed by reading Sections 3–4 (2026-12-16).**
- **Validity (Theorem 4.2):** asymptotic and uniform over $P \in P_0$. It needs i.i.d. data (Assumption 4.2(i)), an asymptotically linear $\hat\beta$, $p^2/n \to 0$ up to logs, and a tuning sequence $\lambda_n \to 0$ that bounds the nuisance term $\sqrt n\langle A^\dagger s, A^\dagger\beta\rangle$ (eq. 26). Section 5 discusses how to choose it.
- **Critical value (Section 4.3):** an exchangeable bootstrap of the data (Assumption 4.5), with one LP per replicate.
- **Statistic:** $\ell_1$-weighted, chosen so the problem stays an LP and for the coupling arguments (pp. 14–15), not for power or width. No efficiency or optimality result appears in Sections 3–4. Power is studied only in simulations (Section 4.4.1).
- **Confidence set for a target:** obtained by inverting the test in $\gamma$ (Example 2.1, eq. 3). It therefore covers each point of the identified set, not the set jointly.
- **Adapting it to DP:** the Gaussian law that their bootstrap approximates (Theorem 4.1) is known exactly under the Gaussian mechanism, so the bootstrap can be replaced by exact draws. The $\lambda_n$ step still makes validity asymptotic.

**A consequence for our own method.** Covering the true value (one point of the identified set) is a weaker requirement than covering the whole interval.
- In econometrics the standard target is the point (Imbens & Manski 2004; Stoye 2009). When the identified interval is wide relative to the noise, each endpoint can use $z_\alpha$ instead of $z_{\alpha/2}$.
- Our certificates cover the set, at $\alpha/2$ per endpoint. In the NAPSU-MQ comparison we scored coverage of the true count, and our methods were at 0.995–0.999, above 0.95: the gap is this conservativeness.
- **Decision to take:** offer both guarantees (set and point), or state why set coverage is the right target. A point version would be narrower, and fairer when compared with NAPSU-MQ.
- **Lower bound, checked (note 01, Theorem 1, §2):** it is stated for one valid upper bound at level $\alpha$, with no notion of set or point coverage.
  - *Set coverage* certifies each endpoint at $\alpha/2$, so the cost relative to the bound is $z_{\alpha/2}/z_\alpha = 1.19$.
  - *Point coverage* uniform over where the truth lies must still cover $U$ when the truth equals $U$. So the same $z_\alpha$ bound applies, and an Imbens–Manski-type certificate (each endpoint at $\alpha$ when the interval is long) would attain it, with ratio 1.
  - This should be written as a corollary to Theorem 1, including the short-interval case, where Stoye's adjustment is needed.

**Risks.**
- A reviewer may say: "With known Gaussian noise, an LP confidence interval is easy." Our answer has to be the optimality pair (the lower bound, and fission attaining it) and the validity under a real mechanism, not the certificate itself.
- `lpinfer` accepts a user-supplied list of replicates of $\hat\beta$ (vignette, lines 387–411). Feeding it Gaussian replicates of the release gives a ready-made baseline: FSST with a parametric bootstrap. We should run it rather than argue about it. It needs R, which is not installed.

## 2. Bounds from exact marginals (the noise-free problem)

**Paper.** Dobra & Fienberg, PNAS 2000, and the 2001 summary in `sjun01_dobra_fienberg.pdf` (Theorem 1). Related: Fienberg & Slavković; Moon 2024 (note in `literature/`).

**What they do.** For decomposable models, sharp bounds on full-table cells in closed form: the upper bound is the minimum of the relevant margins; the lower bound is the maximum of 0 and the sum of the margins minus the separators. MST's tree marginals are exactly this case.

**Where we differ.**
- **Noise:** they assume exact marginals.
- **Targets:** they bound full-table cells, while our targets are low-order cells and linear functionals, which have no closed form.

**Use.**
- It's a prior result to cite.
- It gives an independent unit test: on a tree release without noise, our LP bounds for full cells must equal Theorem 1's closed form.

## 3. Valid inference from privatized data (competitors)

| Work | Guarantee | Needs | Fits our targets? | Code |
|---|---|---|---|---|
| NAPSU-MQ (Räisä et al., AISTATS 2023) | Bayesian, if the max-entropy model is right | the model | yes; it undercovers unmeasured targets (our nltcs run: 1 of 900) | `DPBayes_twinify`, `DPBayes_NAPSU-MQ-original` |
| Parametric bootstrap (Ferrando, Wang & Sheldon, AISTATS 2022) | asymptotic, if the model is right | a low-dimensional parametric model | only through a fitted PGM; same failure mode as NAPSU-MQ | `ceciliaferrando_PB-DP-CIs` (Python) |
| Repro samples (Awan & Wang, JASA) | finite-sample, if the model is right | a low-dimensional θ to search over | no: here θ would be the full joint table | `Zhanyu-Wang_…` (R) |
| AIM bounds (McKenna et al., VLDB 2022) | marginals inside the workload | — | no: outside the workload is "future work" | `ryan112358_private-pgm` |

**What separates us from this group.**
- These methods are valid only if a model of the data is correct.
- Ours assumes nothing beyond the mechanism. The cost is width, and the lower bound says how much width is unavoidable.

## 4. Tools we use (cite, do not claim)
- Data fission (Leiner et al., JASA 2023) and data thinning (Neufeld et al., JMLR 2024).
- Junction-tree LPs: the user's Thesis I work.
- zCDP conversion (Canonne, Kamath & Steinke).

## Decisions this note implies
1. **Baselines:**
   - NAPSU-MQ: the model-based family; run it in the fair setting, with the target marginal measured, as well as the unmeasured one.
   - FSST via `lpinfer` with Gaussian replicates: the LP-inference family.
   - BOX: the simple valid method.

   Ferrando and Awan–Wang go in related work only.
2. **Add the Dobra–Fienberg closed-form test** to the test suite.
3. **Framing:** the contribution is optimality and validity under real mechanisms; the certificate alone is not new enough.
4. **Read Fang et al. Sections 3–4 in full** before writing the related-work section, to confirm the "what is covered" and "optimality" rows above.
