# Research plan: certifying unmeasured queries of real DP marginal releases

Written 2026-12-12. Status: **for approval. Nothing in Part C is run before approval.**

Supporting documents:
- theory drafts: `theory/01_lower_bound.md`, `theory/02_face_identification.md`
- study of public code: `.references/CODE_STUDY.md`
- paper notes: `.references/notes/`, `.references/LESSONS.md`

---

## Part A. The paper in one paragraph

Mechanisms such as MST and AIM release noisy marginals, and analysts then query synthetic data for things that were **never measured**. AIM's own paper leaves guarantees for such queries as future work (McKenna et al., VLDB 2022, p.8). Model-based intervals such as NAPSU-MQ depend on a statistical model being correct.

We certify any linear query of the **dataset**, measured or not, from the release alone:
- **Assumption-free:** the interval provably contains every value of the query that is consistent with the released marginals, with probability at least $1-\alpha$.
- **Near-optimal:** no valid method can do better than our certificate with the right directions (Theorem 1).
- **No extra data:** the right directions are learned from the release itself, by splitting its Gaussian noise into two independent parts ("data fission"), with no extra privacy cost and no extra data.

## Part B. Claims and the theory behind each

**Setting (main).**
- A Gaussian mechanism on **counts**, with per-measurement noise levels $\sigma_j$ (as in MST and AIM).
- The target is a **count of the dataset**, $c^\top x$, where $x$ is the histogram.
- The identified interval is $[\min, \max]\{c^\top x : Ax = b,\ x\ge0\}$.
- No sampling term: only the mechanism's noise is random.

**Secondary setting.** Population targets with i.i.d. sampling and non-adaptive workloads, using the existing code.

| # | Claim | Support | Status |
|---|---|---|---|
| C1 | **Validity.** Coverage $\ge1-\alpha$ for every dataset, every target and every fixed workload, in finite samples | Weak LP duality plus exact Gaussian tails | proved (old paper), to be restated in count form |
| C2 | **Validity under MST's private selection** | MST chooses its tree using only the 1-way noise. Certifying with the tree's 2-way rows, whose noise is fresh after selection (and they imply the 1-ways), is valid conditionally on the selection, hence also unconditionally | to write (short) |
| C3 | **Optimality.** For a fixed dataset, no valid method has a smaller median (or mean) excess than $z_\alpha\kappa^*$, and the oracle FACE certificate reaches it exactly | Theorem 1 of draft 1. It applies *exactly* here, since the main setting is Gaussian with no sampling term | proved; restate with per-row $\sigma_j$ |
| C4 | **Fission keeps validity.** With $W\sim N(0,\Sigma)$, $f = y+\tau W$ and $g = y - W/\tau$ are independent. Choose directions from $f$, certify on $g$ | Jointly Gaussian and uncorrelated; checked numerically | proved (standard: Leiner et al. 2023; Rasines & Young 2022) |
| C5 | **Fission finds the oracle face when the margin is large** relative to the noise in $f$, $\sqrt{1+\tau^2}\,\sigma$. A closed-form choice of $\tau$ trades this against the extra noise in $g$, $\sqrt{1+1/\tau^2}\,\sigma$ | Theorem 2 of draft 2, applied to $f$ | to prove (main new theory) |
| C6 | **Model-based intervals can fail; ours cannot.** NAPSU-MQ under-covers unmeasured cells when its maximum-entropy model is wrong | Experiment E2 | to test |

**Literature check (done Dec 12).** Searches found no paper that combines data fission or data thinning with DP releases, nor sharp LP-based partial-identification bounds for noisy DP marginals.
- Closest work: Yang, Fienberg & Rinaldo, on contingency tables, who note that the LP has many solutions, and the Census TopDown LP post-processing. Neither gives intervals or coverage.
- The search is not exhaustive; it will be repeated with Google Scholar before submission.
- **Correction to Part A:** AIM's Theorem 4 *does* bound unmeasured ("unsupported") marginals, but only those **inside the workload**. Its bound is on the whole-marginal L1 error around AIM's iterate, and it uses the exponential mechanism's guarantee. Outside the workload, AIM says (p.8): "an area for future work".
- **Precise positioning:** AIM bounds the L1 error of workload marginals. We give sharp per-query intervals for *any* linear query, inside or outside the workload, with a matching lower bound.
- **AIM's bound becomes a baseline** (AIM-UQ: cell value of the iterate ± the L1 bound) for workload targets in E5.

**Earlier note on novelty (kept for the record):** Has data fission already been used to select directions or certificates for DP releases? Literature search planned for Dec 13. If it has, we cite it and position C5 (face identification and the choice of $\tau$) as the contribution.

**Known open issue: AIM is adaptive.** Each AIM round's choice depends on earlier noisy measurements, so C2's argument does not cover AIM. Plan:
- Report AIM coverage *empirically* only.
- State this limitation plainly.
- Give full guarantees for MST and for the non-adaptive fixed-workload Gaussian mechanism (`gaussian+appgm.py` in Private-PGM).

## Part C. Experiments, with predictions written before running

**Common setup** (following AIM, VLDB 2022):
- **Datasets:** adult, salary, msnbc, fire, nltcs, titanic (hd-datasets).
- **Privacy:** $\delta=10^{-9}$, $\varepsilon\in\{0.1, 0.3, 1, 3, 10\}$, with an extra coarse sweep from 0.01 to 100 for one figure.
- **Mechanisms:** real MST code (selection and measurement, with domain compression); fixed-workload Gaussian (all 2-ways of the MST attributes, non-adaptive); AIM (E5 only).
- **Targets:** unmeasured 3-way and 2-way cells drawn from random records (seeded, as now), plus measured cells as a sanity check.
- **Repetitions:** $R=500$ mechanism runs per condition. Each run is a new selection and new noise on the same dataset. This gives coverage SE ≈ 0.01.
- **Metrics:** coverage of the identified interval and of the true value; width; **excess / lower bound** (the absolute yardstick from C3).

**Methods:**

| name | what it is |
|---|---|
| FISSION-FACE (ours, main) | directions from $f$, certified on $g$ |
| PUBLIC-FACE (ours, with public data) | directions from a public sample: a random 10% hold-out of the dataset, never used privately |
| DATA-FREE-FACE (ours, fallback) | data-free candidates |
| ORACLE-FACE | directions from the true dataset. Not a method: the reachable optimum |
| BOX, LOCAL-BOX | cell-wise Gaussian boxes, Bonferroni-corrected, then the LP |
| NAPSU-MQ | Rubin's-rules intervals from the twinify implementation (Laplace-approximation mode) |
| PGM plug-in | a point estimate, to show how often it falls outside the identified interval |

**Experiments and predictions:**

- **E1 Main table and figure.** Excess / lower bound by $\varepsilon$ and dataset.
  - *P1:* every certificate method has coverage $\ge 0.95 - 2\,\text{SE}$ in every condition.
  - *P2:* FISSION-FACE's median excess / lower bound is $\le 1.5$ for $\varepsilon\ge1$, and close to ORACLE-FACE.
  - *P3:* BOX's excess / lower bound grows with the number of measured cells (worse on adult and fire than on nltcs).
- **E2 Model-based intervals vs ours.** Coverage of the *true value*.
  - *P4:* NAPSU-MQ falls below 0.90 for unmeasured cells in at least some dataset or $\varepsilon$; ours stays $\ge0.95$.
- **E3 Wrong public data.** The public sample comes from a different subgroup (for example adult by sex or age band).
  - *P5:* validity unchanged; width loss under 25% versus correct public data.
- **E4 Ablations.**
  - The fission split $\tau$, and the predicted best $\tau$ from C5.
  - Public sample size from 100 to 5,000.
  - Each fixed sample size is compared against C5's predicted face-identification rate.
- **E5 AIM releases.** Empirical coverage and width; stated as empirical only.
- **E6 Scale and runtime.** The factored engine on adult, fire and msnbc; time per certificate.
- **E7 Population targets (secondary).** i.i.d. sampling, fixed workloads, existing code.

**Rules:**
- Predictions are kept in this file unchanged.
- All results are reported, including failed predictions.
- Settings and seeds are frozen in a config file before the main run.

## Part D. Resources and safety

- **Laptop:**
  - one heavy job at a time;
  - at most 6 workers;
  - every job runs under `systemd-run --user --scope -p MemoryMax=12G`, so only my job can be killed.
- **A cost-measuring run first:** one condition per dataset, $R=20$, to time each step. The full grid is then sized from those times, and the size is shown to you before running.
- **The full grid runs on the server** when it is back. Otherwise a reduced grid runs on the laptop overnight with the limits above.
- **NAPSU-MQ** needs twinify and its dependencies (jax, numpyro, d3p). It is installed in a **separate virtual environment**, after your approval.
- Downloaded code stays in `.references/code/` and is never modified.

## Part E. Timeline (deadline: abstract Jan 14, paper Jan 22)

| dates | work |
|---|---|
| Dec 13 | literature check (fission + DP; certificates for unmeasured queries); C2 and C4 written |
| Dec 13–16 | C5 theorem (fission face identification, choice of $\tau$); code: count-form Gaussian certificate with per-row $\sigma$, MST and fixed-workload runners, fission |
| Dec 17 | NAPSU-MQ baseline (separate environment); cost-measuring run; size the grid |
| Dec 18 | **freeze** config and predictions; start the main run (server or laptop overnight) |
| Dec 19–Jan 4 | E1–E7 analysis and figures; writing in parallel (introduction, setting, theory) |
| Jan 5–12 | full draft; internal review against `.references/LESSONS.md` |
| Jan 14 | abstract |
| Jan 15–21 | polishing, appendix proofs, reproducibility package |
| Jan 22 | submit |

## Part F. Risks and fallbacks

| risk | sign | fallback |
|---|---|---|
| Fission costs too much (the extra noise in $g$ outweighs better directions) | E4: FISSION ≥ DATA-FREE | PUBLIC-FACE becomes the main method (JAM-style framing); fission becomes an ablation |
| C5 cannot be proved cleanly | by Dec 16 | state it as a proposition with an empirical check; the paper rests on C1–C4 and C6 |
| NAPSU-MQ too slow or fragile on large domains | in the cost run | run it on nltcs, titanic and adult only; say so |
| Fission + DP is already published | Dec 13 search | cite it; contribution = optimality (C3) + face identification (C5) + experiments |
| Server unavailable | – | reduced grid ($R=200$, three datasets) on the laptop at night |

## Part G. Decisions needed from you

1. **Main setting:** Gaussian noise, count-level dataset targets, real MST releases. Laplace and population targets become secondary.
2. **Main method:** fission (no extra data), with public data as the alternative. This replaces the pilot, since a pilot needs the release to be designed in advance.
3. **Permission to install twinify** (NAPSU-MQ) in a separate environment.
