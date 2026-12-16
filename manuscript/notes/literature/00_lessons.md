# Lessons from published papers, and the experiment design they imply

> Written 2026-12-11/12, before the refactor. "Experiment 20", the pilot and BOX-CP refer to code kept at tag `pre-icml-refactor`. Papers are in `.references/` (git-ignored).

Sources: the 13 papers in this folder; per-paper notes in this folder. Quotes and page numbers are in the notes.

## 1. What convinced reviewers in these papers

| Device | Who does it | What it looks like |
|---|---|---|
| One headline figure that carries the paper | PPI (Fig. 1), betting paper, Tab-PE (XOR stress test) | The truth is shaded, a few random intervals from each method are drawn over it, and a width-vs-n panel sits alongside |
| Show the baselines failing early (page 1–2) | NAPSU-MQ (PGM-style undercoverage "even with almost no privacy", ε=100), Covington (clipping demo), Tab-PE (XOR) | The failure is visible before the method is introduced |
| Calibration plot | Ferrando, NAPSU-MQ | Observed vs nominal coverage over levels 0.5–0.99, against the diagonal, with bands |
| Normalized width | CoinPress (error relative to non-private), NAPSU (width relative to the non-DP interval), AIM ("equivalent non-private sample size") | A width the reader can interpret without context |
| Width translated into a cost | PPI (labels needed: e.g. 316 vs 799) | "How much data or privacy budget you need to decide X" |
| Sweep the factor that breaks the baselines | CoinPress (prior radius), Covington (bound looseness) | The axis chosen to reveal the competitors' weakness |
| Sanity check with the truth known | FHAIM (ε=∞), Moon | The method reduces to the exact answer in the limit |
| Generous baselines | Private-PGM, AIM | The authors' code, tuned, with settings stated in captions |
| Theory up front, short | Karwa–Vadhan, PPI | One validity theorem, a width decomposition, a lower bound, each followed by a plain-language reading |
| Honest failures and defaults | PPI, Cho–Russell | A regime where the method doesn't help, plus a default value for every setting |
| Scale | Private-PGM (domains 10^8–10^104), AIM (up to 10^20) | Never build the full joint table: work on groups of attributes (cliques); cap the junction-tree size |

Common weakness in the field: coverage claims rest on 1–20 repetitions (FHAIM: 1 seed, Tab-PE: 3, NAPSU: 20, Ferrando: 100). With 500–1000 releases and binomial bands we can be stricter than all of them.

## 2. How to position against the closest work

- **Moon (aggregate partial identification).** Same target as ours (the whole identified set from released marginals), but no DP noise. Her interval is essentially our BOX-CP baseline. Valid in finite samples only for binary outcomes with Clopper–Pearson, and her search is nonconvex. → Run a head-to-head on her design, without noise and then with DP noise.
- **Cho–Russell.** Covers a *point* in the identified set, asymptotically, after a random perturbation and a tuning parameter; no privacy noise. → One sentence in related work; borrow their degenerate stress designs.
- **AIM, uncertainty bounds (Thm 3–4).** L1 error bounds for whole marginals in the workload's closure, checked on one run. Not for arbitrary targets, and not for what the marginals leave undetermined. → Our direct "privacy-native" competitor in framing.
- **NAPSU-MQ.** States its parameters are "not identifiable" and that NA+MI "cannot guarantee confidence interval coverage if the selected queries do not contain enough information" (pp. 6, 9). → Our setting exactly; a foil to cite and possibly to test against.
- **Private-PGM / AIM / MST estimators.** On a fixed release they reduce to one estimate. → Point estimators, evaluated by whether they land inside the identified interval.

## 3. Experiment design for our paper (proposal)

E1 **Headline figure.** A real target: the identified interval shaded; about 5 random releases each for Private-PGM (point), bootstrap, ellipsoid, BOX-CP and ours; plus a width-vs-ε panel.

E2 **Failure of the baselines.** Coverage of the identified interval vs ε, including ε=100 (almost no noise). Point and plug-in methods fail even then, because the problem is identification, not noise. Add a stress test where the low-order tables look uniform (XOR/parity-type), so the truth sits at an edge of its range.

E3 **Calibration.** Observed vs nominal coverage for levels 0.5–0.99; ≥1000 releases; binomial bands; misses at the lower and upper end reported separately.

E4 **Width, across many targets.** Hundreds of targets per dataset (all unmeasured three-way cells plus random linear targets), shown as distributions of width relative to the identified interval. Fair baselines: BOX-CP, a per-cell exact interval for targets that are released cells, and BOX-CP restricted to the cells the certificate uses.

E5 **Realistic releases at scale.** The standard benchmark datasets and workloads of the marginal-release literature (AIM/MST-style), "certifying a real release". Requires the factorized (clique-based) implementation in this project's code. Report runtime vs number of attributes and clique size.

E6 **Decision cost.** The sample size or ε needed to decide a threshold question (e.g. "is the rate above 5%?"): ours vs BOX-CP. Same device as PPI's "labels needed".

E7 **Head-to-head with Moon** on her design.

E8 **Ablations and defaults.** Exact vs Chernoff noise tail, number of candidates K, α split, direction rule; a runtime table; a default for each setting.

E9 **Limits.** A regime where we don't beat BOX-CP, and a "when to use" paragraph.

Sanity check throughout: with no noise and the full population, our interval collapses to the exact identified interval.

## 4. Theory in the main text (proposal)

1. Validity theorem (short), with intuition before it.
2. Width decomposition: width ≤ identified width + reference gap + explicit sampling and privacy terms.
3. Lower bound: no valid method can do better than identified width + a margin of the same order (cleanest for Gaussian noise).
Each is followed by a one-paragraph plain reading; proofs go in the appendix.
