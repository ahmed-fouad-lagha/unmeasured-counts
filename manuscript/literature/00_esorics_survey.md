# How ESORICS papers close to ours are written: a survey

Compiled 2026-12-17. Purpose: calibrate structure, framing and page budget for
"What Private Synthetic Data Cannot Tell You: Optimal Certificates for
Unmeasured Counts" (ESORICS 2027).

## How the papers were found and checked

- DBLP blocked scripted access (bot check), and Springer search redirects to a
  login. Venue membership was therefore checked through Crossref instead: we
  pulled every `book-chapter` whose container title contains "ESORICS"
  (2019–2026, about 730 main-conference chapters) and filtered the titles. A
  paper is listed as ESORICS only if Crossref gives its container as
  "Computer Security – ESORICS <year>", not "… International Workshops".
- **The ESORICS set is thin for our topic.** Over 2019–2026 there is no ESORICS
  paper on DP marginal-based synthetic data (MST/AIM/PGM), DP confidence
  intervals or partial identification. The closest are papers on DP
  multidimensional data release, privacy evaluation of synthetic data, and LDP
  estimation. Two USENIX Security papers are added and marked.
- The PDFs are the authors' arXiv versions, saved in `.references/esorics/`.
  The page counts below are for those versions. Where an arXiv version uses a
  non-LNCS layout (ACM or USENIX), that is noted. The published LNCS page ranges
  come from Crossref.
- Most per-paper fields were extracted with help from sub-agents reading the
  PDF text. I spot-checked the key claims against the text: PGLP's "proofs
  deferred to a full version", the LSH paper's "all proofs in Appendix B",
  Annamalai's 500 repetitions, Balioglu's "10 experiments", and Meeus's
  "Threat Model." paragraph. Anything marked *inference* is my judgement, not
  something the paper states.

## Venue rules (ESORICS 2026 CFP; the 2027 CFP was not yet online)

Checked on the official ESORICS 2026 call-for-papers page
(sites.google.com/di.uniroma1.it/esorics2026/call-for/papers):

- "at most 16 pages (using 10-point font), excluding the bibliography and
  well-marked appendices, **and at most 20 pages total**."
- "do not move substantial sections of the paper to the appendix";
  "Committee members are not required to read the appendices, so the paper
  should be intelligible without them."
- Single-blind; submissions are not anonymous.
- The CFP has no ethics or artifact requirement.

**Consequence for us:** the budget is not "16 pages + unlimited appendices".
References and appendices together get **at most 4 pages**. Long proofs must
go to an arXiv full version that the paper cites, which is what PGLP did. The
published papers below run 19–22 LNCS pages including references.

---

## Paper list

| # | Paper | Venue | Priority | Full text read |
|---|---|---|---|---|
| 1 | Laouir & Imine, RIPOST | ESORICS 2025 | a | yes (ACM-format preprint) |
| 2 | Yao et al., The DCR Delusion | ESORICS 2025 | a/b | yes (two-column preprint) |
| 3 | Meeus et al., Achilles' Heels | ESORICS 2023 | a/b | yes (LNCS) |
| 4 | Guner & Gursoy, Markov chains under LDP | ESORICS 2023 | a | **abstract only** |
| 5 | Balioglu et al., Don't Hash Me Like That | ESORICS 2025 | b/c | yes (LNCS) |
| 6 | Fernandes et al., LSH with extended DP | ESORICS 2021 | c | yes (LNCS) |
| 7 | Cao et al., PGLP | ESORICS 2020 | c | yes (LNCS) |
| 8 | Holohan & Braghin, Secure random sampling in DP | ESORICS 2021 | b/c | yes (ACM-format preprint) |
| 9 | Pardo et al., Privug | ESORICS 2021 | b | yes (LNCS) |
| 10 | Annamalai et al., Linear reconstruction vs synthetic data | **not ESORICS** (USENIX Sec 2024) | a/c | yes |
| 11 | Stadler et al., Synthetic data: anonymisation groundhog day | **not ESORICS** (USENIX Sec 2022) | a/b | yes |

Other ESORICS chapters that were verified but not analysed, as possible
citations: Korichi, Desharnais, Gambs & Tawbi, "Privacy-Preserving Trajectory
Data Publication via Differentially-Private Representation Learning", ESORICS
2025, doi:10.1007/978-3-032-07901-5_12 (no open PDF found). Li et al.,
"Item-Oriented Personalized LDP for Discrete Distribution Estimation", ESORICS
2023, doi:10.1007/978-3-031-51476-0_22. Guner, Khodaie & Gursoy, "Feature
Selection from Multidimensional Data under LDP", ESORICS 2026,
doi:10.1007/978-3-032-38695-3_8. Jebreel, Sánchez & Domingo-Ferrer, "A
Critical Review on the Effectiveness and Privacy Threats of Membership
Inference Attacks", ESORICS 2026, doi:10.1007/978-3-032-38695-3_3. Garg,
Neunhoeffer, Drechsler & Torra, "Using Prior Knowledge to Improve GANs for
Tabular Data Without Compromising Privacy", **ESORICS 2025 workshops**,
doi:10.1007/978-3-032-16089-8_10.

---

### 1. RIPOST: Two-Phase Private Decomposition for Multidimensional Data (ESORICS 2025)

- **Citation:** A. E. Laouir, A. Imine. ESORICS 2025, LNCS, pp. 274–293.
  doi:10.1007/978-3-032-07901-5_14. Open PDF: arXiv:2502.10207
  (`2025_laouir_ripost.pdf`). Code: github.com/AlaEddineLaouir/RIPOST.
- **Relevance:** This is the only recent ESORICS paper on releasing a DP view of
  multidimensional tabular data that analysts then query. It evaluates on
  **Fire** and **Adult**, two of our datasets, and its baselines include
  PrivBayes, HDMM and DAWA. It shows that ESORICS accepts DP data-release work.
- **Structure** (13 two-column pages, so not LNCS):
  1. Introduction
  2. Related Works
  3. Preliminaries
  4. Problem Statement
  5. Proposed Algorithm
  6. Experiments (setup, performance, hyperparameters)
  7. Discussion
  8. Conclusion

  No appendix. Pages: intro about 1.3, related work 1, preliminaries 1, problem
  statement 1.5, method 3.5, experiments 3.5, discussion 0.7.
- **Motivation:** utility-first. There is no threat model, adversary or
  stakeholder; privacy is motivated generically ("plausible deniability").
- **Contributions:** a run-in "Our Contributions." paragraph in prose. A
  headline table in the introduction (Table 1) gives the average R-RMSE ratio
  against four competitors (×1.47 to ×62). There is an explicit "Roadmap."
  paragraph.
- **Theorems:** definitions and composition theorems are cited background. The
  one new result (Theorem 5.1, sensitivity) has its proof inline. The overall
  ε-DP guarantee is an unnumbered derivation in §5.4. No appendix.
- **Experiments:**
  - Datasets: Adult, Fire, Gowalla and Jm1, with thousands of queries per
    workload.
  - Baselines: Identity, HDPView, PrivTree, HDMM, DAWA, PrivBayes and P3GM.
  - One setting, ε = 0.1.
  - Results are averaged over tensors and workloads; no repetition count and no
    error bars. Metric: RMSE relative to RIPOST.
  - Extra results are left in the GitHub repository "due to space limitations".
- **To adopt:** the §4 "Problem Statement" diagnoses empirically why existing
  methods fail before the new method is introduced. Our equivalent is the
  identical-release pair of datasets plus NAPSU-MQ's undercoverage, shown
  before the certificates. **Do not copy** the missing threat model and the
  missing variance reporting.

### 2. The DCR Delusion: Measuring the Privacy Risk of Synthetic Data (ESORICS 2025)

- **Citation:** Z. Yao, N. Krčo, G. Ganev, Y.-A. de Montjoye. ESORICS 2025,
  LNCS, pp. 469–487. doi:10.1007/978-3-032-07884-1_24. Open PDF:
  arXiv:2505.01524 (`2025_yao_dcr.pdf`).
- **Relevance:** Its thesis is the closest to ours. It argues that a number
  practitioners read off synthetic data (the DCR "privacy" test) gives false
  assurance. Ours argues the same for unmeasured counts and utility.
- **Structure** (14 two-column pages):
  1. Introduction
  2. Preliminaries
  3. Privacy Evaluation Techniques (DCR; membership inference attacks)
  4. Experimental Setup
  5. Results (5.1–5.5, ending with a single-record case study)
  6. Related Work
  7. Discussion & Conclusion

  No appendix. Pages: intro about 1.5, definitions 2.5, experiments 4.5,
  related work 1.
- **Motivation:** no threat-model section; the membership-inference game is
  described in §3.2. The stakeholders are practitioners, industry products and
  claims of legal anonymity. "…making them unreliable for verifying privacy of
  synthetic data for release."
- **Contributions:** a run-in "Contribution." paragraph in prose ("First…
  Second… Finally"), about 4 points, each quantified ("more than 10,000
  datasets", "AUC > 0.8"). No roadmap.
- **Theorems:** none. The tests are defined as display equations.
- **Experiments:**
  - Datasets: Adult, Bank, UK Census, Berka.
  - Generators: IndHist, BayNet, CTGAN, TabDDPM, ClavaDDPM.
  - Attack scale: 1000 shadow models; 500 synthetic datasets for each of 100
    target records.
  - Uncertainty is shown as distributions (per-record plots, histograms) and a
    correlation table; no error bars or CIs.
- **To adopt:** §5.5 ends the results with **one worked record**: the most
  vulnerable record, the only "Holland-Netherlands" value in Adult. It shows
  mechanistically why the metric misses the leak. Our identical-release dataset
  pair can play the same role.

### 3. Achilles' Heels: Vulnerable Record Identification in Synthetic Data Publishing (ESORICS 2023)

- **Citation:** M. Meeus, F. Guépin, A.-M. Creţu, Y.-A. de Montjoye. ESORICS
  2023, LNCS 14345, pp. 380–399. doi:10.1007/978-3-031-51476-0_19. Open PDF:
  arXiv:2306.10308 (`2023_meeus_achilles.pdf`).
- **Relevance:** A synthetic-data privacy paper in LNCS format, published at
  ESORICS. It is the best template for the length and section balance of an
  empirical synthetic-data paper there.
- **Structure** (20 LNCS pages: body to p15, references p16–18, appendix
  p19–20):
  1. Introduction (2 pages)
  2. Background: synthetic data generation, DP, MIAs (2)
  3. Related Works (1)
  4. Identifying Vulnerable Records (2)
  5. Experimental Setup (2.5)
  6. Results (3.5)
  7. Discussion, with a Future Work paragraph (1)
  8. Conclusion
  - Appendix A
- **Motivation:** explicit. §2.1 opens "We consider an entity (e.g., a
  company) that wants to give a third-party access to a private dataset." §2.3
  has run-in "Threat Model." and "Privacy Game." paragraphs. Regulators and the
  GDPR are invoked in the introduction, discussion and conclusion.
- **Contributions:** a run-in "Contribution." paragraph in prose with numbers
  (+7.2 p.p.). It closes with a two-item inline list of who benefits:
  (1) researchers, (2) practitioners. No roadmap.
- **Theorems:** two definitions (ε-DP, vulnerability score); no theorems.
- **Experiments:**
  - Datasets: UK Census, Adult.
  - Generators: SynthPop, BayNet, PrivBayes at several ε.
  - Baselines: random, rare-value, log-likelihood.
  - Scale: 10 targets, 4000 shadow datasets, 200 test datasets.
  - Uncertainty: **mean ± std** over the targets in Tables 2–3 and the figures.
- **To adopt:** the stakeholder sentence at the start of the background. Our
  version: "a statistical agency releases MST synthetic data; an analyst reads
  a three-way count from it." The introduction also turns the problem into a
  concrete practical cost ("up to 250 days of compute").

### 4. Learning Markov Chain Models from Sequential Data under LDP (ESORICS 2023) — abstract only

- **Citation:** E. Guner, M. E. Gursoy. ESORICS 2023, LNCS 14345,
  pp. 359–379. doi:10.1007/978-3-031-51476-0_18. **No open PDF found**; the
  Koç University repository lists the full text as unavailable.
- **Relevance (from the abstract):** a DP system ("Prima") in which users
  perturb their sequences locally, the server estimates Markov transition
  probabilities, and synthetic sequences can then be generated. This is a
  model-based release of the "fit a model, read quantities from it" kind.
- **All other fields:** not read; unavailable without Springer access.

### 5. Don't Hash Me Like That: Exposing and Mitigating Hash-Induced Unfairness in LDP (ESORICS 2025)

- **Citation:** B. K. Balioglu, A. Khodaie, M. E. Gursoy. ESORICS 2025, LNCS,
  pp. 22–42. doi:10.1007/978-3-032-07901-5_2. Open PDF: arXiv:2506.20290
  (`2025_balioglu_hash.pdf`).
- **Relevance:** a recent ESORICS DP paper built as "expose the problem, then
  fix it". Its message is that users assumed equal under the same ε are not
  equal, which parallels our point that synthetic counts that look equal are
  not.
- **Structure** (20 LNCS pages: body to p16, references p17–18, appendix
  p18–20):
  1. Introduction (1.5)
  2. Background: LDP, Bayesian inference attack, maximal-gain attack (4)
  3. Exposing Hash-Induced Unfairness (4)
  4. F-OLH: intuition, formalization, results, time cost (5)
  5. Related Work (1.3)
  6. Conclusion
  - Appendices A–B (2.5)
- **Motivation:** no section titled threat model. The adversaries (a Bayesian
  inference attacker; poisoning users) are defined in §2.2–2.3, and the
  untrusted collector in §1 and §2.1.
- **Contributions:** "Contributions. In summary, our main contributions
  include:" followed by **3 bullets**. No roadmap.
- **Theorems:** one definition; algorithm boxes; no theorems.
- **Experiments:**
  - Datasets: Adult, BMS-POS, Kosarak, plus synthetic Gaussian and Uniform.
  - ε ∈ {0.5, 2, 3}.
  - "average results from 10 experiments"; no error bars.
  - Multi-panel line plots.
- **To adopt:** §4 is split into **Intuition** (which ties the fix to the
  observed failure) and **Formalization**, and an appendix tells practitioners
  how to choose the threshold. We could do the same: intuition for why a fixed
  direction makes the certificate valid, then the dual-LP formalization, then
  guidance on choosing the fission split.

### 6. Locality Sensitive Hashing with Extended Differential Privacy (ESORICS 2021)

- **Citation:** N. Fernandes, Y. Kawamoto, T. Murakami. ESORICS 2021, LNCS
  12973, pp. 563–583. doi:10.1007/978-3-030-88428-4_28. Open PDF:
  arXiv:2010.09393 (`2021_fernandes_lsh.pdf`).
- **Relevance:** the clearest ESORICS example of a **theory-first DP paper**
  that combines a negative result with a mechanism, guarantees and experiments.
  Its proof placement is the model we need.
- **Structure** (24 LNCS pages: body to p16, references p17–19, appendix
  p19–24):
  1. Introduction (2.5)
  2. Related Work (2)
  3. Preliminaries (2)
  4. Privacy Properties of LSH, a **negative result** (1)
  5. LSH-based Privacy Mechanisms
  6. Privacy Analyses (§§5–6 together about 4)
  7. Experimental Evaluation (4)
  8. Conclusion
  - Appendix A: budget table
  - Appendix B: proofs (5)
- **Motivation:** a local model with a data collector. Adversarial reasoning is
  given by a counterexample in §4 rather than a named threat-model section.
  "…could, in some situations, result in complete privacy collapse for the
  individual."
- **Contributions:** "Contributions." with **2 dense bullets** (theory;
  experiments), followed immediately by "All proofs on the technical results can
  be found in Appendix B."
- **Theorems:** 10 definitions, Propositions 1–6 and Theorem 1 are stated in the
  body **without proofs or sketches**. Appendix B restates each one and proves
  it, with auxiliary Lemmas 1–6. Note: with the 2026 rule of 20 pages total,
  this 24-page arXiv version would not fit. The LNCS version is 21 pages
  (563–583), so the proofs were probably shortened (*inference*).
- **Experiments:**
  - Datasets: MovieLens 25M, Foursquare; 1000 users.
  - Baselines: vanilla LSH, LapLSH. RAPPOR is excluded by argument in §7.4.
  - No repetitions or uncertainty reported.
  - A data plot is used to justify the parameter choice.
- **To adopt:** a **short negative-result section** before the method, with a
  minimal worked example of why the naive approach fails. Our version: the
  impossibility theorem with the identical-release dataset pair as its
  illustration. Also adopt the single sentence pointing to where all proofs
  are.

### 7. PGLP: Customizable and Rigorous Location Privacy through Policy Graph (ESORICS 2020)

- **Citation:** Y. Cao, Y. Xiao, S. Takagi, L. Xiong, M. Yoshikawa, Y. Shen,
  J. Liu, H. Jin, X. Xu. ESORICS 2020, LNCS 12308, pp. 655–676.
  doi:10.1007/978-3-030-58951-6_32. Open PDF: arXiv:2005.01263
  (`2020_cao_pglp.pdf`).
- **Relevance:** the most **theorem-dense** paper in the set: a new privacy
  notion with mechanisms, composition and an HMM release. It shows how ESORICS
  handled many theorems under the page limit.
- **Structure** (20 LNCS pages: body to p16, references p17–19, appendix
  p19–20):
  1. Introduction (3.5), with 1.1 Contributions
  2. Preliminaries: data model, problem statement with adversarial model (1)
  3. Policy-graph location privacy
  4. Constrained domain
  5. Trace release (§§3–5 together about 8)
  6. Experiments (3)
  7. Conclusion
  - Appendices A–B
  - **Appendix C: Related Work** (1 page, moved to the appendix)
- **Motivation:** an explicit "Adversarial Model" paragraph in §2.2: "We assume
  that the attackers know the user's mobility pattern modeled by Markov chain."
  The introduction motivates with use cases (weather apps, points of interest,
  COVID crowd monitoring).
- **Contributions:** a subsection "1.1 Contributions" with four paragraphs
  (First… Finally). Before it, three bulleted research questions each map to a
  section, which acts as a roadmap.
- **Theorems:** 13 definitions, 2 lemmas and 7 theorems in the body, with
  **no proofs**: "We defer the proofs of the theorems to a full version because
  of space limitation". One-line justifications are given instead.
- **Experiments:**
  - Datasets: Geolife, Gowalla, Peopleflow.
  - 200 runs, averaged; no error bars.
  - Line plots of error against ε.
  - Code on GitHub.
- **To adopt:** given the 20-page cap, follow **PGLP's model**: theorems in the
  body, short proof ideas inline, full proofs in a cited arXiv version. Also
  turn each use case named in the introduction into a specific experimental
  configuration with its own metric.

### 8. Secure Random Sampling in Differential Privacy (ESORICS 2021)

- **Citation:** N. Holohan, S. Braghin. ESORICS 2021, LNCS 12973,
  pp. 523–542. doi:10.1007/978-3-030-88428-4_26. Open PDF: arXiv:2107.10138
  (`2021_holohan_sampling.pdf`).
- **Relevance:** a DP paper with propositions and a theorem whose security
  argument is about **what an attacker can infer from released noisy values**.
  It is short on experiments.
- **Structure** (15 single-column ACM pages):
  1. Introduction
  2. Background (attacks on floating-point noise)
  3. General Principles (numbered assumptions)
  4. Divisibility of distributions (theory)
  5. Sampling implementations
  6. Attack complexity
  7. Related Work
  8. Conclusion
  - Appendices: formulas, code
- **Motivation:** **numbered Assumptions 1–3** serve as the threat model, each
  justified in one line ("…we cannot achieve security of random number
  generation through obscurity").
- **Contributions:** stated in prose only; there is a roadmap paragraph.
- **Theorems:** Propositions, Corollaries and Theorem 5.1, all with **short
  proofs in the body**.
- **Experiments:** timing only (5,000,000 runs) plus an analytic attack cost.
  The method was adopted into IBM's diffprivlib.
- **To adopt:** calibrate the security parameter against a reference readers
  already trust; the authors match the attacker's search space to AES-128/192/256
  key sizes. Our analogue: report ρ or ε at the values used by real deployments
  (for example the NIST CRC and Census-style settings) and state the fission
  cost in plain terms.

### 9. Privug: Using Probabilistic Programming for Quantifying Leakage in Privacy Risk Analysis (ESORICS 2021)

- **Citation:** R. Pardo, W. Rafnsson, C. W. Probst, A. Wąsowski. ESORICS 2021,
  LNCS 12973, pp. 417–438. doi:10.1007/978-3-030-88428-4_21. Open PDF:
  arXiv:2011.08742 (`2021_pardo_privug.pdf`).
- **Relevance:** quantifies **what an attacker can infer from a released
  aggregate**, including a DP mean. It is the inference counterpart of our
  identification question, from the verification and risk-analysis side.
- **Structure** (24 LNCS pages):
  1. Introduction (2)
  2. Overview: worked example and threat model (1)
  3. Privug, a 5-step method (5)
  4. Evaluation as RQ1–RQ3 (8)
  5. Related Work and Concluding Remarks (2)
  - Appendix: semantics (3)
- **Motivation:** an explicit threat model in §2: "an information theoretical
  attacker has some prior knowledge about the input, has access to the program
  code, and observes the output". Named attacker profiles appear in §3.
- **Contributions:** "Our contributions include:" with a **numbered list of 3**
  (method, implementation, evaluation). Code and data are released (Bitbucket),
  as stated at the end of the introduction.
- **Theorems:** no numbered theorems; the formalism is inline.
- **Experiments:**
  - Case-study programs, synthetic programs for scaling, and pen-and-paper
    ground truth.
  - Baseline: LeakWatch.
  - Convergence and runtime plots.
  - Explicit caveat: "results … depend on the choice of prior".
- **To adopt:** **research-question-driven evaluation.** Each RQ heading states
  its purpose and closes with a one-line "In summary" answer. Also a
  feature-comparison table against related tools in Related Work.

### 10. (not ESORICS) A Linear Reconstruction Approach for Attribute Inference Attacks against Synthetic Data (USENIX Security 2024)

- **Citation:** M. S. M. S. Annamalai, A. Gadotti, L. Rocher. USENIX Security
  2024, pp. 2351–2368.
  usenix.org/conference/usenixsecurity24/presentation/annamalai-linear. Open
  PDF: arXiv:2301.10053 (`2024_annamalai_linear.pdf`, an extended version).
- **Relevance:** **technically closest.** It reads 3-way marginal answers off
  synthetic data (including RAP and PrivBayes) and solves an **LP with
  [0,1]-relaxed secret variables** to reconstruct them. It uses ACS and **Fire**.
  It is the attack-side mirror of our LP-over-measured-marginals certificate,
  and we should cite it and set our work against it.
- **Structure** (two-column USENIX):
  1. Introduction (2)
  2. Related Work (1)
  3. Preliminaries
  4. Attacks: privacy game, linear reconstruction (§§3–4 together about 3)
  5. Evaluation Framework (1.5)
  6. Results (6)
  7. Discussion: six subsections defending each assumption (1.5)
  8. Conclusion
  - Appendices A–H
- **Motivation:** an explicit "Threat model." paragraph and a numbered
  Challenger/Adversary game (Steps 1–6). **Table 1** lists every symbol with a
  "Known to Adv ✓/✗" column.
- **Contributions:** a "Contributions." paragraph with a **numbered list of 5**,
  each with a headline number (94.8% vs a 50% baseline).
- **Theorems:** definitions only.
- **Experiments:**
  - **500 repetitions of the game.**
  - Results reported as **mean ± s.d.**; comparisons stated as "within 2 standard
    deviations".
  - Plots of accuracy against synthetic data size and ε, plus a runtime table
    (Gurobi, under 5 minutes in almost all settings).
  - Code on GitHub.
- **To adopt:** the "who knows what" notation table. Ours would have columns
  for curator, analyst/adversary and public, with rows for the confidential
  data D, the measured marginals, the noisy answers, the noise scale and the
  synthetic data. Also adopt a "Discussion" made of short subsections, each
  defending one assumption.

### 11. (not ESORICS) Synthetic Data – Anonymisation Groundhog Day (USENIX Security 2022)

- **Citation:** T. Stadler, B. Oprisanu, C. Troncoso. USENIX Security 2022.
  usenix.org/conference/usenixsecurity22/presentation/stadler. Open PDF:
  arXiv:2011.07018 (`2022_stadler_groundhog.pdf`).
- **Relevance:** the canonical security-venue paper arguing that synthetic data
  gives a false sense of protection, including for DP generators. Our paper
  makes the utility-side version of that argument.
- **Structure** (19 two-column pages):
  1. Introduction
  2. Synthetic data and generative models
  3. Quantifying the privacy gain
  4. Linkability
  5. Does DP synthetic data…?
  6. Privacy–utility trade-off
  7. Key takeaways
  - Appendix

  There is no standalone related-work section; run-in "Related work."
  paragraphs sit inside the sections.
- **Motivation:** strong. There is a data holder, an adversary and a
  challenger, and the games are drawn as figure boxes. "we hence assume that
  the adversary only has access to a synthetic dataset…"
- **Contributions:** "Contributions." with roman-numeral items (I)–(IV); (IV)
  is the open-source framework.
- **Theorems:** none. It cites the bound Adv ≤ e^ε − 1 to interpret its DP
  results.
- **Experiments:**
  - Datasets: Adult, Texas Hospital.
  - Generators: five, including PrivBayes and PATE-GAN.
  - Error bars show the standard deviation.
  - It found that existing DP implementations violate DP and provided fixed
    versions.
- **To adopt:** each experiment section **ends with a run-in "Conclusions."
  paragraph** written as a consequence for the data holder. A final "Key
  takeaways" section collects them.

---

## Synthesis

**Common structure (what I read).** Every paper follows Intro → Background or
Preliminaries → (problem or negative result) → Method → Experiments → Related
Work → Conclusion. Related work placement is split: late (after the
experiments) in DCR, Balioglu, Holohan and Privug; early (Section 2 or 3) in
RIPOST, Achilles' Heels, LSH and Annamalai; in the appendix in PGLP; and
spread through the sections in Stadler. Contributions are
almost always flagged by a run-in "Contribution(s)." paragraph. Five of the ten
full-text papers use bullets or a numbered list (Balioglu, LSH, Privug,
Annamalai, Stadler), four use prose (RIPOST, DCR, Achilles' Heels, Holohan),
and PGLP has a subsection heading. Most
contributions carry a number. Roadmap paragraphs are rare (RIPOST, Holohan).
Published LNCS lengths are 19–22 pages including references.

**What ESORICS reviewers appear to expect (*inference* from the accepted set
and the CFP):**

- **Threat model or stakeholder.** It is not mandatory: RIPOST and LSH have
  none. But every paper with a security argument names who is harmed and who
  observes what, usually as a run-in "Threat Model." or "Adversarial Model."
  paragraph inside the background section, not as its own section.
- **Theory.** Theorem-heavy papers state results in the body and push proofs
  out of the 16 pages: to an appendix (LSH) or to a full version (PGLP). Under
  the current 20-page total cap, the full-version route is the safe one.
- **Uncertainty.** Reporting is weak across the venue. Only Achilles' Heels and
  the two USENIX papers report std. Reporting Monte Carlo coverage with binomial
  CIs would put us above the norm.
- **Code.** Code or an artifact is released by 4 of the 8 ESORICS
  papers read in full (RIPOST, PGLP, Privug, Holohan via diffprivlib) and by
  both USENIX papers, usually as a footnote URL. The CFP does not require it.
- **Ethics.** No ESORICS paper here has an ethics section, and the CFP does not
  ask for one. A short "Responsible use" sentence suffices for public benchmark
  data.
- **Practical guidance.** This is valued: an appendix on choosing a parameter
  (Balioglu), recommendations to practitioners (DCR, Achilles' Heels,
  Groundhog).

**Recommended outline for our paper (16 pages of body LNCS; at most 4 pages for
references plus appendix):**

| § | Content | Pages |
|---|---|---|
| 1 | Introduction: a concrete opening (an analyst reads a 3-way count from MST synthetic data); the problem; a run-in **"Contributions."** paragraph with 3 numbered items, each with a headline number; no roadmap | 2.0 |
| 2 | Setting & threat model: curator / analyst / public; who knows what (Annamalai-style table); measured marginals, noise model, target count; one run-in **"Threat model."** paragraph (false certainty about unmeasured counts) | 1.5 |
| 3 | What the release cannot tell you: identified interval, impossibility theorem, noise lower bound; the identical-release dataset pair as the worked example (LSH §4 / DCR §5.5 style) | 2.5 |
| 4 | Certificates: intuition, then the dual-LP formalization (Balioglu-style split); validity theorem; data-fission direction choice and its cost; a one-line proof idea after each theorem | 3.0 |
| 5 | Experiments as RQ1–RQ3 (Privug style): RQ1 coverage at the nominal level; RQ2 width against the oracle optimum; RQ3 NAPSU-MQ and other model-based baselines (undercoverage). Real MST; five datasets; repetitions stated; binomial CIs on coverage. Each RQ ends with an "In summary"/"Conclusions." sentence | 4.0 |
| 6 | Discussion: guidance for agencies and analysts (what to publish alongside synthetic data); limitations as short paragraphs each defending one assumption (Annamalai style) | 1.5 |
| 7 | Related work (DP synthetic data; DP inference and CIs; partial identification; reconstruction and attacks on marginals, citing Annamalai, Stadler, DCR and Achilles' Heels) | 1.0 |
| 8 | Conclusion | 0.5 |
| — | References (about 2.5 pages) + Appendix (about 1.5 pages: proof of the main theorem or extra tables); remaining proofs in the cited arXiv full version | ≤ 4 |

**Top recommendations:**

1. **Plan for 20 pages total.** The ESORICS 2026 rule is 16 pages of body and
   at most 20 including references and appendices, and the appendix is
   optional reading. Keep every theorem statement and proof idea in the body
   and put full proofs in an arXiv full version (the PGLP approach). Check the
   ESORICS 2027 CFP when it appears.
2. **Add an explicit stakeholder and threat-model paragraph** in §2: who
   releases, who reads counts, what each party knows, shown as a "who knows
   what" table. Frame the harm as false certainty in decisions made from
   synthetic data (Achilles' Heels, Annamalai, Groundhog).
3. **Put the impossibility result early as a negative result**, illustrated by
   the identical-release dataset pair, before the certificates (LSH §4; DCR's
   single-record case study).
4. **Structure the experiments as research questions** with one-sentence
   answers (Privug, Groundhog's "Conclusions."). Report coverage with binomial
   CIs and state the number of repetitions; that is above the venue's norm.
5. **Position against Annamalai et al. (USENIX Sec 2024)** and the
   synthetic-data privacy-evaluation line (DCR Delusion, Achilles' Heels,
   Groundhog). They use LPs over marginals to attack synthetic data; we use LPs
   over measured marginals to certify what synthetic data can and cannot
   support. Release code as a footnote URL. Close with explicit guidance for
   data agencies.
