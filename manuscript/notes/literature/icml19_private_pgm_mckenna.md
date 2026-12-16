# Private-PGM: McKenna, Sheldon, Miklau. ICML 2019 (page numbers from arXiv 1901.09136 v1)

## 1. Claim
When noisy measurements touch only low-dimensional marginals, the estimate can be found as a graphical model. The full table is never built, so existing mechanisms become feasible on domains up to 4e104 and more accurate (p.1–2).

## 2. Theory presentation
- Light. Definitions 1–3 (DP, Laplace, graphical model). One cited theorem: maximum entropy (Thm 1, p.4).
- Algorithms 1–2 (mirror descent, accelerated dual averaging); their O(1/√t) and O(1/t²) rates are stated inline and inherited from prior work (p.5).
- Derivations, the factored-query inference algorithm, and the unknown-n case are in the supplement (App. A, B, E.1).
- Key idea, stated in prose: "a loss function will typically depend on p only through its marginals" (p.3).

## 3. Experiments
- **Datasets (Table 1, p.7):** Titanic (9 attributes, domain 3e8), Adult (15, 1e19), Loans (48, 5e80), Stroke (110, 4e104). Numerical attributes "discretized into 100 bins" (p.6).
- **Workload:** 15 random attribute triples, as 3-way marginals or prefix range queries. That gives 4.8k–362k queries.
- **Baselines:** MWEM, PrivBayes, HDMM, DualQuery, each run with and without PGM. HDMM+LLS stands in because HDMM itself cannot run. MW and LSMR appear in the scalability test.
- **Metric:** normalized L1, which is about total variation.
- **Privacy:** ε=1, plus an ε sweep on Adult (Fig. 2a). Neighbours differ by replacing a record (p.2).
- **Repetitions:** "repeat each experiment five times and report the median" (p.6). No error bars.
- **Scalability:** synthetic chain of triples, 3 to 1000 attributes. "MW and LSMR fail to scale beyond … 10 attributes … PGM easily scales to … 1000" (p.8).
- **Ablation:** L1 vs L2 loss (App. D).
- **Format:** bar charts and one line plot.

## 4. How they convince
- **Plug-in framing:** the method improves four mechanisms and is presented as a building block.
- **Feasibility contrast:** MWEM and HDMM run out of memory without PGM. A concrete trace: after 5 iterations the representation "requires more than 2 GB" (p.7).
- **Large headline factors:** 6×, 7×, 27×.
- **Honest exception:** at ε=10 "HDMM+LLS actually offers slightly lower error" (p.8).
- **States its own failure mode:** high tree-width "will have trouble scaling" (p.8).

## 5. Weaknesses a reviewer could raise
- Median of 5 runs, no dispersion shown.
- Random triples as workload; the scalability chain is built to favour PGM (admitted, p.8).
- No uncertainty: it returns one max-entropy p̂ even when p is not identified. This is our gap.
- Max-entropy is called "principled" but never checked against the truth on unmeasured queries.

## 6. Lessons for our paper
- **Never build p.** Our LP depends on p only through the marginals of the measured cliques plus the target's support. On a junction tree the local polytope is exact, so the LP has size Σ|clique|. Otherwise it is an outer relaxation that still gives valid, wider containment. (Our inference.) This is the route to 1e15–1e100 domains.
- **Reuse their datasets and protocol:** Adult and Titanic at least, plus a large-domain dataset. Fixed binning, seeded random 3-way targets.
- **Add a Fig. 2b-style plot:** solve time vs number of attributes and vs treewidth. State the treewidth limit up front.
- **Stress test:** cases where the true c'p sits at the edge of the identified set, away from the max-entropy point. There the PGM point estimate, and a bootstrap centred on it, should miss.
- Show an ε sweep with dispersion, not a median of 5.
