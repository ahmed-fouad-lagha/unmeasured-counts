# TODO (as of 2026-12-12)

Laptop rules: one heavy job at a time, at most 6 workers, every job under
`systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=1G`, timing run first.

## Status
- NAPSU-MQ on nltcs, epsilon = 1, 100 releases (`results/napsu_nltcs_eps1/`, script
  `theory/napsu_intervals.py`, venv `.venv-napsu`; selection 2 rho/3 and measurement rho/3, as MST).
  - Coverage of the true count: 0.101 [0.084, 0.121]; unmeasured targets 1/900; measured (7, 9) 100/100.
  - Median width 308 vs identified interval 3650; 90% of its midpoints lie inside the identified interval.
  - Max R-hat 1.008, min ESS 513, about 2.8 min per release.
  - Our certificates (same targets, 300 MST releases): coverage of the true count 0.995 to 0.999.

## Next (in order)
0. From theory/05_related_work.md (2026-12-16):
   - Dobra-Fienberg closed-form unit test (noise-free tree release, full-table cells).
   - Read Fang et al. Sections 3-4 in full; confirm the comparison table.
   - FSST baseline via lpinfer with Gaussian replicates (needs R: ask the user before installing).
   - Before any batch: time one release with visible progress, estimate the total, tell the user.
1. NAPSU-MQ with each target's own marginal added to its queries, same budget: are the misses only
   from missing measurements?
2. Check that Rubin's rules with u = p(1 - p)/n match the NAPSU-MQ paper's interval construction.
3. Choose targets so that several are measured by the private tree (today only (7, 9) is).
4. NAPSU-MQ on titanic plus one more dataset, and at epsilon = 0.3.
5. Resume the titanic MST coverage run from its part files (the scratchpad copy may be gone; rerun if so).
6. Implement the exact projection reference (QP over clique marginals) from theory/04, PGM as ablation.
7. Timing run on the six datasets (R = 20) to size the main grid; then the Dec 17 checkpoint.
8. Dec 18: freeze the config and the predictions (P6 to P8 in theory/04); run the main study.

## Later
- E1 to E7 in RESEARCH-PLAN.md: AIM-UQ baseline, wrong-public-data shift, tau and public-size
  ablations, AIM empirical, scaling, population targets.
- Paper: keep the two coverage targets apart (identified interval vs true count).
- Paper: senior-author style, compared against `.references/`.
- Proposed sentence for the Thesis II statement in the dissertation (the user decides).
- Repeat the Scholar novelty search before submission.

## User actions
- Server availability (it gave a 502).
- OpenReview profiles by Dec 31; abstract by Jan 14; paper by Jan 22.
