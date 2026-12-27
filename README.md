# Finite-sample certification of count targets from private marginal releases

Code and results for the paper *What Private Synthetic Data Cannot Tell You: Certified Bounds for Unmeasured Counts* by Ahmed Fouad Lagha and Imre Lendák.

A differentially private mechanism such as MST releases noisy marginal counts. Released marginals usually do not determine a count that was not released (an *unmeasured* count): they fix only an interval of possible values, the identified interval. This code certifies that interval from the noisy release alone, in finite samples and without a model of the data, and compares the certificates with the oracle direction, other valid certificates and model-based intervals. When the released tables are chosen without the data, the identified interval is the range that no valid interval can avoid.

## Method

For a direction `w` over the released cells, weak LP duality bounds the target by `w'Ax` once the exact offset `max_x (c - A'w)(x)` is folded into one released scope. Max-sum message passing on a junction tree computes that offset exactly. With Gaussian noise of known scale, the certificate is `w'y ± z σ ||w||`.

The direction is the minimum-norm optimal dual at a reference:
- **Oracle:** the reference is the true marginals. With the one-sided multiplier `z_α` this direction attains the lower bound of Theorem 2(ii); the intervals use `z_{α/2}` at each end.
- **Fission:** the reference is the projection of `f = y + τσW` onto the marginal cone, and the certificate is computed on the independent half `g = y − σW/τ`.
- **Shrink:** as fission, with `f` first shrunk toward the product of the one-way marginals that MST also releases.
- **Data-free:** the reference is the uniform distribution.

## Layout

| Path | Contents |
|---|---|
| `src/private_structural_identification/junction_tree.py` | identification LP in count form; exact max over the domain |
| `src/private_structural_identification/certificates.py` | directions, the Gaussian certificate, fission, shrinkage, the box and simultaneous baselines |
| `src/private_structural_identification/releases.py` | MST as distributed with Private-PGM (zCDP, compression, private tree), and releases of a given tree |
| `src/private_structural_identification/datasets.py` | benchmark datasets and targets |
| `tests/` | closed-form check against Dobra–Fienberg bounds; exact dual feasibility; optimality against the full-table problem; coverage; MST structure |
| `experiments/coverage.py` | coverage and width under MST releases (Table 3), or under releases of a tree chosen without the data (`--mechanism tree`, Table 2) |
| `experiments/integer_range.py` | whether datasets of whole records attain the identified interval of a tree release, for the random trees and for the trees of the planner's question |
| `experiments/analyst_example.py` | one question on NLTCS: synthetic data against the certificate, for random trees, MST and a tree built for the question |
| `experiments/table.py` | Tables 2 to 4 from the coverage results, with clustered standard errors, and the run times (Sec. 7.2) |
| `experiments/target_diagnostics.py` | Appendix upper-end efficiency, endpoint miss rates and naive reuse; width left by the tree against all two-way marginals |
| `experiments/fission_gap.py` | fission's excess split into the gap and noise terms, and the lower bound of Theorem 2 (Appendix B) |
| `experiments/boundary.py` | which cases have a zero released cell, and the excess ratios on each side (Appendix B) |
| `experiments/figures.py` | Figures 1 to 3 |
| `experiments/point_coverage.py` | how much an interval covering only the true count could save (Sec. 8.3) |
| `experiments/napsu_mq.py` | NAPSU-MQ baseline, in its own environment (`requirements-napsu.txt`) |
| `experiments/same_marginals.py` | two datasets with the same measured marginals as NLTCS and different target counts; certificates on all three (Table 5) |
| `results/` | outputs of the experiments, one folder per experiment |

## Reproduce

Setup (Python 3.11 or later with [uv](https://docs.astral.sh/uv/)):

```bash
uv sync --extra dev
data/download.sh                       # benchmark datasets, checked against data/hd-datasets.sha256
uv run pytest                          # 35 tests
export PYTHONPATH=src
```

Each result in the paper, the command that produces it, and its run time on a laptop
(coverage runs use 5 worker processes):

| Paper | Command | Time |
|---|---|---|
| Table 3, Titanic | `uv run python experiments/coverage.py results/coverage/titanic_eps1.csv titanic 1.0 300` | < 1 h |
| Table 3, NLTCS | `uv run python experiments/coverage.py results/coverage/nltcs_eps1.csv nltcs 1.0 300` | < 1 h |
| Table 3, Adult | `uv run python experiments/coverage.py results/coverage/adult_eps1.csv adult 1.0 150` | ~3 h |
| Table 3, Fire | `uv run python experiments/coverage.py results/coverage/fire_eps1.csv fire 1.0 60` | ~3 h |
| Table 3, MSNBC | `uv run python experiments/coverage.py results/coverage/msnbc_eps1.csv msnbc 1.0 30` | ~2 h |
| Table 2 (summary) | `uv run python experiments/table.py results/tree_release/*_eps1.csv` | seconds |
| Tables 3 and 4 (summary) | `uv run python experiments/table.py results/coverage/*_eps1.csv` | seconds |
| Appendix target diagnostics | `uv run python experiments/target_diagnostics.py results/target_diagnostics results/coverage/*_eps1.csv` | seconds |
| Table 6, tree against all two-way marginals | `uv run python experiments/target_diagnostics.py results/target_diagnostics results/coverage/nltcs_eps1.csv --two-way` | ~2 min |
| Figure 3, other ε | the Titanic, NLTCS (300 releases) and Adult (60) commands above with `0.3` and `3.0` in place of `1.0`, writing `*_eps0p3.csv` and `*_eps3.csv` | ~1 h each; Adult ~1–2 h |
| Figure 3, other ε, Fire and MSNBC | the Fire and MSNBC commands above with `0.3` and `3.0` in place of `1.0` and 20 releases | ~25 min each on 20 cores |
| Table 2, tree chosen without the data | `uv run python experiments/coverage.py results/tree_release/nltcs_eps1.csv nltcs 1.0 300 --mechanism tree`; likewise Titanic (300), Adult (150), Fire (60) and MSNBC (30) | < 10 min each for NLTCS and Titanic; on 24-30 cores ~45 min for Adult, ~5 min each for Fire and MSNBC |
| Sec. 7.1, whole-number range of those trees | `uv run python experiments/integer_range.py results/integer_range/tree_eps1.csv 4 results/tree_release/*_eps1.csv` | < 1 min |
| Table 7, analyst example | `uv run python experiments/analyst_example.py results/analyst_example/nltcs.csv 30 5` | ~5 min |
| Sec. 7.5, whole-number range of its trees | `uv run python experiments/integer_range.py results/integer_range/analyst_example.csv 4 results/analyst_example/nltcs.csv` | < 1 min |
| Appendix B, gap and noise terms of fission, distance to the lower bound | `uv run python experiments/fission_gap.py results/fission_gap/titanic_eps1.csv titanic 1.0 30 3`; likewise NLTCS 20, Adult 6, Fire 3, MSNBC 3 releases (last argument: worker processes) | ~1 h in all |
| Appendix B, bound of Theorem 3 on NLTCS | `uv run python experiments/fission_gap.py results/fission_gap/nltcs_theorem3.csv nltcs 1.0 20 5 100` | ~6 min |
| Appendix B, interior and boundary cases | `uv run python experiments/boundary.py results/boundary/titanic_eps1.csv results/coverage/titanic_eps1.csv titanic 1.0 4`; likewise the other datasets | 10–50 min each |
| Saving of point coverage (Sec. 8.3) | `uv run python experiments/point_coverage.py results/point_coverage/point_coverage.csv results/coverage/{titanic,nltcs,adult,fire,msnbc}_eps1.csv` | seconds |
| All figures | `uv run python experiments/figures.py results/figures` (needs LaTeX; writes each figure's values as CSV next to its PDF) | seconds |
| NAPSU-MQ on NLTCS (Sec. 7.3) | `.venv-napsu/bin/python experiments/napsu_mq.py results/napsu_mq/nltcs_eps1.csv nltcs 1.0 0 100` | ~5 h |
| Table 5, datasets D′ and D″ | `uv run python experiments/same_marginals.py results/same_marginals`, then `uv run python experiments/same_marginals.py model results/same_marginals` | ~1 min |
| Table 5, certificates | `uv run python experiments/same_marginals.py certify results/same_marginals 20` | seconds |
| Table 5, NAPSU-MQ | `.venv-napsu/bin/python experiments/napsu_mq.py results/same_marginals/napsu_nltcs.csv nltcs 1.0 0 20 --workload results/same_marginals` and the same with `napsu_upper.csv` and `--records results/same_marginals/records.csv`, and with `napsu_model.csv` and `--records results/same_marginals/records_model.csv` | ~2 h each |

The NAPSU-MQ environment is separate because twinify 2.0.0 needs older pins:

```bash
uv venv --python 3.11 .venv-napsu
uv pip install --python .venv-napsu/bin/python -r experiments/requirements-napsu.txt
```

All randomness is seeded (coverage: from the dataset name, epsilon and run index;
NAPSU-MQ: from the seed index), so reruns give the same releases. Times are approximate.
`coverage.py` saves each completed release and starts a fresh worker pool every 30 runs.
Restart an interrupted run with the same command.

The `NAIVE-REUSE`, `ONE-WAY`, `SIMULTANEOUS` and `SHRINK-3` columns of the `results/coverage/*.csv`
files (naive reuse at ε = 1 only) were added after the original runs. `--reuse-from` replays the same releases, computes only those intervals and
keeps every original column. For each dataset, with the run counts of the table above:

```bash
systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=1G \
  uv run python -u experiments/coverage.py results/coverage/nltcs_eps1.csv nltcs 1.0 300 4 \
  --reuse-from results/coverage/nltcs_eps1.csv
```

The command adds naive reuse; `--add ONE-WAY SIMULTANEOUS SHRINK-3` adds the valid
alternatives and the shrunk reference instead. `table.py` then includes the added methods, and `target_diagnostics.py` writes its interior and
boundary split to `results/target_diagnostics/naive_reuse.csv`.
