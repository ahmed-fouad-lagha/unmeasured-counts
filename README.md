# Finite-sample certification of count targets from private marginal releases

> Code and results for the paper *What Private Synthetic Data Cannot Tell You: Certified Bounds for Unmeasured Counts* by Ahmed Fouad Lagha and Imre Lendák.

A differentially private mechanism such as MST releases noisy marginal counts. Released marginals usually do not determine a count that was not released (an *unmeasured* count): they fix only an interval of possible values, the identified interval. This code certifies that interval from the noisy release alone, in finite samples and without a model of the data, and compares the certificates with the oracle direction, other valid certificates and model-based intervals. When the released tables are chosen without the data, the identified interval is the range that no valid interval can avoid.

## Method

For a direction `w` over the released cells, weak LP duality bounds the target by `w'Ax` once the exact offset `max_x (c - A'w)(x)` is folded into one released scope. Max-sum message passing on a junction tree computes that offset exactly. With Gaussian noise of known scale, the certificate is `w'y ± z σ ||w||`.

The direction is the minimum-norm optimal dual at a reference:
- **Oracle:** the reference is the true marginals. With the one-sided multiplier `z_α` this direction attains the lower bound of Theorem 2(ii); the intervals use `z_{α/2}` at each end.
- **Fission:** the reference is the projection of `f = y + τσW` onto the marginal cone, and the certificate is computed on the independent half `g = y − σW/τ`.
- **Shrink:** as fission, with `f` first shrunk toward the product of the one-way marginals that MST also releases.
- **Data-free:** the reference is the uniform distribution.

## Reproduce

### Setup

Python 3.11 or later with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
data/download.sh      # the five benchmark datasets, with their checksums verified
uv run pytest         # 35 tests
```

### From the saved results

The results of every experiment are in `results/`. These commands compute the tables and figures from them in seconds, except Table 6 (about 2 minutes).

| Paper | Command |
|---|---|
| Table 2 | `uv run python experiments/table.py results/tree_release/*_eps1.csv` |
| Tables 3 and 4, run times | `uv run python experiments/table.py results/coverage/*_eps1.csv` |
| Table 6 | `uv run python experiments/target_diagnostics.py results/target_diagnostics results/coverage/nltcs_eps1.csv --two-way` |
| Tables B1 and C1 to C3 | `uv run python experiments/target_diagnostics.py results/target_diagnostics results/coverage/*_eps1.csv` |
| Figures 1 to 3 (needs LaTeX) | `uv run python experiments/figures.py results/figures` |
| Section 8.3 | `uv run python experiments/point_coverage.py results/point_coverage/point_coverage.csv results/coverage/{titanic,nltcs,adult,fire,msnbc}_eps1.csv` |

The releases behind Tables 5 and 7 are in `results/same_marginals/` and `results/analyst_example/`.

### From scratch

Write to a new folder: `coverage.py` and `napsu_mq.py` skip the releases that their output file already holds. This also lets an interrupted run resume with the same command. All releases are seeded, so a rerun repeats them. NAPSU-MQ's sampler varies slightly even with the same seed: in a check of two releases, the ends of its intervals moved by at most 54 counts, and no interval changed whether it contains the true count.

```bash
mkdir -p rerun/{coverage,tree_release,integer_range,analyst_example,fission_gap,boundary,napsu_mq}
```

**Coverage and width (Tables 2 to 4, Figures 2 and 3).** The arguments are the dataset, ε, the number of releases and the number of worker processes. For Titanic:

```bash
# tables chosen by MST
uv run python experiments/coverage.py rerun/coverage/titanic_eps1.csv titanic 1.0 300 5
# the other methods, on the same releases
uv run python experiments/coverage.py rerun/coverage/titanic_eps1.csv titanic 1.0 300 5 \
  --reuse-from rerun/coverage/titanic_eps1.csv --add NAIVE-REUSE ONE-WAY SIMULTANEOUS SHRINK-3
# tables chosen in advance
uv run python experiments/coverage.py rerun/tree_release/titanic_eps1.csv titanic 1.0 300 5 --mechanism tree
```

Number of releases for each dataset, and the time of the first command on a laptop with 5 workers:

| Dataset | MST, ε = 1 | MST, ε = 0.3 and 3 | In advance, ε = 1 | Time |
|---|---|---|---|---|
| `titanic` | 300 | 300 | 300 | < 1 h |
| `nltcs` | 300 | 300 | 300 | < 1 h |
| `adult` | 150 | 60 | 150 | ~3 h |
| `fire` | 60 | 20 | 60 | ~3 h |
| `msnbc` | 30 | 20 | 30 | ~2 h |

At ε = 0.3 and 3, name the files `*_eps0p3.csv` and `*_eps3.csv` and leave out `NAIVE-REUSE`. Use fewer workers if memory is short.

**Other experiments:**

| Paper | Command | Time |
|---|---|---|
| Section 7.1, whole-number ranges | `uv run python experiments/integer_range.py rerun/integer_range/tree_eps1.csv 4 results/tree_release/*_eps1.csv` | < 1 min |
| Table 7 | `uv run python experiments/analyst_example.py rerun/analyst_example/nltcs.csv 30 5` | ~5 min |
| Section 7.5, whole-number ranges | `uv run python experiments/integer_range.py rerun/integer_range/analyst_example.csv 4 results/analyst_example/nltcs.csv` | < 1 min |
| Appendix B, gap and noise | `uv run python experiments/fission_gap.py rerun/fission_gap/titanic_eps1.csv titanic 1.0 30 3`; NLTCS 20 releases, Adult 6, Fire 3, MSNBC 3 | ~1 h in all |
| Appendix B, bound of Theorem 3 | `uv run python experiments/fission_gap.py rerun/fission_gap/nltcs_theorem3.csv nltcs 1.0 20 5 100` | ~6 min |
| Table B1, zero released cells | `uv run python experiments/boundary.py rerun/boundary/titanic_eps1.csv results/coverage/titanic_eps1.csv titanic 1.0 4`; likewise the other datasets | 10–50 min each |

**NAPSU-MQ (Section 7.3, Table 5, Figure 1).** It needs older packages, so it has its own environment:

```bash
uv venv --python 3.11 .venv-napsu
uv pip install --python .venv-napsu/bin/python -r experiments/requirements-napsu.txt
export PYTHONPATH=src

# 100 releases of NLTCS (~5 h)
.venv-napsu/bin/python experiments/napsu_mq.py rerun/napsu_mq/nltcs_eps1.csv nltcs 1.0 0 100

# Table 5: build D′ and D″, then certify 20 releases of each dataset (~1 min)
D=rerun/same_marginals
uv run python experiments/same_marginals.py $D
uv run python experiments/same_marginals.py model $D
uv run python experiments/same_marginals.py certify $D 20

# Table 5: NAPSU-MQ on NLTCS, D′ and D″ (~2 h each)
.venv-napsu/bin/python experiments/napsu_mq.py $D/napsu_nltcs.csv nltcs 1.0 0 20 --workload $D
.venv-napsu/bin/python experiments/napsu_mq.py $D/napsu_upper.csv nltcs 1.0 0 20 --workload $D --records $D/records.csv
.venv-napsu/bin/python experiments/napsu_mq.py $D/napsu_model.csv nltcs 1.0 0 20 --workload $D --records $D/records_model.csv
```
