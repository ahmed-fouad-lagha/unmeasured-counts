# Finite-sample certification of count targets from private marginal releases

> Code and results for the paper *What Private Synthetic Data Cannot Tell You: Certified Bounds for Unmeasured Counts* by Ahmed Fouad Lagha and Imre Lendák.

A differentially private mechanism such as MST releases noisy marginal counts. Released marginals usually do not determine a count that was not released (an *unmeasured* count): they fix only an interval of possible values, the identified interval. This code certifies that interval from the noisy release alone, in finite samples and without a model of the data, and compares the certificates with the oracle direction, simple bounds in closed form, other valid certificates and model-based intervals. When the released tables are chosen without the data, the identified interval is the range that no valid interval can avoid.

## Method

For a direction `w` over the released cells, weak LP duality bounds the target by `w'Ax` once the exact offset `max_x (c - A'w)(x)` is folded into one released scope. Max-sum message passing on a junction tree computes that offset exactly. With Gaussian noise of known scale, the certificate is `w'y ± z σ ||w||`.

The direction is the minimum-norm optimal dual at a reference:
- **Oracle:** the reference is the true marginals. With the one-sided multiplier `z_α` this direction attains the lower bound of Theorem 2(ii); the intervals use `z_{α/2}` at each end.
- **Fission:** the reference is the projection of `f = y + τσW` onto the marginal cone, and the certificate is computed on the independent half `g = y − σW/τ`.
- **Shrink:** as fission, with `f` first shrunk toward the product of the one-way marginals that MST also releases.
- **Data-free:** the reference is the uniform distribution.

Every direction is chosen over all released tables. A target whose junction tree has more than 100,000 cells is skipped and recorded as such.

`FRECHET` is the simple bound: it bounds the target in closed form by the released counts inside it (its released pairs, and the one-way counts of its other attributes) and solves no linear program. MST also releases a one-way log and chooses its tables from it, so the two logs are not pooled: each gives an interval at `α/2`, and `FRECHET` is their intersection.

`COMBINED`, the interval we recommend, is the intersection of `FRECHET` and an optimized certificate, each at `α/2`: shrink when MST chooses the tables, fission when they are chosen in advance. If the two intervals do not overlap, at least one of them has missed, and the case counts as a miss.

## Use it on your own release

A release is a JSON file with the noisy counts, their noise level and a seed for the random split; [`published.py`](src/unmeasured_counts/published.py) describes the format. An agency writes the file:

```python
import json
import numpy as np
from unmeasured_counts import datasets
from unmeasured_counts.published import PublishedRelease
from unmeasured_counts.releases import run_mst

data = datasets.load("nltcs")
names = json.loads((datasets.DATA_DIR / "nltcs-domain.json").read_text())
release = run_mst(data.records, data.cardinalities, epsilon=1.0, delta=1e-9, rng=np.random.default_rng(), discrete=True)
PublishedRelease(release, {name: ("no", "yes") for name in names}, split_seed=2027).save("release.json")
```

`discrete=True` draws whole-number noise, exactly and in integer arithmetic. A real release needs it: with ordinary floating-point noise, the last digits of a published number can reveal the exact count. This is research code, and numpy's random numbers are not cryptographic; for production, use an audited library for the mechanism and write its output in this format.

An analyst asks how many records report a need for help with bathing, cooking and taking medicine:

```python
from unmeasured_counts.published import PublishedRelease

release = PublishedRelease.load("release.json")
low, high = release.interval({"bathing": "yes", "cooking": "yes", "taking medicine": "yes"})
```

In our run this gave 0 to 3,349: the tables that MST chose do not answer the question. `interval` returns the recommended interval, `COMBINED`, at level 95% by default. It needs no confidential data. For a value that MST merged with others, the interval starts at 0 and ends at an upper bound on its count. Three rules keep the guarantee:

- Fix the question before looking at the release. For `k` questions, pass `alpha=0.05 / k`.
- Use one split. If the agency published no `split_seed`, choose one before looking at any interval, and do not try others.
- The agency must keep the seed of the privacy noise secret; the split seed must be unrelated to it.

## Reproduce

### Setup

Python 3.11 or later with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --extra dev
data/download.sh      # the five benchmark datasets, with their checksums verified
uv run pytest         # 79 tests
```

### From the saved results

The results of every experiment are in `results/`. These commands compute the tables and figures from them in seconds, except Table 6 (about 2 minutes).

| Paper | Command |
|---|---|
| Table 2, Section 5.1 | `uv run python experiments/worked_example.py` |
| Table 3 | `uv run python experiments/table.py results/tree_release/*_eps1.csv` |
| Tables 4 and B1, run times (Appendix E) | `uv run python experiments/table.py results/coverage/*_eps1.csv` |
| Table 6 | `uv run python experiments/target_diagnostics.py results/target_diagnostics results/coverage/nltcs_eps1.csv --two-way` |
| Section 7.5, synthetic counts | `uv run python experiments/synthetic_error.py summary results/synthetic_error/nltcs.csv` |
| Table 7 | `uv run python experiments/suited_pairs.py summary results/suited_pairs/suited_pairs.csv`; add `common` to compare on the targets of the MST row only (Appendix D) |
| Tables B2 and C1 to C3 | `uv run python experiments/target_diagnostics.py results/target_diagnostics results/coverage/*_eps1.csv` |
| Figures 1 to 5 (needs LaTeX) | `uv run python experiments/figures.py results/figures` |
| Section 8.2, questions chosen after the release | `uv run python experiments/question_family.py summary results/question_family/eps1.csv` |
| Section 8.2, covering only the true count | `uv run python experiments/point_coverage.py results/point_coverage/point_coverage.csv results/coverage/{titanic,nltcs,adult,fire,msnbc}_eps1.csv` |

At ε = 1 there are 50 targets per dataset, half pairs and half triples. `table.py` reports, for each method, the coverage, the excess width divided by the oracle's reference excess in the same case (Appendix B), and the width divided by the width of the identified interval. The last two are given as the median and the 90th percentile.

`COMBINED` in `results/coverage/` and `results/tree_release/` uses the split for every target. The library answers a measured target directly instead, but no table reports those rows.

The releases behind Tables 5 and D1 are in `results/same_marginals/` and `results/analyst_example/`.

### From scratch

The commands write to `results/`, so `git diff` shows what changed and `git restore results` brings the saved files back. `coverage.py` and `napsu_mq.py` skip the releases that their output file already holds, which lets an interrupted run resume with the same command. To compute a saved file again, delete it first.

All releases are seeded, so running them again repeats them. NAPSU-MQ's sampler varies slightly even with the same seed. In 20 releases, the ends of its intervals moved by at most 88 counts, and no interval changed whether it contains the true count.

**Coverage and width (Tables 3, 4 and B1, Figures 3 and 4).** The arguments are the dataset, ε, the number of releases and the number of worker processes. For Titanic:

```bash
rm results/coverage/titanic_eps1.csv results/tree_release/titanic_eps1.csv
# tables chosen by MST
uv run python experiments/coverage.py results/coverage/titanic_eps1.csv titanic 1.0 300 5
# the other methods, on the same releases
uv run python experiments/coverage.py results/coverage/titanic_eps1.csv titanic 1.0 300 5 \
  --reuse-from results/coverage/titanic_eps1.csv --add NAIVE-REUSE ONE-WAY SIMULTANEOUS SHRINK-3 COMBINED
# tables chosen in advance
uv run python experiments/coverage.py results/tree_release/titanic_eps1.csv titanic 1.0 300 5 --mechanism tree
uv run python experiments/coverage.py results/tree_release/titanic_eps1.csv titanic 1.0 300 5 --mechanism tree \
  --reuse-from results/tree_release/titanic_eps1.csv --add COMBINED
```

Number of releases for each dataset, and the run times at ε = 1 on a cluster node with 30 workers. The MST time covers the first two commands. The times do not include `COMBINED`, which was added to the saved releases afterwards, together with the current `FRECHET`, in 1 to 54 minutes per file with 20 workers (`--add FRECHET COMBINED`):

| Dataset | MST, ε = 1 | MST, ε = 0.3 and 3 | In advance, ε = 1 | Time, MST | Time, in advance |
|---|---|---|---|---|---|
| `titanic` | 300 | 300 | 300 | 9 min | 1 h 4 min |
| `nltcs` | 300 | 300 | 300 | 20 min | 3 min |
| `adult` | 40 | 20 | 40 | 25 min | 1 h 28 min |
| `fire` | 40 | 20 | 40 | 3 h 4 min | 39 min |
| `msnbc` | 40 | 20 | 40 | 5 h 19 min | 1 h 33 min |

At ε = 0.3 and 3, name the files `*_eps0p3.csv` and `*_eps3.csv`. For `adult`, `fire` and `msnbc`, add `--targets 20` to both MST commands: these files hold the first 20 targets. Use fewer workers if memory is short.

**Other experiments:**

| Paper | Command | Time |
|---|---|---|
| Section 7.1, whole-number ranges | `uv run python experiments/integer_range.py results/integer_range/tree_eps1.csv 4 results/tree_release/*_eps1.csv` | ~3 min |
| Table D1, Figure 5 | `uv run python experiments/analyst_example.py results/analyst_example/nltcs.csv 30 5` | ~5 min |
| Section 7.5, synthetic counts of all targets | `uv run python experiments/synthetic_error.py results/synthetic_error/nltcs.csv 30 10` | ~5 min |
| Table 7 | `uv run python experiments/suited_pairs.py results/suited_pairs/suited_pairs.csv 5 10` | ~1 h |
| Section 8.2, questions chosen after the release | `uv run python experiments/question_family.py results/question_family/eps1.csv 5 11` | ~1.5 h on a laptop |
| Appendix D, whole-number ranges | `uv run python experiments/integer_range.py results/integer_range/analyst_example.csv 4 results/analyst_example/nltcs.csv` | < 1 min |
| Appendix D, repeated splits | `uv run python experiments/repeated_splits.py results/repeated_splits/nltcs_tree_eps1.csv nltcs tree 50 20 6`; the same with `titanic_mst_eps1.csv titanic mst 60 20 6` | 7 and 11 min |
| Appendix B, gap and noise | `uv run python experiments/fission_gap.py results/fission_gap/titanic_eps1.csv titanic 1.0 30 10`; NLTCS 20 releases, Adult 6, Fire 3, MSNBC 3 | 2–50 min each |
| Appendix B, bound of Theorem 3 | `uv run python experiments/fission_gap.py results/fission_gap/nltcs_theorem3.csv nltcs 1.0 20 10 100` | ~6 min |
| Table B2, zero released cells | `uv run python experiments/boundary.py results/boundary/titanic_eps1.csv results/coverage/titanic_eps1.csv titanic 1.0 15`; likewise the other datasets | 5–16 min each |

**NAPSU-MQ (Section 7.3, Table 5, Figure 2).** It needs older packages, so it has its own environment:

```bash
uv venv --python 3.11 .venv-napsu
uv pip install --python .venv-napsu/bin/python -r experiments/requirements-napsu.txt
export PYTHONPATH=src

# compute the saved NAPSU-MQ files again
rm results/napsu_mq/nltcs_eps1.csv results/same_marginals/napsu_{nltcs,upper,model}.csv

# 100 releases of NLTCS (~5 h)
.venv-napsu/bin/python experiments/napsu_mq.py results/napsu_mq/nltcs_eps1.csv nltcs 1.0 0 100

# Table 5: build D′ and D″, then certify 20 releases of each dataset (~1 min)
D=results/same_marginals
uv run python experiments/same_marginals.py $D
uv run python experiments/same_marginals.py model $D
uv run python experiments/same_marginals.py certify $D 20

# Table 5: NAPSU-MQ on NLTCS, D′ and D″ (~2 h each)
.venv-napsu/bin/python experiments/napsu_mq.py $D/napsu_nltcs.csv nltcs 1.0 0 20 --workload $D
.venv-napsu/bin/python experiments/napsu_mq.py $D/napsu_upper.csv nltcs 1.0 0 20 --workload $D --records $D/records.csv
.venv-napsu/bin/python experiments/napsu_mq.py $D/napsu_model.csv nltcs 1.0 0 20 --workload $D --records $D/records_model.csv
```

**Latent class model (Section 2.1).** The trial samples the model of Nixon et al. (2022) with our own sampler (NUTS, 8 chains of 1,500 warm-up steps and 1,000 samples each), in the environment of NAPSU-MQ:

```bash
D=results/latent_class
PYTHONPATH=src uv run python experiments/latent_class.py tables $D/tables.json 4
# 4 classes on four releases (~14 min), 7 classes on two (~11 min)
.venv-napsu/bin/python experiments/latent_class.py fit $D/nltcs_4_classes.csv $D/tables.json 4 0 1 2 3
.venv-napsu/bin/python experiments/latent_class.py fit $D/nltcs_7_classes.csv $D/tables.json 7 0 1
uv run python experiments/latent_class.py summary $D/nltcs_*_classes.csv
```

The chains disagree on the counts that no table measures (median split R-hat 2.83 over 54 cases, against 1.10 for the measured target), so the results say nothing about the intervals of the model itself.
