# Artifact Appendix

Paper title: **Finite-Sample Certification of Partially Identified Targets from Differentially Private Marginals**

Requested Badge(s):
  - [x] **Available**
  - [x] **Functional**
  - [x] **Reproduced**

## Description

Paper: *Finite-Sample Certification of Partially Identified Targets from
Differentially Private Marginals*, Proceedings on Privacy Enhancing Technologies
(PoPETs) 2027. Authors withheld for double-blind review.

The artifact is a Python package, `private_structural_identification`, with the
experiments, frozen results, and scripts behind every number, table, and figure
in the paper. The package computes finite-sample certificates that contain the
identified interval of a linear target from a differentially private marginal
release: simultaneous boxes (BOX, BOX-CP), target-aware certificates with
one-sided Kullback-Leibler and Chernoff (or exact Gaussian) tails, direction
selection by second-order cone programs, and jointly certified reference
adaptation. The experiments compare these with an asymptotic ellipsoid baseline,
a parametric bootstrap, and Private-PGM point estimates on 54,000 Laplace and
Gaussian releases from three public benchmarks.

### Security/Privacy Issues and Ethical Concerns

The artifact runs only local numerical code. It does not disable security
mechanisms, open network services, or execute untrusted code. It uses three
public benchmark datasets (UCI Adult, Bank Marketing, and Taiwanese Credit Card
Default), included under `data/raw/`; no human-subjects data was collected, and
all privacy releases are simulated from these public files.

## Basic Requirements

### Hardware Requirements

1. Can run on a laptop (no special hardware requirements). All experiments are
   CPU-only. About 2 GB of free RAM per worker process is enough.
2. The reported experiments ran on an x86-64 workstation with 14 CPU threads and
   32 GB RAM. Interval widths and coverage do not depend on the hardware; only the
   wall-clock runtime diagnostic does.
3. Experiments 14 and 15 accept `--workers` and default to 8 processes; a laptop
   can use fewer, at proportionally longer run times.

### Software Requirements

1. OS: Ubuntu 26.04 LTS (Linux kernel 7.0), x86-64. Any recent Linux or macOS
   with Python 3.11 or later should work; nothing is OS-specific.
2. OS packages: none beyond a C runtime. `uv` (tested with 0.12.23) installs
   everything else. LaTeX is needed only to rebuild the manuscript, which is not
   part of the artifact.
3. Packaging: a `uv` project; no container or VM is required.
4. Interpreter: Python 3.12.15 (installed by `uv`). The core package supports
   Python 3.10 or later; the optional Private-PGM baseline (experiment 15) needs
   Python 3.11 or later.
5. Python packages: pinned in `uv.lock` and declared in `pyproject.toml`.
   The results were produced with numpy 2.5.4, scipy 1.18.1, cvxpy 1.9.3,
   clarabel 0.11.1, pandas 3.1.0, and, for experiment 15, mbi 2.1.0 with
   jax 0.12.1. Each results manifest records the versions it used. Result files
   keep internal method labels: the paper reports `FACE-UNION-KL` as FACE-JOINT-KL
   and `FACE-UNIFORM-KL` as FACE-KL, as recorded under `display_names` in
   `results/paper_numbers/numbers.json`.
6. Machine learning models: none.
7. Datasets: the three benchmark files are included in `data/raw/` (14 MB). Each
   preprocessed frequency vector serves as the benchmark population; all samples
   and privacy releases are generated from it with recorded seeds.

### Estimated Time and Storage Consumption

- Human time: about 20 minutes to set up and run the quick checks; about
  1.5 hours of mostly unattended time to re-run every experiment.
- Compute time: under 3 minutes for the test suite and the quick regeneration
  checks (Experiments 1 and 2); about 2.5 hours on 8 workers to re-run
  experiments 11 to 17 (Experiment 3).
- Disk: 74 MB for the repository and about 1 GB for the Python environment.
  Each re-run writes a few MB of results.

## Environment

### Accessibility

The artifact is available at
https://anonymous.4open.science/r/private-structural-identification during
review; the public repository and a persistent archive will be linked here at
camera-ready time.

### Set Up the Environment

```bash
git clone <repository-url> private-structural-identification
cd private-structural-identification
uv sync --frozen --extra dev --extra optimization --extra viz --extra baselines
```

This creates `.venv/` with the locked package versions. Without `uv`,
`pip install -e ".[dev,optimization,viz,baselines]"` in a Python 3.12 virtual
environment works but does not pin versions.

### Testing the Environment

```bash
.venv/bin/python -m pytest -q -o addopts=""
```

Expected output: `168 passed` in about 25 seconds on an idle machine. The tests cover the
certificates (including simulated coverage), the selectors, the Gaussian
mechanism, and the opposite-ordering witnesses of the paper's appendix.

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Finite-sample coverage

Every finite-sample certificate contains the identified interval in at least
99.2% of releases in every condition, for Laplace and Gaussian releases, while
the asymptotic ellipsoid falls to 65.4% (Gaussian, Adult-T2, n=10000) and has
194 empty regions under Laplace noise. The parametric bootstrap, which has no
finite-sample guarantee, stays consistent with 95% after Holm's correction
(lowest condition 89%, pooled 94.8% or higher) (Section 7.2). Supported by Experiments 2
and 3.

#### Main Result 2: Widths against the strongest simultaneous baseline

The adapted target-aware certificate (FACE-JOINT-KL; labelled `FACE-UNION-KL`
in the result files) is narrower than BOX-CP in
53 of 54 Laplace and 47 of 54 Gaussian conditions (Table 2, Figure 2), with the
remaining losses where sampling error dominates. The independent variables are
the sample size n and privacy level epsilon; the dependent variable is the mean
interval width over 500 releases (Table 3) and its ratio to BOX-CP (Figure 2).
Supported by Experiments 2 and 3.

#### Main Result 3: Tightened certificates

The one-sided KL and Chernoff (or exact Gaussian) certificate is narrower than
the Hoeffding-Bernstein certificate in all 54 conditions under both noise laws
(Table 2), and the selection radius's Bernstein privacy term is 1.79 to 1.80
times the numerical Laplace-sum quantile (Section 5.3). Supported by
Experiments 2 and 3.

#### Main Result 4: Reconstruction gives false precision

Private-PGM point estimates have mean absolute errors of 36% of the target at
Laplace epsilon=0.25 (median over conditions), and for partially identified targets fall outside the
identified interval in up to 89% of releases in one condition (Section 7.5).
Supported by Experiments 2 and 3.

#### Main Result 5: Neither certificate family dominates

On two small instances, the target-aware certificate is narrower than BOX-CP
(0.0842 against 0.0919) and BOX-CP is narrower than the target-aware certificate
(0.3506 against 0.3522) (Appendix A.1, Example 6). Supported by Experiment 1.

### Experiments

#### Experiment 1: Tests and theory witnesses
- Time: 2 human-minutes + 1 compute-minute.

```bash
.venv/bin/python -m pytest -q -o addopts=""
```

Expected: `168 passed`; `test_opposite_orderings_under_current_certificates`
reproduces the four widths of Main Result 5.

#### Experiment 2: Regenerate all paper numbers, tables, and figures from the committed results
- Time: 5 human-minutes + 2 compute-minutes.

```bash
.venv/bin/python scripts/paper_numbers.py
.venv/bin/python scripts/generate_figures.py
.venv/bin/python experiments/10_benchmark_sensitivity_analysis.py
.venv/bin/python scripts/analyze_noise_aware.py
git status --short
```

`paper_numbers.py` writes `results/paper_numbers/numbers.json`, with the source
file of every number quoted in the paper's experiments section, and the bodies of
Tables 2 and 3 (`table_comparisons.tex`, `table_widths.tex`).
`generate_figures.py` writes Figure 2 (`figures/regime_widths.pdf`). Expected:
`git status` shows no changes except `results/benchmark_sensitivity_analysis/`
runtime fields, which are wall-clock timings; every other output is reproduced
byte for byte.

#### Experiment 3: Re-run the evaluation studies
- Time: 10 human-minutes + about 2.5 compute-hours on 8 workers.
- Storage: a few MB per study.

Each command regenerates the releases of the frozen benchmark studies from their
seeds, stops with an error unless every release reproduces the saved BOX (and,
for experiment 11, FACE and REF) intervals exactly, and writes to a new directory.

```bash
.venv/bin/python experiments/11_shared_release_extensions.py --output-dir out/11   # ~6 min
.venv/bin/python experiments/12_gaussian_releases.py --output-dir out/12           # ~6 min
.venv/bin/python experiments/13_reference_adaptation.py --output-dir out/13        # ~25 min
OMP_NUM_THREADS=1 .venv/bin/python experiments/14_ellipsoid_baseline.py --workers 8 --output-dir out/14  # ~14 min
OMP_NUM_THREADS=1 .venv/bin/python experiments/15_private_pgm_baseline.py --workers 8 --output-dir out/15 # ~7 min
.venv/bin/python experiments/13_reference_adaptation.py --include-ref --output-dir out/13ref  # ~19 min
.venv/bin/python experiments/16_finite_population.py --output-dir out/16          # ~10 min
OMP_NUM_THREADS=1 .venv/bin/python experiments/17_parametric_bootstrap.py --workers 8 --output-dir out/17 # ~30-50 min
```

Compare each `out/<n>/summary.csv` and `paired_comparison.csv` with the
committed files in `results/shared_release_extensions/`,
`results/gaussian_releases/`, `results/reference_adaptation/`,
`results/reference_adaptation_ref/`, `results/ellipsoid_baseline/`,
`results/private_pgm_baseline/`, `results/finite_population/`, and
`results/parametric_bootstrap/`. Every study
uses per-replicate seeds and deterministic solvers; re-running experiment 12 from
a clean clone on the reference platform reproduced its summary, comparisons, and
all 54 trial files byte for byte. Only `elapsed_seconds` in each manifest varies.
On other platforms, solver and BLAS differences can change widths in the last
digits, far below 5% of every reported value. Experiment 12 generates its own Gaussian releases, so it must run
before 13 to 15 only if its committed results are replaced.

## Limitations

- The original Laplace benchmark (`results/noise_aware_certification/`) and the
  sample-splitting study were produced at earlier commits, recorded in the
  README provenance table; their source files have since been refactored without
  changing any reported number. Experiments 11 to 15 verify on every release
  that the current code reproduces their saved BOX, FACE, and REF intervals
  exactly, and the README describes how to re-run them.
- The runtime diagnostic of `experiments/10_benchmark_sensitivity_analysis.py` is
  wall-clock timing and is not reproducible byte for byte; the paper does not
  quote it.
- An earlier exploratory same-sample reference study, not reported in the
  paper, uses the original Hoeffding-Bernstein certificates; its results are
  committed under `results/private_adaptive_certification_corrected/`.

## Notes on Reusability

The certificates apply to any release that publishes unprocessed noisy marginals
of a finite product domain with Laplace or Gaussian noise, its sample size, and
its noise scale. The main entry points are
`sampling.box_confidence_region` (BOX and BOX-CP),
`target_aware.directional_endpoints` (target-aware certificates),
`noise_aware.find_noise_aware_dual_directions` (FACE and REF selection),
`noise_aware.candidate_dual_directions` with `target_aware.intersected_endpoints`
(jointly certified adaptation), and `gaussian.GaussianPrivacyAccounting`. New
workloads are built with `workloads.marginal_operator`, and new targets are any
vector `c` over the domain.
