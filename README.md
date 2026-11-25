# private-structural-identification

Differentially private structural identification, uncertainty quantification, and bounding functionals.

## Overview

This repository provides tools and theoretical implementations for structural identification under privacy constraints and query workloads.

## Installation

```bash
# Obtain the source from the project archive:
# https://anonymous.4open.science/r/private-structural-identification
cd private-structural-identification
pip install -e ".[dev]"
```

## Running Tests

```bash
.venv/bin/python -m pytest -q
```



## Reproducing saved analyses without experiments

The repository includes the frozen result artifacts.
The following commands consume those artifacts and do not simulate data, draw
privacy noise, refit directions, or rerun the benchmark.

Audit the saved noise-aware study:

```bash
.venv/bin/python scripts/analyze_noise_aware.py
```

Recompute the stratified comparisons, multiplicity analysis, rank diagnostics,
radius checks, and runtime diagnostic:

```bash
.venv/bin/python experiments/10_benchmark_sensitivity_analysis.py
```

The outputs are written to `results/benchmark_sensitivity_analysis/`. All of them
are reproduced byte for byte except `runtime.csv` and the runtime medians in
`manifest.json`, which are wall-clock timings and vary with the machine and its load.

The full PA-TA benchmark is intentionally not run as part of normal validation:
it uses 500 Monte Carlo replicates for every dataset, target, sample-size,
privacy-level, and reference configuration.

To regenerate the manuscript's empirical figure from the frozen M6 artifact
without rerunning the benchmark:

```bash
.venv/bin/python scripts/generate_figures.py
```

The figure generator reads
`results/private_adaptive_certification_corrected/{widths,paired_comparison}.csv` and
writes `figures/benchmark_pa_ta.pdf` and `figures/regime_widths.pdf` (width relative to
BOX-CP across the grid, from the committed summaries). In point-identified
conditions, the PA-TA implementation dispatches to the fixed TA-UNIFORM
direction; in partially identified conditions, the reported PA-TA series uses
the committed `rho=0.10` private-reference configuration. The manuscript is a
separate submission artifact and is not modified by this command.

To rerun the full benchmark deliberately, use:

```bash
.venv/bin/python experiments/06_private_adaptive_certification.py
```

This command overwrites the corresponding results directory, so copy it first
if you need to preserve the frozen submission artifact.

## Secondary threshold analysis (no experiment rerun)

`results/threshold_decisions/` contains an exploratory threshold-decision
analysis of the saved shared-release intervals, computed with the original
Hoeffding-Bernstein certificates. It is not reported in the current
manuscript; its grid, failure conventions, and interpretation limits are
recorded in `results/threshold_decisions/manifest.json`.

To reproduce the analysis into a new empty output directory:

```bash
.venv/bin/python scripts/analyze_threshold_decisions.py --output-dir /tmp/threshold-analysis-check
```

This reads `results/noise_aware_certification/`, verifies its hashes and saved
summaries, and classifies the existing intervals. It does not simulate data,
generate privacy noise, refit directions, or solve optimization problems. It
refuses to overwrite nonempty outputs or write into the source study or
manuscript directory.

To regenerate the full-grid figure from the saved analysis (requires the `viz`
extra):

```bash
.venv/bin/python scripts/plot_threshold_decisions.py
```

This writes only `figures/threshold_decisions.pdf`. The manuscript remains a
separate artifact; its PDF assets are copied manually, never by analysis code.

## Benchmark sensitivity analysis

The frozen shared-release results can be audited without rerunning the
simulation:

```bash
.venv/bin/python experiments/10_benchmark_sensitivity_analysis.py
```

In addition to stratified and multiplicity-adjusted comparisons, this derives
deterministic numerical Laplace-sum quantiles for the saved FACE and REF
directions. The calibration output is diagnostic: it quantifies the
conservatism of the Bernstein radius and does not replace the valid
finite-sample radius used by the certificates.

## Shared-release extensions (BOX-CP and KL-Chernoff certificates)

`results/shared_release_extensions/` evaluates three methods on the frozen
shared-release study:

- BOX-CP: the simultaneous workload box with exact Clopper-Pearson sampling
  intervals and LP projection (Moon, 2026), an external baseline;
- FACE-UNIFORM-KL and REF-UNIFORM-KL: the FACE and REF uniform-reference
  directions certified with the one-sided KL-Chernoff endpoints of
  `directional_endpoints(..., bound="one_sided_kl")`.

```bash
.venv/bin/python experiments/11_shared_release_extensions.py --output-dir /tmp/shared-release-extensions-check
```

It regenerates the releases of `results/noise_aware_certification/` from
their seeds and stops unless every release reproduces the frozen BOX,
FACE-UNIFORM, and REF-UNIFORM intervals exactly. Paired bootstrap intervals and
a Holm adjustment per method and comparator compare the new methods with BOX,
BOX-CP, and the original directional certificates. It reads the frozen study
without modifying it and takes about ten minutes.

## Gaussian-release benchmark (zCDP)

`results/gaussian_releases/` repeats the 54-condition shared-release benchmark
with Gaussian noise at rho = epsilon^2 / 2 (sigma = sqrt(M / rho) / n), comparing
BOX, BOX-CP, and FACE/REF uniform-reference certificates selected for Gaussian
noise with two-sided and one-sided KL endpoints. rho-zCDP is weaker than pure
epsilon-DP, so these results are not a like-for-like comparison with the
Laplace study.

```bash
.venv/bin/python experiments/12_gaussian_releases.py --output-dir /tmp/gaussian-releases-check
```

It takes about six minutes.

## Reference adaptation (FACE-JOINT-KL)

`results/reference_adaptation/` evaluates jointly certified reference
adaptation on both release studies. Before any certification data, each
condition collects the distinct FACE direction pairs over the uniform
reference and 300 product references with Dirichlet(1) one-way marginals;
FACE-JOINT-KL (labelled `FACE-UNION-KL` in the result files) certifies all K
candidates at alpha / K with one-sided KL
endpoints and reports their intersection, which remains valid by a union
bound.

```bash
.venv/bin/python experiments/13_reference_adaptation.py --output-dir /tmp/reference-adaptation-check
```

It regenerates the Laplace and Gaussian releases, stops unless each
reproduces the saved BOX interval exactly, compares with the saved BOX,
BOX-CP, and FACE-UNIFORM-KL trials, and takes about 25 minutes.

With `--include-ref` it also certifies the REF pair selected at the uniform
reference (FACE-REF-JOINT-KL) and writes `results/reference_adaptation_ref/`.

## Asymptotic ellipsoid baseline

`results/ellipsoid_baseline/` evaluates ELLIPSOID, the chi-square ellipsoid
with a plug-in covariance projected onto the target by SOCP (simultaneous strict
bounds; Stanley, Patil and Kuusela, 2022), on both release studies. Its coverage
is asymptotic, not finite-sample; infeasible ellipsoids count as noncoverage with
full-range width, as for BOX.

```bash
OMP_NUM_THREADS=1 .venv/bin/python experiments/14_ellipsoid_baseline.py --workers 8 --output-dir /tmp/ellipsoid-baseline-check
```

It regenerates the Laplace and Gaussian releases, stops unless each reproduces
the saved BOX interval exactly, and compares with the saved BOX, BOX-CP,
FACE-UNIFORM-KL, and FACE-UNION-KL trials. With 8 workers it takes about
fifteen minutes; results do not depend on the worker count.

## Private-PGM point-estimate baseline

`results/private_pgm_baseline/` fits Private-PGM (the `mbi` package, optional
`baselines` extra) to every release of both studies and reports the target
estimate c^T p_hat: its bias, absolute error, and RMSE, and, for partially
identified targets, how often it falls inside the identified interval, beside
the saved FACE-UNION-KL coverage.

```bash
uv sync --extra baselines
OMP_NUM_THREADS=1 .venv/bin/python experiments/15_private_pgm_baseline.py --workers 8 --output-dir /tmp/private-pgm-check
```

It regenerates the Laplace and Gaussian releases and stops unless each
reproduces the saved BOX interval exactly. With 8 workers it takes about ten
minutes.

## Finite-population releases

`results/finite_population/` treats each benchmark dataset as the whole
population of N records (b_hat = b_star), releases its marginals with Laplace or
Gaussian noise calibrated to N, and compares BOX, FACE-KL, and FACE-JOINT-KL
(`FACE-UNION-KL` in the result files) with no sampling term:

```bash
.venv/bin/python experiments/16_finite_population.py --output-dir /tmp/finite-population-check
```

It takes about ten minutes. With Gaussian noise and a point-identified target the
directional tail is exact, so containment equals the nominal level and observed
values scatter around 0.95.

## Parametric-bootstrap baseline

`results/parametric_bootstrap/` applies the parametric bootstrap for private
releases (Ferrando, Wang and Sheldon, 2022) to the identified interval: a plug-in
estimate and fitted distribution from each release, 100 synthetic releases with the
known sample size and noise law, and a percentile interval. It runs on the first
100 seeded releases of every condition of both release studies:

```bash
OMP_NUM_THREADS=1 .venv/bin/python experiments/17_parametric_bootstrap.py --workers 8 --output-dir /tmp/parametric-bootstrap-check
```

With 8 workers it takes about 50 minutes; results do not depend on the worker count.

## Parametric-bootstrap baseline

`results/parametric_bootstrap/` applies the parametric bootstrap for private
releases (Ferrando, Wang and Sheldon, 2022) to the identified interval: plug-in
endpoints from the release, 100 synthetic releases from the fitted distribution
with the known sample size and noise law, and a percentile interval. It runs on the
first 100 seeded releases of every condition of both release studies and compares
with the saved BOX-CP and FACE-JOINT-KL intervals:

```bash
OMP_NUM_THREADS=1 .venv/bin/python experiments/17_parametric_bootstrap.py --workers 8 --output-dir /tmp/parametric-bootstrap-check
```

It takes about 30 to 50 minutes on 8 workers.

## Expensive experiments (run only deliberately)

These commands regenerate Monte Carlo studies and are not needed to validate
the submitted artifacts:

```bash
# Shared-release benchmark
.venv/bin/python experiments/08_noise_aware_certification.py

# Independent pilot-reference study
.venv/bin/python experiments/09_sample_splitting.py
```

Both studies write into `results/` and refuse to overwrite nonempty output
directories. Copy the frozen artifacts before running them if they must be
preserved.

## Provenance of frozen results

Each frozen study records SHA-256 hashes of the source files that produced it.
Some source files were edited after the studies ran (input validation, import
style, a crossing fallback that the shared-release and sample-splitting code
paths handle separately, and moving BOX region construction into
`box_confidence_region`). The edits do not change any reported number; the
refactored BOX code reproduces every saved BOX endpoint exactly,
but the current files no longer match the recorded hashes. The table lists the
commit at which every recorded hash matches.

| Results directory | Producing code | Recorded hashes match at |
|---|---|---|
| `results/noise_aware_certification/` | `experiments/08_noise_aware_certification.py` | `a9f5fb9` (also stored as `source_commit`) |
| `results/sample_splitting/` | `experiments/09_sample_splitting.py` | `f9135a6` |
| `results/threshold_decisions/` | `scripts/analyze_threshold_decisions.py` | `a9f5fb9` |
| `results/benchmark_sensitivity_analysis/` | `experiments/10_benchmark_sensitivity_analysis.py` | `cdf8498` |
| `results/shared_release_extensions/` | `experiments/11_shared_release_extensions.py` | `ac6a093` (also stored as `source_commit`) |
| `results/gaussian_releases/` | `experiments/12_gaussian_releases.py` | `ac4c26d` (also stored as `source_commit`) |
| `results/reference_adaptation/` | `experiments/13_reference_adaptation.py` | `b4c93c9` (also stored as `source_commit`) |
| `results/reference_adaptation_ref/` | `experiments/13_reference_adaptation.py --include-ref` | `fd2c765` (also stored as `source_commit`) |
| `results/finite_population/` | `experiments/16_finite_population.py` | `03ea8fe` (also stored as `source_commit`) |
| `results/parametric_bootstrap/` | `experiments/17_parametric_bootstrap.py` | `12e39fd` (also stored as `source_commit`) |
| `results/parametric_bootstrap/` | `experiments/17_parametric_bootstrap.py` | `12e39fd` (also stored as `source_commit`) |
| `results/ellipsoid_baseline/` | `experiments/14_ellipsoid_baseline.py` | `59337cb` (also stored as `source_commit`) |
| `results/private_pgm_baseline/` | `experiments/15_private_pgm_baseline.py` | `d381154` (also stored as `source_commit`) |

Notes:

- The 54 trial files in `results/noise_aware_certification/trials/` match the
  hashes recorded by the threshold analysis. Its `config.json` and
  `manifest.json` differ from those hashes only by the later addition of the
  `source_commit` field.
- `results/threshold_decisions/manifest.json` also hashes
  `reports/threshold_decision_protocol.md`. That planning note is not included
  in this artifact.
- The audit commands above (`scripts/analyze_noise_aware.py` and
  `scripts/analyze_threshold_decisions.py`) run against the current code. The
  threshold analysis reproduces `rates.csv` byte for byte.

## License and data

The original code and manuscript source in this repository are available under
the [MIT License](LICENSE). The benchmark datasets are third-party materials;
their use remains subject to the terms and attribution requirements of their
respective sources.
