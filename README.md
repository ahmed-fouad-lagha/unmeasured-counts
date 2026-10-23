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
pytest
```

## Reproducing the submitted artifacts

The repository includes the frozen result artifacts used by the manuscript.
The full PA-TA benchmark is intentionally not run as part of normal validation:
it uses 500 Monte Carlo replicates for every dataset, target, sample-size,
privacy-level, and reference configuration.

To regenerate the manuscript's empirical figure from the frozen M6 artifact
without rerunning the benchmark:

```bash
python scripts/generate_figures.py
```

The figure generator reads
`results/private_adaptive_certification/{widths,paired_comparison}.csv` and
writes `figures/benchmark_pa_ta.pdf`. In point-identified
conditions, the PA-TA implementation dispatches to the fixed TA-UNIFORM
direction; in partially identified conditions, the reported PA-TA series uses
the committed `rho=0.10` private-reference configuration. The manuscript is a
separate submission artifact and is not modified by this command.

To rerun the full benchmark deliberately, use:

```bash
python experiments/06_private_adaptive_certification.py
```

This command overwrites the corresponding results directory, so copy it first
if you need to preserve the frozen submission artifact.

## Secondary threshold analysis (no experiment rerun)

`results/threshold_decisions/` contains the exploratory threshold-decision
analysis of the saved shared-release intervals. Its complete grid, failure
conventions, and interpretation limits are documented in
[the protocol](reports/threshold_decision_protocol.md) and
[the findings](reports/threshold_decision_findings.md).

To reproduce the analysis into a new empty output directory:

```bash
python scripts/analyze_threshold_decisions.py --output-dir /tmp/threshold-analysis-check
```

This reads `results/noise_aware_certification/`, verifies its hashes and saved
summaries, and classifies the existing intervals. It does not simulate data,
generate privacy noise, refit directions, or solve optimization problems. It
refuses to overwrite nonempty outputs or write into the source study or
manuscript directory.

To regenerate the full-grid figure from the saved analysis (requires the `viz`
extra):

```bash
python scripts/plot_threshold_decisions.py
```

This writes only `figures/threshold_decisions.pdf`. The manuscript remains a
separate artifact; its PDF assets are copied manually, never by analysis code.

## License and data

The original code and manuscript source in this repository are available under
the [MIT License](LICENSE). The benchmark datasets are third-party materials;
their use remains subject to the terms and attribution requirements of their
respective sources.
