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

## License and data

The original code and manuscript source in this repository are available under
the [MIT License](LICENSE). The benchmark datasets are third-party materials;
their use remains subject to the terms and attribution requirements of their
respective sources.
