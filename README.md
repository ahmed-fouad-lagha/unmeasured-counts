# private-structural-identification

Differentially private structural identification, uncertainty quantification, and bounding functionals.

## Overview

This repository provides tools and theoretical implementations for structural identification under privacy constraints and query workloads.

```text
private-structural-identification/
├── src/
│   └── private_structural_identification/
│       ├── __init__.py         # Package exports
│       ├── domains.py          # Finite product domain representation
│       ├── workloads.py        # Marginal query workloads and linear operators
│       ├── functionals.py      # Structural identification linear functionals
│       └── bounds.py           # Exact linear programming bound utilities
├── tests/                      # Deterministic unit test suite
├── experiments/                # Experimental scripts and benchmarking
├── results/                    # Output data and experimental logs
├── docs/                       # Project documentation & provenance tracking
├── figures/                    # Generated plots and figures
├── pyproject.toml
├── README.md
└── .gitignore
```

## Installation

```bash
pip install -e ".[dev]"
```

## Running Tests

```bash
pytest
```
