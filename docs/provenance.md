# Provenance Record

This repository adapts foundational domain, marginal operator, and linear programming bounding utilities from the upstream repository `adversarial-witness`.

- **Upstream Repository**: `adversarial-witness` (`~/repos/adversarial-witness`)
- **Source Commit**: `e9298d910a6c7e09bd7a9dfb9736333136c89242`
- **Author**: Ahmed F. Lagha <laghaahmedfouad@gmail.com>

## Adapted Modules and Components

| Target File in `private-structural-identification` | Source in `adversarial-witness` | Components / Functions Adapted | Notes |
|---|---|---|---|
| `src/private_structural_identification/domains.py` | `src/structural_diameter/ambiguity/domain.py` | `Domain` | Finite product-domain representation, lexicographical state enumeration, indexing (`state_to_index`, `index_to_state`), and PMF validation/normalization. |
| `src/private_structural_identification/workloads.py` | `src/structural_diameter/ambiguity/workload.py` | `canonical_workload_scopes`, `marginal_operator`, `evaluate_workload` | Canonical subset combinations up to maximum order, binary indicator marginal operator construction $A$, and workload evaluation $b = Ap$. |
| `src/private_structural_identification/functionals.py` | `src/structural_diameter/ambiguity/witness.py` | `finite_group_integrity_functional`, `total_variation_distance`, `state_indicator_functional` | Linear functional constructors $c^Tp$ for structural parity/group integrity and state evaluation. |
| `src/private_structural_identification/bounds.py` | `src/structural_diameter/ambiguity/polytope.py`, `src/structural_diameter/ambiguity/witness.py` | `OptimizationResult`, `WorkloadPolytope`, `IntervalResult`, `linear_structural_interval` | Exact linear programming optimization over workload-equivalence polytope $P_W(b) = \{p \ge 0, 1^Tp=1, Ap=b\}$ using HiGHS, independent PMF feasibility verification, and structural interval bounding. |

## Explicit Exclusions

The following elements from `adversarial-witness` were intentionally **not** ported:
- Paper I/II experiment runners and scripts.
- Paper I/II benchmark datasets, preprocessors, and result artifacts.
- Manuscript and documentation files (LaTeX, claim ledgers, trajectory figures).
- AIM / DPSynth synthesis adapters.
- Variable elimination factorized separation oracles and dual cutting-plane solvers (unless needed later).
