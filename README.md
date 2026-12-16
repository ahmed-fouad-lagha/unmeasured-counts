# Finite-sample certification of count targets from private marginal releases

A differentially private mechanism such as MST releases noisy marginal counts. Released marginals usually do not determine a count that was not released (an *unmeasured* count): they fix only an interval of possible values, the identified interval. This code certifies that interval from the noisy release alone, in finite samples and without a model of the data, and compares the certificates with the best width possible and with model-based intervals.

## Method

For a direction `w` over the released cells, weak LP duality bounds the target by `w'Ax` once the exact offset `max_x (c - A'w)(x)` is folded into one released scope. Max-sum message passing on a junction tree computes that offset exactly. With Gaussian noise of known scale, the certificate is `w'y ± z σ ||w||`.

The direction is the minimum-norm optimal dual at a reference:
- **Oracle:** the reference is the true marginals. This direction attains the lower bound.
- **Fission:** the reference is the projection of `f = y + τW` onto the marginal cone, and the certificate is computed on the independent half `g = y − W/τ`.
- **Data-free:** the reference is the uniform distribution.

## Layout

| Path | Contents |
|---|---|
| `src/private_structural_identification/junction_tree.py` | identification LP in count form; exact max over the domain |
| `src/private_structural_identification/certificates.py` | directions, the Gaussian certificate, fission, the BOX baseline |
| `src/private_structural_identification/releases.py` | MST as distributed with Private-PGM (zCDP, compression, private tree) |
| `src/private_structural_identification/datasets.py` | benchmark datasets and targets |
| `tests/` | closed-form check against Dobra–Fienberg bounds; exact dual feasibility; optimality against the full-table problem; coverage; MST structure |
| `experiments/coverage.py` | coverage and width under real MST releases (main study) |
| `experiments/lower_bound.py` | numerical check that the oracle certificate attains the lower bound |
| `experiments/napsu_mq.py` | NAPSU-MQ baseline, in its own environment (`requirements-napsu.txt`) |
| `results/` | outputs of the experiments, one folder per experiment |
| `manuscript/notes/` | theory notes: lower bound, validity under MST and fission, fission efficiency, related work, point coverage |

## Reproduce

```bash
uv sync --extra dev
data/download.sh                       # benchmark datasets, checked against data/hd-datasets.sha256
uv run pytest
PYTHONPATH=src uv run python experiments/lower_bound.py results/lower_bound/lower_bound.csv
PYTHONPATH=src uv run python experiments/coverage.py results/coverage/nltcs_eps1.csv nltcs 1.0 300
```

The PoPETs-era library, the experiments of the dissertation chapter, and the exploratory checks are kept at git tag `pre-icml-refactor`.
