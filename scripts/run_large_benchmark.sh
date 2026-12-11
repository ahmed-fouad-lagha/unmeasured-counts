#!/usr/bin/env bash
# Large benchmark for the server (CPU-bound; a GPU is not used).
#
#   bash scripts/run_large_benchmark.sh [WORKERS]
#
# Every run resumes: rerunning the same command skips finished conditions, so the
# script can be restarted after an interruption. Results go to results/large_benchmark*.
# Expected cost: about 450 CPU-hours for run A, a few for B and C.
set -euo pipefail
cd "$(dirname "$0")/.."
WORKERS="${1:-$(nproc)}"

# 1. Environment (same versions as uv.lock) and data.
uv sync --extra optimization --extra baselines --extra dev
[ -f data/raw/hd-datasets/adult.csv ] || bash scripts/download_hd_datasets.sh
sha256sum -c data/hd-datasets.sha256

# 2. Quick self-check before the long run.
PYTHONPATH=src uv run python -W ignore -m pytest -q tests/test_factored.py tests/test_pilot.py

export PYTHONPATH=src:experiments
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cpu
# One BLAS thread per worker: the parallelism is across conditions.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# A. Main grid: n = 10,000, epsilon in {0.1, 1, 10}, both noises, both workloads,
#    10 targets of each kind, 10 pilots x 50 releases per condition.
uv run python -W ignore experiments/20_large_benchmark.py --workers "$WORKERS" \
  --datasets adult salary msnbc fire nltcs --output-dir results/large_benchmark 2>&1 \
  | tee -a results/large_benchmark.log

# B. Sample-size sweep on two datasets (i.i.d. draws from the population).
uv run python -W ignore experiments/20_large_benchmark.py --workers "$WORKERS" \
  --datasets adult nltcs --workloads mst --epsilons 1.0 --sample-sizes 1000 100000 \
  --allow-oversampling --output-dir results/large_benchmark_n_sweep 2>&1 \
  | tee -a results/large_benchmark_n_sweep.log

# C. The small dataset at its own size.
uv run python -W ignore experiments/20_large_benchmark.py --workers "$WORKERS" \
  --datasets titanic --sample-sizes 1000 --output-dir results/large_benchmark_titanic 2>&1 \
  | tee -a results/large_benchmark_titanic.log

echo "Done. Bring back the folders results/large_benchmark*, e.g. with:"
echo "  tar czf large_benchmark_results.tgz results/large_benchmark*"
