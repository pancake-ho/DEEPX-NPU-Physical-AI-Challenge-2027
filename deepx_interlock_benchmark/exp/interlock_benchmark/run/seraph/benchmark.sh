#!/usr/bin/env bash
#SBATCH --job-name=deepx-test
#SBATCH --partition=batch_eebme_ugrad
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=1-0
#SBATCH --output=logs/interlock_test/slurm-%x-%j.out

set -euo pipefail
mkdir -p logs/interlock_test

# With sbatch, BASH_SOURCE points to the Slurm spool copy. Use the submit directory.
submit_dir=${SLURM_SUBMIT_DIR:-"$PWD"}
if [[ -f "$submit_dir/run_benchmark.py" ]]; then
    benchmark_dir="$submit_dir"
elif [[ -f "$submit_dir/exp/interlock_benchmark/run_benchmark.py" ]]; then
    benchmark_dir="$submit_dir/exp/interlock_benchmark"
elif [[ -z "${SLURM_JOB_ID:-}" ]]; then
    benchmark_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
else
    printf '%s\n' 'Submit from the repo root or exp/interlock_benchmark.' >&2
    exit 2
fi
cd -- "$benchmark_dir"

conda_executable=${CONDA_EXE:-conda}
if ! command -v "$conda_executable" >/dev/null; then
    printf '%s\n' 'Conda executable is unavailable in this job. Initialize your Seraph Conda installation before submitting.' >&2
    exit 2
fi
conda_env="$(python3 -c 'from config import SERAPH_CONDA_ENV; print(SERAPH_CONDA_ENV)')"
exec "$conda_executable" run --no-capture-output --name "$conda_env" \
    python -u run_benchmark.py --device cuda "$@"
