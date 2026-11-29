#!/bin/bash
#SBATCH -J ssl-diag-pytest
#SBATCH -p kempner_requeue
#SBATCH --account=kempner_krajan_lab

#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 0-01:00
# Run the selected tests with the GPU environment and node-local caches.
# Usage: sbatch --gres=gpu:1 scripts/tmp_ssl-diag/pytest_gpu.sbatch [PYTEST_ARGS ...]
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?}  # node-local; nothing cleans /scratch when a job ends
mkdir -p "$JOBDIR" && trap 'rm -rf "$JOBDIR"' EXIT
export TMPDIR=$JOBDIR/tmp TRITON_CACHE_DIR=$JOBDIR/triton && mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
export UV_NO_CACHE=1 VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=$JOBDIR
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src
uv run --no-sync --env-file .env pytest -q -p no:cacheprovider --tb=short -rfE "$@" 2>&1
