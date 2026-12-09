#!/bin/bash
#SBATCH --job-name=osr-gpu
#SBATCH --account=kempner_krajan_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -euo pipefail
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
cd "${SLURM_SUBMIT_DIR:?}/scripts/tmp_overnight-signed-reader"
v="$SCRATCHDIR/shape-rl/runs/fresh-temporal-sae-20261207"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=offline
export RUN="$SCRATCHDIR/shape-rl/runs/overnight-signed-reader-20261208"
mkdir -p "/scratch/$USER"
job_tmp=$(mktemp -d "/scratch/$USER/osr-${SLURM_JOB_ID}-XXXXXXXX")
trap 'rm -rf "$job_tmp"' EXIT
export TMPDIR="$job_tmp" CUDA_CACHE_PATH="$job_tmp/cuda" TRITON_CACHE_DIR="$job_tmp/triton"
"$v/venv/bin/python" -u "$@"
