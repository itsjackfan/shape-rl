#!/bin/bash
#SBATCH --job-name=osr-cpu
#SBATCH --account=wattenberg_lab
#SBATCH --partition=sapphire
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:00:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}/scripts/tmp_overnight-signed-reader"
v="$SCRATCHDIR/shape-rl/runs/fresh-temporal-sae-20261207"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export PYTHONDONTWRITEBYTECODE=1 RUN="$SCRATCHDIR/shape-rl/runs/overnight-signed-reader-20261208"
exec "$v/venv/bin/python" -u "$@"
