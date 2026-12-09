#!/bin/bash
# Usage: sbatch --chdir <checkout> cluster/panel_eval.sbatch select|eval [panel_eval.py arguments]
#SBATCH --job-name=weight/neg-init/panel
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
set -euo pipefail
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" UV_NO_CACHE=1 PYTHONDONTWRITEBYTECODE=1
export UV_PROJECT_ENVIRONMENT=/n/holylabs/ydu_lab/Lab/jfan425/shape-rl/spr/.venv
export TOKENIZERS_PARALLELISM=false VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=/scratch/$SLURM_JOB_ID
export TMPDIR=/scratch/$SLURM_JOB_ID/tmp TRITON_CACHE_DIR=/scratch/$SLURM_JOB_ID/triton
export TORCHINDUCTOR_CACHE_DIR=/scratch/$SLURM_JOB_ID/inductor VLLM_CACHE_ROOT=/scratch/$SLURM_JOB_ID/vllm
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
uv run --no-sync --env-file .env python scripts/tmp_weight/signal_probe.py "$@"
