#!/bin/bash
#SBATCH --job-name=osr-vllm
#SBATCH --account=kempner_krajan_lab
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
# vLLM jobs: the environment rebuilt on lab storage on 2026-12-08 with the package versions of the dataset's sampler.
set -euo pipefail
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
cd "${SLURM_SUBMIT_DIR:?}/scripts/tmp_overnight-signed-reader"
export PATH="/n/holylabs/LABS/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-vllm-0.32.0/bin:$PATH"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "/scratch/$USER"
work=$(mktemp -d "/scratch/$USER/osr-vllm-${SLURM_JOB_ID:?}-XXXXXXXX")
trap 'rm -rf "$work"' EXIT
export TMPDIR="$work" TRITON_CACHE_DIR="$work/triton" VLLM_CACHE_ROOT="$work/vllm"
export FLASHINFER_WORKSPACE_BASE="$work/flashinfer" TORCHINDUCTOR_CACHE_DIR="$work/inductor"
export TORCH_EXTENSIONS_DIR="$work/extensions" CUDA_CACHE_PATH="$work/cuda"
python -u "$@"
