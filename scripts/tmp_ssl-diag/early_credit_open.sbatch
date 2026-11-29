#!/bin/bash
#SBATCH --partition=kempner_requeue
#SBATCH --account=kempner_krajan_lab
#SBATCH --gres=gpu:nvidia_h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --requeue
#SBATCH --open-mode=append
# Build continuation records for one shard. With --engine-smoke, check request counts in a fresh output directory.
# Usage: sbatch scripts/tmp_ssl-diag/early_credit_open.sbatch --ids FILE --rollout DIR --output DIR [OPTIONS]
# For an array, --shards is the total worker count and the array index selects the shard.
# Smoke usage: sbatch scripts/tmp_ssl-diag/early_credit_open.sbatch --engine-smoke DIR --ids FILE --rollout DIR
# This mode prices all requests, checks that sampling completes them, and writes the restart-check JSON beside DIR.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
lab=/n/netscratch/kempner_krajan_lab/Lab/kzheng
jobtmp=$(mktemp -d "/scratch/${USER}-early-credit-${SLURM_JOB_ID}-XXXXXX")
trap 'rm -rf -- "$jobtmp"' EXIT
export TMPDIR="$jobtmp" TRITON_CACHE_DIR="$jobtmp/triton" TORCHINDUCTOR_CACHE_DIR="$jobtmp/inductor"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE="$jobtmp"
export HF_HOME="$lab/.cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset FLA_DIR PYTHONOPTIMIZE
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
py="$lab/venvs/shape-rl-ssl-est/bin/python"
builder=scripts/tmp_ssl-diag/early_credit_build.py
if [[ ${1:-} == --engine-smoke ]]; then
    out=$2
    shift 2
    if [[ -e "$out/manifest.json" ]]; then
        echo "The engine smoke needs a fresh output directory: $out" >&2
        exit 1
    fi
    "$py" "$builder" --output "$out" "$@" --plan-only
    "$py" "$builder" --output "$out" "$@" --verify-smoke-plan "$out-plan-coverage.json"
    "$py" scripts/tmp_ssl-diag/early_credit_score.py --dataset "$out" \
        --restart-checks-only --output "$out-restart-checks.json"
else
    "$py" "$builder" --shard "${SLURM_ARRAY_TASK_ID:-0}" "$@"
fi
