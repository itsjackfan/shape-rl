#!/bin/bash
# Offline value-head calibration and within-problem AUROC along responses (scripts/tmp_ssl-diag/value_probe.py).
# Submit from the ssl-diag worktree: sbatch --gres=gpu:<type>:1 -o <log> scripts/tmp_ssl-diag/ckpt_diag.sbatch
#SBATCH -J ssl-diag/value-probe
#SBATCH -p kempner_requeue
#SBATCH --account=kempner_krajan_lab
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 0-01:30
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
export TMPDIR=/scratch/$SLURM_JOB_ID/tmp TRITON_CACHE_DIR=/scratch/$SLURM_JOB_ID/triton && mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src UV_NO_CACHE=1
O=$(grep '^SHAPE_RL_OUTPUT_ROOT=' .env | cut -d= -f2)
C=$O/ssl-cluster
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv run --no-sync --env-file .env python scripts/tmp_ssl-diag/value_probe.py --out "$O/ssl-diag/value_probe" \
  --rollouts "$O/cf-data/full" --heads critic="$C/b3-head/head_seed0.pt" value="$C/c2-head/head_seed0.pt" kmeans="$C/c3-head/head_seed0.pt"
