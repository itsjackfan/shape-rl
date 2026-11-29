#!/bin/bash
# Run analysis scripts of ssl-diag on one GPU: each argument is one quoted command line (python ...), run in order.
# Submit from the ssl-diag worktree: sbatch --gres=gpu:<type>:1 -o <log> scripts/tmp_ssl-diag/py.sbatch "script.py --args" ...
#SBATCH --open-mode=append  # a requeued job appends to its log (review, approved 2026-11-17)
#SBATCH -J ssl-diag/probe
#SBATCH -p kempner_requeue
#SBATCH --account=kempner_krajan_lab
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 0-01:30
#SBATCH --requeue
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?}  # node-local; nothing cleans /scratch when a job ends (Kempner handbook, storage use by agents)
mkdir -p "$JOBDIR" && trap 'rm -rf "$JOBDIR"' EXIT
export TMPDIR=$JOBDIR/tmp TRITON_CACHE_DIR=$JOBDIR/triton && mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=$JOBDIR  # as cluster/run.sbatch: no FlashInfer JIT into the lab cache
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src UV_NO_CACHE=1
O=$(grep '^SHAPE_RL_OUTPUT_ROOT=' .env | cut -d= -f2)
C=$O/ssl-cluster
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export O C
SNAP=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/$SLURM_JOB_ID
# the code this job runs, also after a requeue; copied to a temporary folder and renamed, so a preemption during the copy
# cannot leave a partial snapshot that a requeued run would reuse (2026-11-20: the planted arm failed that way)
[ -d "$SNAP" ] || { rm -rf "$SNAP.part" && mkdir -p "$SNAP.part" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP.part" {} + && cp -r src "$SNAP.part"/src && mv "$SNAP.part" "$SNAP"; }
export PYTHONPATH=$SNAP/src  # shape_rl from the snapshot too (review, approved 2026-11-17)
# WARM is a colon-separated list of folders. Read their .npy files once in order. Cold memory-mapped random reads from
# netscratch run at about 1 MB/s and a training job stood still for 20 minutes (2026-11-27); a sequential read takes seconds.
if [ -n "${WARM:-}" ]; then
  IFS=: read -r -a folders <<< "$WARM"
  for folder in "${folders[@]}"; do cat "$folder"/*.npy > /dev/null; done
fi
for cmd in "$@"; do
  cmd=${cmd//scripts\/tmp_ssl-diag\//$SNAP/}
  echo "=== $cmd"
  eval "uv run --no-sync --env-file .env python $cmd"
done
