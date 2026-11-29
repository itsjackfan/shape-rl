#!/bin/bash
# Run Python commands concurrently on one GPU when a single process leaves it idle between forward passes.
# Each process holds its own weights and work buffers. Allow for their combined GPU and host memory.
# Usage: sbatch --gres=gpu:1 -o LOG scripts/tmp_ssl-diag/pack.sbatch "a.py ..." "b.py ..."
#SBATCH --open-mode=append  # a requeued job appends to its log
#SBATCH -J ssl-diag/pack
#SBATCH -p kempner_requeue
#SBATCH --account=kempner_krajan_lab
#SBATCH -c 12
#SBATCH --mem=64G
#SBATCH -t 0-04:00
#SBATCH --requeue
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?}  # node-local; nothing cleans /scratch when a job ends
mkdir -p "$JOBDIR" && trap 'rm -rf "$JOBDIR"' EXIT
export TMPDIR=$JOBDIR/tmp TRITON_CACHE_DIR=$JOBDIR/triton && mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src UV_NO_CACHE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2  # the processes share the job's cores
nvidia-smi --query-gpu=name,memory.total,compute_mode --format=csv,noheader
SNAP=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/$SLURM_JOB_ID
[ -d "$SNAP" ] || { rm -rf "$SNAP.part" && mkdir -p "$SNAP.part" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP.part" {} + && cp -r src "$SNAP.part"/src && mv "$SNAP.part" "$SNAP"; } || exit 1
export PYTHONPATH=$SNAP/src  # the packages come from the snapshot too
pids=()
for cmd in "$@"; do
  cmd=${cmd//scripts\/tmp_ssl-diag\//$SNAP/}
  echo "=== $cmd"
  eval "uv run --no-sync --env-file .env python $cmd" &
  pids+=($!)
done
( sleep 300; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader ) &  # GPU use after 5 minutes
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
