#!/bin/bash
# Run Python commands on one GPU, in order. Each argument is one quoted command line that follows "python".
# Submit from the repository root:
#   sbatch --gres=gpu:1 -o LOG scripts/tmp_ssl-diag/py.sbatch "-m credit_studies.<folder>.<module> ARGS" ...
#SBATCH --open-mode=append  # a requeued job appends to its log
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
JOBDIR=/scratch/$USER/${SLURM_JOB_ID:?}  # node-local; nothing cleans /scratch when a job ends
mkdir -p "$JOBDIR" && trap 'rm -rf "$JOBDIR"' EXIT
export TMPDIR=$JOBDIR/tmp TRITON_CACHE_DIR=$JOBDIR/triton && mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR"
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=$JOBDIR  # no FlashInfer JIT into the shared cache
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src UV_NO_CACHE=1
O=$(grep '^SHAPE_RL_OUTPUT_ROOT=' .env | cut -d= -f2)
C=$O/ssl-cluster
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
export O C
SNAP=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/$SLURM_JOB_ID
# The code this job runs, also after a requeue: a copy of src named after the job id. The copy is made in a temporary
# folder and renamed, so a preemption during the copy cannot leave a partial snapshot that a requeued run would reuse.
# A launcher can create the folder before the job starts to pin another code copy.
[ -d "$SNAP" ] || { rm -rf "$SNAP.part" && mkdir -p "$SNAP.part" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP.part" {} + && cp -r src "$SNAP.part"/src && mv "$SNAP.part" "$SNAP"; }
export PYTHONPATH=$SNAP/src  # the packages come from the snapshot too
# WARM is a colon-separated list of folders. Read their .npy files once, in order: random memory-mapped reads from
# network storage are slow until the files are cached, and a sequential read takes seconds.
if [ -n "${WARM:-}" ]; then
  IFS=: read -r -a folders <<< "$WARM"
  for folder in "${folders[@]}"; do cat "$folder"/*.npy > /dev/null; done
fi
for cmd in "$@"; do
  cmd=${cmd//scripts\/tmp_ssl-diag\//$SNAP/}
  echo "=== $cmd"
  eval "uv run --no-sync --env-file .env python $cmd"
done
