#!/bin/bash
# Run Python commands without a GPU, in order. Each argument is one quoted command line that follows "python".
# Submit from the repository root:
#   sbatch -o LOG scripts/tmp_ssl-diag/cpu.sbatch "-m credit_studies.<folder>.<module> ARGS" ...
# An argument may hold several command lines separated by " ;; " (a chain, run in order). With
# --export=ALL,PARALLEL=<log prefix> the arguments run at the same time, argument k logging to <log prefix>_k.out.
# The test partition takes five jobs per user, so independent analyses can share one job this way.
#SBATCH --open-mode=append  # a requeued job appends to its log
#SBATCH -J ssl-diag/cpu
#SBATCH -p test
#SBATCH --account=kempner_krajan_lab
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 0-03:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src UV_NO_CACHE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1  # parallel scripts use one process per core
SNAP=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/$SLURM_JOB_ID
# The code this job runs, also after a requeue. Copy to a temporary folder and rename, so an interrupted copy is never reused.
[ -d "$SNAP" ] || { rm -rf "$SNAP.part" && mkdir -p "$SNAP.part" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP.part" {} + && cp -r src "$SNAP.part"/src && mv "$SNAP.part" "$SNAP"; }
export PYTHONPATH=$SNAP/src  # the packages come from the snapshot too
run_chain() {
  local chain=${1//scripts\/tmp_ssl-diag\//$SNAP/} cmd
  while [ -n "$chain" ]; do
    cmd=${chain%% ;; *}
    if [ "$cmd" = "$chain" ]; then chain=; else chain=${chain#* ;; }; fi
    echo "=== $cmd"
    eval "uv run --no-sync --env-file .env python $cmd"
  done
}
if [ -z "${PARALLEL:-}" ]; then
  for chain in "$@"; do run_chain "$chain"; done
  exit
fi
k=0; pids=()
for chain in "$@"; do
  k=$((k + 1))
  run_chain "$chain" > "${PARALLEL}_$k.out" 2>&1 &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit $status
