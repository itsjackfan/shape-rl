#!/bin/bash
# Run CPU analysis scripts of ssl-diag: each argument is one quoted command line (python ...), run in order.
# Submit from the ssl-diag worktree: sbatch -o <log> scripts/tmp_ssl-diag/cpu.sbatch "script.py --args" ...
# An argument may hold several command lines separated by " ;; " (a chain, run in order). With
# --export=ALL,PARALLEL=<log prefix> the arguments run at the same time, argument k logging to <log prefix>_k.out:
# the test partition takes five jobs per user in all, so independent analyses share one job (2026-11-27).
#SBATCH --open-mode=append  # a requeued job appends to its log (review, approved 2026-11-17)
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
[ -d "$SNAP" ] || { mkdir -p "$SNAP" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP" {} + && cp -r src "$SNAP"/src; }  # the code this job runs, also after a requeue
export PYTHONPATH=$SNAP/src  # shape_rl from the snapshot too (review, approved 2026-11-17)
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
