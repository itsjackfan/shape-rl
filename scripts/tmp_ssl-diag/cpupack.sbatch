#!/bin/bash
# Run several ssl-diag CPU commands AT ONCE in one job (each argument is one quoted command line; they run in parallel).
# The CPU twin of pack.sbatch, for when the test partition's per-user job limit binds. Set -c and --mem at submission.
# A script that sets its own thread count from SLURM_CPUS_PER_TASK needs a per-process count (cat_premise.py: PREMISE_THREADS).
# Submit from the ssl-diag worktree: sbatch -c N --mem M -o <log> scripts/tmp_ssl-diag/cpupack.sbatch "a.py ..." "b.py ..."
#SBATCH --open-mode=append
#SBATCH -J ssl-diag/cpupack
#SBATCH -p test
#SBATCH --account=kempner_krajan_lab
#SBATCH -t 0-05:00
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est UV_NO_CACHE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SNAP=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/$SLURM_JOB_ID
[ -d "$SNAP" ] || { mkdir -p "$SNAP" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP" {} + && cp -r src "$SNAP"/src; }  # the code this job runs
export PYTHONPATH=$SNAP/src
pids=()
for cmd in "$@"; do  # an argument may chain commands with " ;; ": they run one after another, the chains in parallel
  cmd=${cmd//scripts\/tmp_ssl-diag\//$SNAP/}
  (
    rc_=0
    while IFS= read -r c; do
      echo "=== $c"
      eval "uv run --no-sync --env-file .env python $c" || rc_=1
    done < <(printf '%s\n' "$cmd" | sed 's/ ;; /\n/g')
    exit $rc_
  ) &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
exit $rc
