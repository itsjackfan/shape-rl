#!/bin/bash
# Run one Python command chain per argument in parallel. Separate sequential commands within an argument with " ;; ".
# Set -c and --mem for all chains combined. A program that reads SLURM_CPUS_PER_TASK sees the whole allocation.
# Set its own worker count per process so concurrent chains fit those cores.
# Usage: sbatch -c N --mem M -o LOG scripts/tmp_ssl-diag/cpupack.sbatch "a.py ..." "b.py ..."
#SBATCH --open-mode=append
#SBATCH -J ssl-diag/cpupack
#SBATCH -p test
#SBATCH --account=kempner_krajan_lab
#SBATCH -t 0-05:00
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est UV_NO_CACHE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SNAP=/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/code/$SLURM_JOB_ID
[ -d "$SNAP" ] || { rm -rf "$SNAP.part" && mkdir -p "$SNAP.part" && find scripts/tmp_ssl-diag -maxdepth 1 -name '*.py' -exec cp -t "$SNAP.part" {} + && cp -r src "$SNAP.part"/src && mv "$SNAP.part" "$SNAP"; } || exit 1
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
