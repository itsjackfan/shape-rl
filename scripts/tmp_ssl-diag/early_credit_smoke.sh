#!/bin/bash
# Submit a one-GPU sampling check for the first N problems in the ID list and print its job ID.
# Usage: bash scripts/tmp_ssl-diag/early_credit_smoke.sh IDS N OUT ROLLOUT
# N is 1 to 4. OUT must have no existing dataset manifest so the check counts every request on this invocation.
set -euo pipefail
if [[ $# != 4 ]]; then
    echo "Usage: $0 IDS N OUT ROLLOUT" >&2
    exit 2
fi
ids=$(realpath -- "$1")
out=$(realpath -m -- "$3")
rollout=$(realpath -- "$4")
cd "$(dirname "$0")/../.."
job=$(sbatch --parsable --job-name=early-credit-engine-smoke \
    --partition=kempner_h200 --account=kempner_krajan_lab --gres=gpu:nvidia_h200:1 \
    --no-requeue --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=80G --time=03:00:00 \
    --output="${out}-%j.log" scripts/tmp_ssl-diag/early_credit_open.sbatch \
    --engine-smoke "$out" --ids "$ids" --limit "$2" --rollout "$rollout" --problems-in-flight 4)
printf '%s\n' "${job%%;*}"
