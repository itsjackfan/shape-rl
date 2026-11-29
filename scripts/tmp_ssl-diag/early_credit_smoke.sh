#!/bin/bash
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
