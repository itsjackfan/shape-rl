#!/bin/bash
# Launch one eval job for each equal-FLOP checkpoint of the ssl-hard arms that has no eval yet. The runs also save resume
# checkpoints every 10 steps (train.save_steps=10); those are never evaluated. An equal-FLOP checkpoint is the first step
# whose logged FLOP count crosses a multiple of EVERY (FlopBudget saves there), read each pass from the log_history of the
# arm's newest complete checkpoint (it has shape_state.pt; the log survives resumes).
# The eval then deletes the evaluated checkpoints except the newest complete one (eval.delete_evaluated). This script
# deletes nothing: resume-only checkpoints stay until the user decides on their deletion.
# Run from the ssl-hard worktree on a login node: bash scripts/tmp_ssl-hard/eval_watch.sh [interval_s]. Stop it by hand.
# A failed eval is not retried (its marker in eval_watch/ stays); remove the marker to retry.
set -uo pipefail
cd "$(dirname "$0")/../.."
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src
O=$(grep '^SHAPE_RL_OUTPUT_ROOT=' .env | cut -d= -f2)/ssl-hard
M=$O/eval_watch && mkdir -p "$M"
ARMS="grpo hcritic hvalue hkmeans"
EVERY=1.5e17
marks() {  # $1 = run dir -> the equal-FLOP checkpoint names, one per line
  python3 - "$1" "$EVERY" <<'EOF'
import json, sys
from pathlib import Path
run, every = Path(sys.argv[1]), float(sys.argv[2])
done = [d for d in run.glob("checkpoint-*") if (d / "shape_state.pt").exists()]
if done:
    newest = max(done, key=lambda d: int(d.name.split("-")[-1]))
    log = sorted({h["step"]: float(h["flops"]) for h in json.load(open(newest / "trainer_state.json"))["log_history"]
                  if "flops" in h}.items())
    mark = 0
    for step, flops in log:
        if flops // every > mark:
            mark = flops // every
            print(f"checkpoint-{step}")
EOF
}
while true; do
  for a in $ARMS; do
    for k in $(marks "$O/$a"); do
      c=$O/$a/$k
      [ -f "$c/shape_state.pt" ] || continue
      [ -f "$O/$a/eval/$k/results.json" ] || [ -f "$M/$a-$k" ] && continue
      echo "$(date '+%F %T') eval $a $k"
      timeout 300 uv run --no-sync --env-file .env python cluster/launch.py eval ablation=$a ckpt=$k \
        'data/eval=[gsm8k,math500,aime24,humaneval,mbpp,arc_challenge]' --gpus 2 --time 0-12:00:00 && touch "$M/$a-$k"
    done
  done
  sleep "${1:-600}"
done
