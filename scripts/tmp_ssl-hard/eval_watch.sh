#!/bin/bash
# Launch one eval job for each equal-FLOP checkpoint of the ssl-hard arms that has no eval yet, and delete superseded
# resume checkpoints. The runs save resume checkpoints every 10 steps (train.save_steps=10); those are never evaluated.
# An equal-FLOP checkpoint is the first step whose logged FLOP count crosses a multiple of EVERY (FlopBudget saves there),
# read each pass from the log_history of the arm's newest complete checkpoint (it has shape_state.pt; the log survives
# resumes).
# Deletion (approved by Kaden, 2026-11-09): a complete checkpoint that is not an equal-FLOP checkpoint and is older than
# the arm's newest complete checkpoint. Equal-FLOP checkpoints are deleted only by the eval (eval.delete_evaluated: each
# evaluated checkpoint except the newest complete one). Incomplete checkpoints (a save cut by preemption) are kept.
# Run from the ssl-hard worktree on a login node: bash scripts/tmp_ssl-hard/eval_watch.sh [interval_s]. Stop it by hand.
# A failed eval is not retried (its marker in eval_watch/ stays); remove the marker to retry.
set -uo pipefail
cd "$(dirname "$0")/../.."
export UV_PROJECT_ENVIRONMENT=/n/netscratch/kempner_krajan_lab/Lab/kzheng/venvs/shape-rl-ssl-est PYTHONPATH=$PWD/src
O=$(grep '^SHAPE_RL_OUTPUT_ROOT=' .env | cut -d= -f2)/ssl-hard
M=$O/eval_watch && mkdir -p "$M"
ARMS="grpo hcritic hvalue hkmeans hkmeans-lam1"
EVERY=1.5e17
ckpts() {  # $1 = marks | prune, $2 = run dir. marks: print the equal-FLOP checkpoint names. prune: delete as above.
  python3 - "$1" "$2" "$EVERY" <<'EOF'
import json, re, shutil, sys
from pathlib import Path
mode, run, every = sys.argv[1], Path(sys.argv[2]), float(sys.argv[3])
step = lambda d: int(d.name.split("-")[-1])
done = [d for d in run.glob("checkpoint-*") if re.fullmatch(r"checkpoint-\d+", d.name) and (d / "shape_state.pt").exists()]
if not done:
    sys.exit()
newest = max(done, key=step)
log = sorted({h["step"]: float(h["flops"]) for h in json.load(open(newest / "trainer_state.json"))["log_history"]
              if "flops" in h}.items())
assert log and log[-1][0] == step(newest), f"{newest}: log ends at step {log[-1][0] if log else None}"
marks, mark = [], 0
for s, flops in log:
    if flops // every > mark:
        mark = flops // every
        marks.append(s)
if mode == "marks":
    print("\n".join(f"checkpoint-{s}" for s in marks))
else:
    for d in sorted(done, key=step):
        if step(d) < step(newest) and step(d) not in marks:
            print(f"delete resume checkpoint {d} (newest complete: {newest.name})", flush=True)
            shutil.rmtree(d)
EOF
}
while true; do
  for a in $ARMS; do
    for k in $(ckpts marks "$O/$a"); do
      c=$O/$a/$k
      [ -f "$c/shape_state.pt" ] || continue
      [ -f "$O/$a/eval/$k/results.json" ] || [ -f "$M/$a-$k" ] && continue
      echo "$(date '+%F %T') eval $a $k"
      timeout 300 uv run --no-sync --env-file .env python cluster/launch.py eval ablation=$a ckpt=$k \
        'data/eval=[gsm8k,math500,aime24,humaneval,mbpp,arc_challenge]' --gpus 2 --time 0-12:00:00 && touch "$M/$a-$k"
    done
    ckpts prune "$O/$a" | sed "s/^/$(date '+%F %T') /"
  done
  sleep "${1:-600}"
done
