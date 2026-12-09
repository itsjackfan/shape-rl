#!/bin/bash
# Submit one panel eval per finished checkpoint-16 once the panel exists; idempotent.
root=/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/weight
code=/n/holylabs/ydu_lab/Lab/jfan425/shape-rl/weight
panel=$root/panel/panel.json
until [ -f "$panel" ]; do sleep 300; done
[ -f $out/.submitted ] 2>/dev/null
while true; do
  for ckpt in $root/neg-init/*/checkpoint-16 $root/neg-init/*/checkpoint-8; do
    case $ckpt in */data-*) continue;; esac
    [ -d "$ckpt" ] || continue
    run=$(basename $(dirname $ckpt)); step=${ckpt##*-}
    out=$root/panel/eval/$run/step-$step
    [ -f "$out/results.json" ] || [ -f "$out/.submitted" ] && continue
    mkdir -p "$out" && touch "$out/.submitted"
    sbatch --job-name=weight/neg-init/eval-$run-$step --partition=kempner_rtx --account=kempner_ydu_lab \
      --time=04:00:00 --output=$root/slurm/eval-$run-$step-%j.out --chdir=$code \
      $code/cluster/panel_eval.sbatch eval --panel $panel --pretrained $ckpt --output $out
  done
  sleep 900
done
