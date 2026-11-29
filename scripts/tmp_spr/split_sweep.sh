#!/bin/bash
# spr-ent-split-tests / spr-attn-split-tests: one sweep per header, six variants each (attr.variant -> <ablation>/<variant>/).
# Run from the synced worktree on a FASRC login node: bash scripts/tmp_spr/split_sweep.sh
set -euo pipefail
Q="--queues=kempner_rtx:kempner_ydu_lab:nvidia_rtx_pro_6000_blackwell_server_edition --sbatch=--exclude=holygpu7c2313"
C="attr.data=ssl-1/s0-data attr.generate.n=8"
L="attr=loo attr.sets.step=1"
S="attr=shapley attr.sets.n_sets=256"
for sig in ent attn; do
  [ $sig = ent ] && qc=0.99 || qc=0.98
  A="ablation=spr-${sig}-split-tests attr/units=${sig}_split"
  uv run --env-file .env python cluster/launch.py attr $A $C attr.variant=loo-chunks     $L attr.units.mode=chunks attr.units.q=$qc attr.sets.sizes=[1,2]                       --shards 4 $Q
  uv run --env-file .env python cluster/launch.py attr $A $C attr.variant=shapley-chunks $S attr.units.mode=chunks attr.units.q=$qc attr.sets.sizes=[1,2] attr.sets.max_windows=4 --shards 4 $Q
  for m in tokens random; do
    uv run --env-file .env python cluster/launch.py attr $A $C attr.variant=loo-$m     $L attr.units.mode=$m attr.units.q=0.95 attr.sets.sizes=[1]                          --shards 4 $Q
    uv run --env-file .env python cluster/launch.py attr $A $C attr.variant=shapley-$m $S attr.units.mode=$m attr.units.q=0.95 attr.sets.sizes=[1] attr.sets.max_windows=16 --shards 4 $Q
  done
done
