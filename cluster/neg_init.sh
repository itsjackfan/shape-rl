#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
log=${1:?usage: bash cluster/neg_init.sh /absolute/path/to/human-written-log [--submit]}
mode=${2:---prepare}
case "$mode" in --prepare|--submit) ;; *) echo "Expected --prepare or --submit" >&2; exit 2 ;; esac
export UV_PROJECT_ENVIRONMENT=/n/holylabs/ydu_lab/Lab/jfan425/shape-rl/spr/.venv
[ -f .env ] || { echo "Missing $PWD/.env (needs WANDB_API_KEY, HF_HOME)" >&2; exit 2; }
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" UV_NO_CACHE=1
export HF_HOME=${HF_HOME:-/n/holylabs/ydu_lab/Lab/jfan425/hf_cache}
export PYTHONDONTWRITEBYTECODE=1
uv run --no-sync python - "$log" <<'PY'
import sys
from pathlib import Path
from omegaconf import OmegaConf
from shape_rl import paths

log = Path(sys.argv[1])
assert log.is_absolute(), 'Supply an absolute path to the human-written log'
paths.check_logged(log, 'weight', 'neg-init')
configs = sorted(Path('configs/weight_runs').glob('neg-init-*.yaml'))
assert len(configs) == 38
outputs = []
for file in configs:
    cfg = OmegaConf.load(file)
    assert (cfg.exp, cfg.ablation) == ('weight', 'neg-init')
    assert cfg.train.save_steps == 8
    output = paths.run_dir(cfg)
    if output.exists():
        continue
    outputs.append(output)
assert len(set(outputs)) == len(outputs)
print(f'Parent log entry checked; {len(outputs)} runs to launch, {38 - len(outputs)} already complete.')
PY
snapshot=/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/snapshots/neg-init-$(date +%Y%m%d-%H%M%S)
bash cluster/freeze_pilot.sh "$snapshot"
cd "$snapshot"
export PYTHONPATH="$PWD/src"
for config in configs/weight_runs/neg-init-*.yaml; do
  name=${config#configs/}
  variant=$(basename "$config" .yaml); variant=${variant#neg-init-}
  [ -d "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/weight/neg-init/$variant" ] && continue
  squeue -u "$USER" -h -o %j | grep -qx "weight/neg-init/$variant" && continue
  command=(uv run --no-sync python cluster/launch.py train
    --config-name "${name%.yaml}" --gpus 2 --time "${NEG_INIT_TIME:-03:00:00}"
    --queues kempner_rtx:kempner_ydu_lab:nvidia_rtx_pro_6000_blackwell_server_edition "log_path=$log")
  printf 'cd %q && ' "$snapshot"
  printf '%q ' "${command[@]}"
  printf '\n'
  if [ "$mode" = --submit ]; then
    "${command[@]}"
  fi
done
