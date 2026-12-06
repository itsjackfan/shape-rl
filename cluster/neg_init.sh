#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
log=${1:?usage: bash cluster/neg_init.sh /absolute/path/to/human-written-log [--submit]}
mode=${2:---prepare}
case "$mode" in --prepare|--submit) ;; *) echo "Expected --prepare or --submit" >&2; exit 2 ;; esac
export UV_PROJECT_ENVIRONMENT=/n/holylabs/ydu_lab/Lab/jfan425/shape-rl/spr/.venv
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" UV_NO_CACHE=1 UV_NO_ENV_FILE=1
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
configs = sorted(Path('configs/weight_runs').glob('neg-init-sampled8-*.yaml'))
assert len(configs) == 24
outputs = []
for file in configs:
    cfg = OmegaConf.load(file)
    assert (cfg.exp, cfg.ablation) == ('weight', 'neg-init')
    assert cfg.objective.estimator.draws == 8
    output = paths.run_dir(cfg)
    if output.exists():
        raise FileExistsError(output)
    outputs.append(output)
assert len(set(outputs)) == 24
print('Parent log entry checked; all 24 output directories are new.')
PY
snapshot=/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/snapshots/neg-init-$(date +%Y%m%d-%H%M%S)
bash cluster/freeze_pilot.sh "$snapshot"
cd "$snapshot"
export PYTHONPATH="$PWD/src"
for config in configs/weight_runs/neg-init-sampled8-*.yaml; do
  name=${config#configs/}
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
