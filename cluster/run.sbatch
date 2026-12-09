#!/bin/bash
# Run a training, evaluation or dataset job in its submission directory.
# Usage: bash cluster/run.sbatch --launch ENTRY [launcher options] [Hydra overrides]
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --nodes=1
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 UV_NO_CACHE=1
uv_opts=(--no-sync)
if [ "${UV_NO_ENV_FILE:-0}" != 1 ]; then
  uv_opts+=(--env-file .env)
fi

pilot_command() {
  uv run "${uv_opts[@]}" python - "$@" <<'PY'
import argparse
import runpy
import sys

from hydra import compose, initialize_config_dir
from shape_rl import data, paths

mode, entry, *arguments = sys.argv[1:]
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument("--sbatch", default="")
parser.add_argument("--config-name", default=None)
options, remaining = parser.parse_known_args(arguments)
overrides = [arg for arg in remaining if "=" in arg and not arg.startswith("--")]
with initialize_config_dir(config_dir=str(paths.ROOT / "configs"), version_base=None):
    cfg = compose(options.config_name or entry, overrides=overrides)
launcher = runpy.run_path(str(paths.ROOT / "cluster/launch.py"))
launcher["check_frozen"](required=data.is_pilot(cfg))
root = launcher["pilot_storage"](cfg, options.sbatch)
if mode == "launch":
    launcher["main"]([entry, *arguments])
else:
    print(root)
PY
}

if [ "${1:-}" = --launch ]; then
  shift
  export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
  pilot_command launch "$@"
  exit
fi

cd "$SLURM_SUBMIT_DIR"
module load cuda/12.9.1-fasrc01 cudnn/9.10.2.21_cuda12-fasrc01 gcc/14.2.0-fasrc01
export HF_ALLOW_CODE_EVAL=1 TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export PYTHONPATH="$SLURM_SUBMIT_DIR/src${PYTHONPATH:+:$PYTHONPATH}"  # this worktree's code, also with a venv shared by worktrees
export UV_NO_CACHE=1  # uv run --no-sync needs no cache; a stale NFS flock on the shared uv cache can block it
export VLLM_USE_FLASHINFER_SAMPLER=0 FLASHINFER_WORKSPACE_BASE=/scratch/$SLURM_JOB_ID  # no FlashInfer JIT into ~/.cache
export TMPDIR=/scratch/$SLURM_JOB_ID/tmp TRITON_CACHE_DIR=/scratch/$SLURM_JOB_ID/triton
export TORCHINDUCTOR_CACHE_DIR=/scratch/$SLURM_JOB_ID/inductor
mkdir -p "$TMPDIR" "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR"
N=${SLURM_GPUS_ON_NODE:-0}
entry=$1; shift
config_name=()
if [ "${1:-}" != "${1#--config-name=}" ]; then
  config_name=("$1"); shift
fi
pilot=${SHAPE_RL_PILOT:-0}
for override in "$@"; do
  case "$override" in
    +pilot=*|pilot=*|++pilot=*|objective=step_credit) pilot=1 ;;
  esac
done
if [ "$pilot" = 1 ]; then
  output_root=$(pilot_command check "$entry" "$@")
  set -- "$@" "output_root=$output_root" 'hydra.run.dir=${output_root}/${exp}/slurm' hydra/job_logging=disabled hydra.output_subdir=null
  export CREDIT_KERNEL_TABLE="$PWD/src/credit/kernel_table"
  export FLA_CONFIG_DIR="$CREDIT_KERNEL_TABLE" FLA_CACHE_MODE=fuzzy
  export PYTHONPATH="$PYTHONPATH${FLA_DIR:+:$FLA_DIR}"
  export VLLM_CACHE_ROOT=/scratch/$SLURM_JOB_ID/vllm XDG_CACHE_HOME=/scratch/$SLURM_JOB_ID/cache
  export VLLM_CONFIG_ROOT=/scratch/$SLURM_JOB_ID/vllm-config VLLM_NO_USAGE_STATS=1
  export WANDB_DIR=/scratch/$SLURM_JOB_ID/wandb
  export WANDB_CACHE_DIR=$WANDB_DIR/cache WANDB_DATA_DIR=$WANDB_DIR/data WANDB_CONFIG_DIR=$WANDB_DIR/config
  export TORCH_HOME=/scratch/$SLURM_JOB_ID/torch CUDA_CACHE_PATH=/scratch/$SLURM_JOB_ID/cuda
  export MPLCONFIGDIR=/scratch/$SLURM_JOB_ID/matplotlib HF_MODULES_CACHE=/scratch/$SLURM_JOB_ID/hf_modules
fi
if [ "$pilot" = 1 ] || [ -f frozen.json ]; then
  uv run "${uv_opts[@]}" python - <<'PY'
import runpy
import credit
import shape_rl
from pathlib import Path

launcher = runpy.run_path("cluster/launch.py")
launcher["check_frozen"](required=True)
root = Path.cwd()
for package in (shape_rl, credit):
    source = Path(package.__file__).resolve()
    if not source.is_relative_to(root / "src"):
        raise RuntimeError(f"Frozen job imported {package.__name__} from {source}")
    print(f"pilot import {package.__name__}: {source.parent}", flush=True)
print(f"pilot kernels: {root / 'src/credit/kernel_table'}", flush=True)
PY
fi
# Jobs share the environment. Synchronizing dependencies during a run could change another job's packages.
if [ "$entry" = train ]; then
  port=$((29500 + SLURM_JOB_ID % 10000))
  uv run "${uv_opts[@]}" accelerate launch --config_file cluster/zero3.yaml --num_processes "$N" \
    --main_process_port "$port" -m shape_rl.train "${config_name[@]}" train.use_vllm=true "$@"
elif [ "$entry" = eval ]; then
  uv run "${uv_opts[@]}" python -m shape_rl.evaluate eval.backend=vllm \
    "eval.backend_args='tensor_parallel_size=$N,gpu_memory_utilization=0.85'" "$@"
elif [ "$entry" = rollout ]; then
  uv run "${uv_opts[@]}" python -m shape_rl.rollout "$@"
else
  echo "Unknown job kind: $entry" >&2
  exit 1
fi
