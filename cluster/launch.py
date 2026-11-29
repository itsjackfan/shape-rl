"""SLURM launcher, from the synced worktree on a login node:
`uv run --env-file .env python cluster/launch.py train|eval|rollout|encode|ssl <hydra overrides> [--gpus N] [--rtx] [--time D-HH:MM:SS]
[--queues partition:account[:gpu],...] [--shards N]`
Queues: --queues, else $SHAPE_RL_QUEUES (same format, set in .env), else QUEUES x GPUS. Every job gets exp=<branch> and
code=<code hash> (a requeued job keeps its experiment name and refuses changed code)."""
import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

from hydra import compose, initialize_config_dir

from shape_rl import data, paths

ROOT = Path(__file__).resolve().parents[1]
GPUS = ["nvidia_h200", "nvidia_h100_80gb_hbm3", "nvidia_a100-sxm4-80gb", "nvidia_rtx_pro_6000_blackwell_server_edition"]  # >=80GB only
QUEUES = [("kempner_requeue", "kempner_ydu_lab"), ("gpu_requeue", "ydu_lab")]  # gpu_requeue denies kempner_* accounts
PILOT_QUEUE = ("kempner_h200", "kempner_krajan_lab", "nvidia_h200")


def check_frozen(required=False):
    manifest = ROOT / "frozen.json"
    if not manifest.exists():
        if required:
            raise RuntimeError("Pilot launch requires a frozen snapshot (cluster/freeze_pilot.sh)")
        return
    for name, digest in json.loads(manifest.read_text())["files"].items():
        path = ROOT / name
        if path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Frozen pilot file changed: {name}")
    if paths.ROOT.resolve() != ROOT:
        raise RuntimeError(f"Frozen pilot imported shape_rl from {paths.ROOT}, expected {ROOT}")


def pilot_storage(cfg, sbatch=""):
    """Validate before any directory creation; also used by the batch wrapper."""
    safe = r"--(?:wait|no-requeue|exclusive|cpus-per-gpu=\d+|mem-per-gpu=\d+[KMGTP]?|signal=[A-Za-z0-9:@]+)"
    if any(not re.fullmatch(safe, arg) for arg in shlex.split(sbatch)):
        raise ValueError("pilot --sbatch accepts only wait, no-requeue, exclusive, CPU, memory and signal options")
    if not cfg.ablation or cfg.ablation in (".", "..") or "/" in cfg.ablation or "%" in cfg.ablation:
        raise ValueError("pilot ablation must be a single directory name without Slurm substitutions")
    root = data.pilot_output_root(cfg)
    if not os.environ.get("HF_HOME"):
        raise ValueError("pilot requires HF_HOME outside home; no default home cache is allowed")
    logs = root / cfg.exp / "slurm"
    for log in logs.glob(f"{cfg.ablation}-*.out"):
        if log.is_symlink():
            raise ValueError(f"pilot Slurm output is a symlink: {log}")
    locations = {"output_root": root}
    cache_names = (
        "HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE",
        "HF_DATASETS_CACHE", "HF_MODULES_CACHE", "TORCHINDUCTOR_CACHE_DIR", "TORCH_HOME",
        "TRITON_CACHE_DIR", "XDG_CACHE_HOME", "VLLM_CACHE_ROOT", "VLLM_CONFIG_ROOT",
        "WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_CONFIG_DIR",
        "CUDA_CACHE_PATH", "MPLCONFIGDIR", "FLASHINFER_WORKSPACE_BASE", "TMPDIR",
    )
    locations.update({name: Path(os.environ[name]).expanduser().resolve()
                      for name in cache_names if os.environ.get(name)})
    for name, path in locations.items():
        if path.is_relative_to(Path.home().resolve()) or str(path).startswith("/n/home"):
            raise ValueError(f"pilot {name} must be outside home: {path}")
    return root


def queues(rtx):
    qs = [(p, a, g) for p, a in QUEUES for g in GPUS]
    return qs + [("kempner_rtx", "kempner_ydu_lab", GPUS[-1])] if rtx else qs


def parse_queues(spec):
    """'kempner_requeue:kempner_krajan_lab:nvidia_h200,...' -> [(partition, account, gpu)]; no gpu = every type in GPUS."""
    out = []
    for q in spec.split(","):
        p, a, *g = q.split(":")
        out += [(p, a, x) for x in (g or GPUS)]
    return out


def gres(gpu, gpus):
    """GPU job: gres + 16 CPUs and 160G per GPU. --gpus 0 (CPU-only): 16 CPUs, 128G; run.sbatch sees SLURM_GPUS_ON_NODE unset."""
    return [f"--gres=gpu:{gpu}:{gpus}", "--cpus-per-gpu=16", "--mem-per-gpu=160G"] if gpus else ["--cpus-per-task=16", "--mem=128G"]


def best_queue(gpus, rtx, time="2-00:00:00", qs=None, extra=()):
    """(partition, account, gpu type) with the earliest `sbatch --test-only` start (ISO timestamps sort as strings)."""
    def start(partition, account, gpu):
        err = subprocess.run(["sbatch", "--test-only", f"--partition={partition}", f"--account={account}", *gres(gpu, gpus),
                              f"--time={time}", *extra, str(ROOT / "cluster/run.sbatch")], cwd=ROOT, capture_output=True, text=True).stderr
        m = re.search(r"to start at (\S+)", err)
        return m.group(1) if m else "9999"  # partition lacks this GPU type
    return min(qs or queues(rtx), key=lambda q: start(*q))


def main(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("entry", choices=["train", "eval", "rollout", "encode", "ssl"])
    parser.add_argument("--gpus", type=int, default=1)
    parser.add_argument("--rtx", action="store_true", help="also allow kempner_rtx (keep to a minimum)")
    parser.add_argument("--time", default="2-00:00:00")
    parser.add_argument("--queues", default=os.environ.get("SHAPE_RL_QUEUES") or None,
                        help="partition:account[:gpu],... (default: $SHAPE_RL_QUEUES, else QUEUES x GPUS)")
    parser.add_argument("--shards", type=int, default=0, help="rollout/encode: submit N jobs with shard=i num_shards=N")
    parser.add_argument("--sbatch", default="", help="extra sbatch flags, e.g. '--cpus-per-gpu=8 --mem-per-gpu=64G'")
    args, overrides = parser.parse_known_args(argv)
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base=None):
        cfg = compose(args.entry, overrides=overrides)
    pilot = data.is_pilot(cfg)
    check_frozen(required=pilot)
    if pilot:
        root = pilot_storage(cfg, args.sbatch)
        if args.rtx or (args.queues and parse_queues(args.queues) != [PILOT_QUEUE]):
            raise ValueError("pilot requires --queues=" + ":".join(PILOT_QUEUE))
        args.queues = ":".join(PILOT_QUEUE)
        overrides += [f"output_root={root}", "hydra.run.dir=${output_root}/${exp}/slurm",
                      "hydra/job_logging=disabled", "hydra.output_subdir=null"]
    paths.check_logged(cfg.log_path, cfg.exp, cfg.ablation)
    overrides = [o for o in overrides if not o.startswith(("exp=", "code="))] + [f"exp={cfg.exp}", f"code={paths.code_hash()}"]
    logs = Path(cfg.output_root).expanduser().resolve() / cfg.exp / "slurm"
    logs.mkdir(parents=True, exist_ok=True)
    qs = parse_queues(args.queues) if args.queues else None
    exports = ["--export=ALL,SHAPE_RL_PILOT=1"] if pilot else []
    submit_options = shlex.split(args.sbatch)
    probe_options = [opt for opt in submit_options if opt != "--wait"]
    for extra in ([[f"shard={i}", f"num_shards={args.shards}"] for i in range(args.shards)] or [[]]):
        partition, account, gpu = best_queue(args.gpus, args.rtx, args.time, qs, probe_options)
        subprocess.run(["sbatch", f"--job-name={cfg.exp}/{cfg.ablation}", f"--output={logs}/{cfg.ablation}-{args.entry}-%j.out",
                        f"--partition={partition}", f"--account={account}", *gres(gpu, args.gpus), f"--time={args.time}", *submit_options,
                        *exports, str(ROOT / "cluster/run.sbatch"), args.entry, *overrides, *extra], cwd=ROOT, check=True)
        time.sleep(1)


if __name__ == "__main__":
    main(sys.argv[1:])
