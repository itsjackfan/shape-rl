"""Resolve run directories and check that the requested configuration can start or resume there."""

import hashlib
import os
import subprocess
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]


def exp_name() -> str:
    if (ROOT / ".gitinfo").exists() and not (ROOT / ".git").exists():
        return (ROOT / ".gitinfo").read_text().split()[0]
    return subprocess.check_output(
        ["git", "symbolic-ref", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip().replace("/", "-")


def code_hash() -> str:
    """Hash source and training configuration paths and contents. Benchmark-only changes do not invalidate a restart."""
    h = hashlib.sha1()
    eval_only = ("configs/eval.yaml", "configs/data/eval/", "configs/lm_eval/")
    files = [
        *(ROOT / "src/shape_rl").rglob("*.py"),
        *(ROOT / "src/credit").rglob("*.py"),
        *(ROOT / "configs").rglob("*.yaml"),
        *(ROOT / "configs").rglob("*.py")
    ]
    for f in sorted(f for f in files if not str(f.relative_to(ROOT)).startswith(eval_only)):
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes())
    return h.hexdigest()[:12]


def accumulation(prompts, generations, micro_batch, ranks):
    steps, remainder = divmod(prompts * generations, micro_batch * int(ranks))
    if remainder:
        raise ValueError("prompts per update must give a whole number of gradient accumulation steps")
    return steps


OmegaConf.register_new_resolver("accumulation", accumulation, replace=True)
OmegaConf.register_new_resolver("git_branch", exp_name, replace=True)
OmegaConf.register_new_resolver("add", lambda *x: sum(x), replace=True)


def run_dir(cfg) -> Path:
    return Path(cfg.output_root) / cfg.exp / cfg.ablation


def fresh_dir(path) -> Path:
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} exists; outputs are never overwritten. Pick a new ablation name.")
    path.mkdir(parents=True)
    return path


def job_dir(path) -> Path:
    """Create a fresh output directory, allowing an existing directory only on a Slurm restart."""
    if int(os.environ.get("SLURM_RESTART_COUNT", 0)) > 0:
        Path(path).mkdir(parents=True, exist_ok=True)
        return Path(path)
    return fresh_dir(path)


def check_logged(log_path, exp: str, ablation: str):
    """Require a bullet containing the ablation name followed by a colon under the experiment's heading."""
    text = Path(log_path).read_text() if Path(log_path).exists() else ""
    sections = ("\n" + text).split("\n## ")
    section = next((s for s in sections if s.split()[:1] == [exp]), "")
    if not any(line.startswith("- ") and f" {ablation}:" in line for line in section.splitlines()):
        raise RuntimeError(
            f"Log this ablation first: add `- YYYY-MM-DD HH:MM EST — {ablation}: <what it tests>` under `## {exp}` in {log_path}."
        )


def check_code(code):
    """Reject a supplied launch hash if the current source and training configuration have a different hash."""
    if code and code != code_hash():
        raise RuntimeError(
            f"The code changed since launch ({code} -> {code_hash()}); relaunch under a new ablation name."
        )


def guard(cfg):
    check_logged(cfg.log_path, cfg.exp, cfg.ablation)
    check_code(cfg.get("code"))
