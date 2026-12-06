"""Resolve run directories and check that the requested configuration can start or resume there."""

import csv
from datetime import datetime
import hashlib
import os
import re
import subprocess
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
STATE_FILE = "shape_state.pt"  # Written last to mark a complete checkpoint.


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


def run_name(cfg) -> str:
    return "/".join(part for part in (cfg.exp, cfg.ablation, cfg.get("variant")) if part)


def run_dir(cfg) -> Path:
    return Path(cfg.output_root) / run_name(cfg)


def job_dir(path) -> Path:
    """Create a fresh output directory, allowing an existing directory only on a Slurm restart."""
    path = Path(path)
    restart = int(os.environ.get("SLURM_RESTART_COUNT", 0)) > 0
    if not restart and path.exists():
        raise FileExistsError(f"{path} exists; outputs are never overwritten. Pick a new ablation name.")
    path.mkdir(parents=True, exist_ok=restart)
    return path


def last_complete_checkpoint(out) -> str | None:
    """Return the highest-step checkpoint with its final state file, or None."""
    from transformers.trainer_utils import PREFIX_CHECKPOINT_DIR

    done = [d for d in Path(out).glob(f"{PREFIX_CHECKPOINT_DIR}-*") if (d / STATE_FILE).exists()]
    return str(max(done, key=lambda d: int(d.name.split("-")[-1]))) if done else None


def check_logged(log_path, exp: str, ablation: str):
    """Read the run registry or a historical Markdown run log."""
    path = Path(log_path)
    text = path.read_text() if path.is_file() else ""
    if path.suffix == ".tsv":
        for row in csv.DictReader(text.splitlines(), delimiter="\t"):
            if (row["experiment"], row["ablation"]) != (exp, ablation) or not row["purpose"].strip():
                continue
            datetime.strptime(row["recorded_at"], "%Y-%m-%d %H:%M")
            return
        raise RuntimeError(f"Record the experiment, ablation, timestamp and purpose for {exp}/{ablation} in {path}")

    sections = ("\n" + text).split("\n## ")
    section = next((s for s in sections if s.split()[:1] == [exp]), "")
    tag = re.compile(r"(?:`" + re.escape(ablation) + r"`(?=\s|:|$)| " + re.escape(ablation) + r":)")
    if not any(line.startswith("- ") and tag.search(line) for line in section.splitlines()):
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
