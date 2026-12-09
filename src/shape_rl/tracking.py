"""Log training progress, throughput and held-out scores to Weights & Biases.
The train/* and test/* keys hold reward, loss and task scores. optim/* holds learning rate and gradient statistics.
progress/* tracks optimizer steps, epochs, tokens and training FLOPs. perf/* measures throughput between log calls.
Other trainer metrics use policy/* during training and test/policy/* during evaluation.
Evaluation uses its own resumable run and plots scores against training FLOPs by default."""
import time
from collections import defaultdict

import wandb
from omegaconf import OmegaConf
from transformers import TrainerCallback

from shape_rl.paths import run_name

FIXED = {"learning_rate": "optim/lr", "grad_norm": "optim/grad_norm", "epoch": "progress/epoch",
         "num_tokens": "progress/num_tokens", "flops": "progress/flops"}
SCORE = ("loss", "reward", "reward_std", "mean_score")


def rename(key: str) -> str:
    if key in FIXED:
        return FIXED[key]
    if key.startswith("optim/"):
        return key
    split = "test" if key.startswith("eval_") else "train"
    key = key.removeprefix("eval_")
    if key in SCORE or key.endswith("/mean_score") or key.startswith("rewards/"):
        return f"{split}/{key}"
    return f"policy/{key}" if split == "train" else f"test/policy/{key}"


def eval_metrics(results: dict, benches: dict) -> dict:
    """Average benchmarks equally within each suite, then average the suite means with equal weight."""
    m, by_suite = {}, defaultdict(list)
    for name, b in benches.items():
        score = results[b["task"]][b["metric"]]
        m[f"test/{b['suite']}/{name}"] = score
        by_suite[b["suite"]].append(score)
    for suite, scores in by_suite.items():
        m[f"test/{suite}/mean_score"] = sum(scores) / len(scores)
    m["test/mean_score"] = sum(m[f"test/{s}/mean_score"] for s in by_suite) / len(by_suite)
    return m


class WandbLogger(TrainerCallback):
    """Persist a separate run ID for training and evaluation so both can resume and log concurrently."""

    def __init__(self, cfg, run_dir, job="train"):
        id_file = run_dir / ("wandb_id" if job == "train" else "wandb_id_eval")
        run_id = id_file.read_text() if id_file.exists() else None
        name = run_name(cfg) + ("" if job == "train" else "/eval")
        self.run = wandb.init(project=cfg.wandb.project, entity=cfg.wandb.entity, mode=cfg.wandb.mode, group=cfg.exp,
                              job_type=job, name=name, id=run_id, resume="allow", dir=str(run_dir),
                              config=OmegaConf.to_container(cfg, resolve=True))
        self.run.define_metric("test/*", step_metric=cfg.wandb.get("eval_step_metric", "test/flops"))
        id_file.write_text(self.run.id)
        self.last = None

    def log(self, metrics: dict):
        self.run.log(metrics)

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = dict(logs)
        now, tokens = time.perf_counter(), logs.get("num_tokens")
        m = {rename(k): v for k, v in logs.items()}
        m["progress/step"] = state.global_step
        if self.last is not None:
            t0, s0, n0 = self.last
            m["perf/steps_per_sec"] = (state.global_step - s0) / (now - t0)
            if tokens is not None and n0 is not None:
                m["perf/tokens_per_sec"] = (tokens - n0) / (now - t0)
        self.last = (now, state.global_step, tokens)
        self.log(m)

    def finish(self):
        try:
            self.run.finish()
        except FileNotFoundError:  # The job-scoped W&B directory can vanish before the exit footer runs.
            pass
