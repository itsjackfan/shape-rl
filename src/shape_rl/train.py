"""Train a policy with the configured rewards and advantage estimator, resuming from the newest complete checkpoint.

Usage: python -m shape_rl.train ablation=NAME [Hydra overrides]"""

import json
from datetime import timedelta
from pathlib import Path

import hydra
from accelerate import PartialState
from accelerate.utils import broadcast_object_list
from hydra.utils import instantiate
from omegaconf import OmegaConf
from trl import GRPOConfig
from transformers import TrainerCallback

from shape_rl import data, paths
from shape_rl.advantage import ConservedStep
from shape_rl.tracking import WandbLogger
from shape_rl.trainer import ShapeTrainer


def grpo_kwargs(cfg) -> dict:
    """Resolve options for JSON serialization. Precedence from highest to lowest is objective, training, then model."""
    c = lambda x: OmegaConf.to_container(x, resolve=True) if x is not None else {}
    options = {**c(cfg.model.get("trl")), **c(cfg.train), **c(cfg.objective.trl)}
    weights = options.get("reward_weights")
    if isinstance(weights, dict):
        names = cfg.objective.rewards.keys()
        if set(weights) != set(names):
            raise ValueError("Named reward_weights must match the configured rewards")
        options["reward_weights"] = [weights[name] for name in names]
    return options


def train_dataset(cfg):
    return data.filter_prompt_length(data.load_train(cfg.data.train), cfg.model, cfg.max_prompt_len)


class ClockCheckpoint(TrainerCallback):
    """Keep candidate policies around the comparator's cumulative logged update time."""

    def __init__(self, target_seconds):
        self.target_seconds = target_seconds

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "step_time" in logs:
            total = sum(row.get("step_time", 0.) for row in state.log_history)
            before = total - logs["step_time"]
            save = [self.target_seconds / 2 <= total and before < self.target_seconds]
            broadcast_object_list(save)
            control.should_save |= save[0]
        return control


def run(cfg):
    paths.guard(cfg)
    # The first PartialState fixes the process-group timeout; later trainer settings cannot change it.
    out, state = paths.run_dir(cfg), PartialState(timeout=timedelta(seconds=cfg.train.get("ddp_timeout", 1800)))
    if cfg.get("diag") and cfg.diag.get("reader_smoke"):
        import credit
        import shape_rl

        for module in (shape_rl, credit):
            directory = Path(module.__file__).resolve().parent
            if directory != paths.ROOT / "src" / module.__name__:
                raise RuntimeError(f"smoke imported {module.__name__} from {directory}")
            print(f"[smoke rank {state.process_index}] {module.__name__} imported from {directory}", flush=True)
    ckpt = paths.last_complete_checkpoint(out)
    config_path = out / "config.yaml"
    reader = data.pilot_reader(cfg)
    identity = data.policy_reader_identity(cfg, reader, config_path, ckpt, training=True)
    rows = data.pilot_datasets(cfg, reader)[0] if reader else None
    if state.is_main_process:
        paths.job_dir(out)
        if not reader or not config_path.exists():
            saved = OmegaConf.to_container(cfg, resolve=True)
            if reader:
                saved["reader_identity"] = identity
            temp = out / "config.yaml.tmp"
            OmegaConf.save(saved, temp)
            temp.replace(config_path)
    state.wait_for_everyone()
    if ckpt and cfg.budget.max_flops and json.loads((Path(ckpt) / "flops.json").read_text())["flops"] >= cfg.budget.max_flops:
        print(f"[train] {ckpt} already reached budget.max_flops; nothing to train", flush=True)
        return None

    args = GRPOConfig(output_dir=str(out), run_name=paths.run_name(cfg), report_to="none", seed=cfg.seed, **grpo_kwargs(cfg))
    budget = OmegaConf.to_container(cfg.budget, resolve=True)
    diag = OmegaConf.to_container(cfg.diag, resolve=True) if cfg.get("diag") else None
    estimator = instantiate(cfg.objective.estimator)
    if rows is None:
        rows = train_dataset(cfg)
    trainer = ShapeTrainer(model=cfg.model.path, reward_funcs=[instantiate(r) for r in cfg.objective.rewards.values()], args=args,
                           train_dataset=rows, estimator=estimator,
                           dynamic_sampling=cfg.objective.dynamic_sampling, budget=budget, diag=diag)
    if diag and diag.get("checkpoint_at_seconds"):
        trainer.add_callback(ClockCheckpoint(diag["checkpoint_at_seconds"]))
    logger = WandbLogger(cfg, out) if state.is_main_process else None
    if logger:
        trainer.add_callback(logger)
        if trainer.first_box is not None:
            from credit import kernels
            metrics = {"policy/kernel_fingerprint": kernels.fingerprint()}
            if isinstance(estimator, ConservedStep):
                metrics["policy/reader_overlap"] = json.loads(rows.info.description)
            logger.log(metrics)
    trainer.train(resume_from_checkpoint=ckpt)
    if (diag or {}).get("reader_smoke") and state.is_main_process:
        update = next(row for row in trainer.state.log_history if "step_time" in row)
        movement = max(v for k, v in update.items() if k.startswith("optim/update_rel/"))
        assert movement > 0, "no observed optimizer weight change"
        print(f"[smoke] optimizer_step={update['step']} max_relative_weight_change={movement:.3g} "
              f"seconds_per_update={update['step_time']:.2f}", flush=True)
    if logger:
        logger.finish()
    return trainer


@hydra.main(config_path="../../configs", config_name="train", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
