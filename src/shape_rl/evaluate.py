"""Evaluate a policy or checkpoint on benchmarks or by grading the first nonempty boxed answer of each sampled response.
Save scores in the run's evaluation directory.

Usage: python -m shape_rl.evaluate ablation=NAME [ckpt=CHECKPOINT] [Hydra overrides]"""

import json
import shutil
from pathlib import Path

import hydra
import lm_eval
from lm_eval.tasks import TaskManager

from shape_rl import data, paths
from shape_rl.trainer import last_complete_checkpoint
from shape_rl.tracking import WandbLogger, eval_metrics


def eval_dir(cfg):
    name = cfg.ckpt or "base"
    if name in (".", "..") or Path(name).name != name:
        raise ValueError("ckpt must name a checkpoint directly in the run directory")
    directory = paths.run_dir(cfg).resolve() / "eval" / name
    if directory.resolve() != directory:
        raise ValueError("evaluation output escapes its run directory")
    return directory


def policy_path(cfg, run):
    if cfg.ckpt:
        checkpoint = run.resolve() / cfg.ckpt
        if checkpoint.resolve() != checkpoint:
            raise ValueError("ckpt must belong to the requested policy run")
        return checkpoint
    base = Path(cfg.model.path).expanduser().resolve()
    if base.is_dir() and (base.name.startswith("checkpoint-") or (base / "shape_state.pt").exists()
                          or (base / "trainer_state.json").exists() or (base / "flops.json").exists()):
        raise ValueError("local policy checkpoint supplied as model.path; use ckpt= in its run")
    return cfg.model.path


def ckpt_progress(cfg) -> dict:
    """Report zero training steps and FLOPs for the base model. A checkpoint without compute metadata has unknown
    FLOPs."""
    if not cfg.ckpt:
        return {"test/step": 0, "test/flops": 0.0}
    f = paths.run_dir(cfg) / cfg.ckpt / "flops.json"
    if f.exists():
        p = json.loads(f.read_text())
        return {"test/step": p["step"], "test/flops": p["flops"]}
    return {"test/step": int(cfg.ckpt.split("-")[-1]), "test/flops": float("nan")}


def prune_checkpoints(run):
    """Delete checkpoints with saved evaluation results, keeping the newest complete checkpoint for resumption."""
    keep = last_complete_checkpoint(run)
    for d in run.glob("checkpoint-*"):
        if str(d) != keep and (run / "eval" / d.name / "results.json").exists():
            shutil.rmtree(d)


def first_box_eval(cfg, pretrained, out, rows):
    """Average first-box success over draws within each prompt, then equally over prompts.
    outcomes.jsonl keeps each prompt's group, reference, seed and draws. Per draw, length counts all generated
    tokens, box_start points to the first nonempty box and loss_length is its exclusive token end. Without a box,
    both offsets equal length and success is zero. stopped distinguishes a stop from a token-limit finish."""
    from transformers import AutoTokenizer

    from shape_rl.data import chat_prompt_ids
    from shape_rl.rewards import first_answer, first_grade, stop_ids
    from shape_rl.rollout import Engine

    overlap = json.loads(rows.info.description)
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    stops = stop_ids(tok, cfg.model.path)
    engine = Engine(cfg, stops, pretrained)
    keys = list(rows["prompt_id"])
    prompts = [chat_prompt_ids(tok, r, cfg.model.chat_template_kwargs) for r in rows["prompt"]]
    seeds = {key: cfg.seed ^ int(key[:8], 16) for key in keys}
    draws = {}
    def collect(key, samples):
        outcomes = []
        for ids, stopped in samples:
            start, end, arg = first_answer(tok, ids, stops)
            grade = first_grade(gold[key], arg)
            outcomes.append(dict(answer=arg, success=grade, length=len(ids), box_start=start,
                                 loss_length=end, stopped=stopped))
        draws[key] = outcomes

    gold = dict(zip(keys, rows["answer"]))
    caps = [cfg.model.max_new_tokens] * len(rows)
    engine.run(prompts, cfg.eval.first_box_draws, caps, cfg.eval.temperature, keys, collect, lambda: None, seeds=seeds)
    with (out / "outcomes.jsonl").open("w") as f:
        for row in rows:
            key = row["prompt_id"]
            record = dict(prompt_id=key, group=row["group"], gold=gold[key], seed=seeds[key],
                          draws=draws[key], reader_overlap=overlap)
            f.write(json.dumps(record) + "\n")
    rate = sum(sum(d["success"] for d in draws[k]) / len(draws[k]) for k in keys) / len(keys)
    return {"test/first_answer_success": rate, "test/mean_score": rate}


def run(cfg):
    paths.guard(cfg)
    run_dir = paths.run_dir(cfg)
    directory = eval_dir(cfg)
    pretrained = policy_path(cfg, run_dir)
    pilot = data.is_pilot(cfg)
    if pilot and cfg.eval.get("first_box_draws") != 4:
        raise ValueError("pilot evaluation requires four first-box draws")
    reader = data.pilot_reader(cfg) if pilot else None
    identity = None
    if cfg.ckpt or reader:
        identity = data.policy_reader_identity(cfg, reader, run_dir / "config.yaml", checkpoint=cfg.ckpt)
    if reader and cfg.ckpt and not all((pretrained / f).is_file() for f in ("shape_state.pt", "flops.json")):
        raise ValueError("pilot policy checkpoint is incomplete")
    rows = data.pilot_datasets(cfg, reader)[1] if reader else None
    out = paths.job_dir(directory)
    if pilot:
        (out / "reader_identity.json").write_text(json.dumps(identity, indent=2))
        metrics = results = first_box_eval(cfg, pretrained, out, rows)
    else:
        benches = cfg.data.eval
        model_args = ",".join(a for a in (f"pretrained={pretrained}", cfg.eval.model_args, cfg.eval.backend_args) if a)
        res = lm_eval.simple_evaluate(model=cfg.eval.backend, model_args=model_args,
                                      tasks=sorted({b.task for b in benches.values()}), batch_size=cfg.eval.batch_size,
                                      limit=cfg.eval.limit, gen_kwargs=cfg.eval.gen_kwargs, apply_chat_template=True,
                                      confirm_run_unsafe_code=True, random_seed=cfg.seed,
                                      task_manager=TaskManager(include_path=str(paths.ROOT / "configs" / "lm_eval")))
        metrics = eval_metrics(res["results"], benches)
        results = res["results"]
    logger = WandbLogger(cfg, paths.run_dir(cfg), job="eval")
    logger.log({**metrics, **ckpt_progress(cfg)})
    logger.finish()
    # This file marks the evaluation complete.
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    if cfg.ckpt and cfg.eval.delete_evaluated:
        prune_checkpoints(paths.run_dir(cfg))
    return metrics


@hydra.main(config_path="../../configs", config_name="eval", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
