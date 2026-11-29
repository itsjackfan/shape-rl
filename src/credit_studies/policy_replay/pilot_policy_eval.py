"""Compare policies by paired answer grades on the same problems or by changes in checkpoint weights.
The outcomes mode pairs four ordered draws for each of 262 problems using problem ID, seed and group. Each
difference is the mean of the four paired first-box success changes for one problem. The 95% interval resamples
those problem means 10,000 times. Flip counts count individual draws. Mean first-box position excludes missing
answers, while mean length and the count reaching the 16,384-token cap use all draws.

The weights mode compares both checkpoints to the same base, by layer and in total. The JSON reports the cosine
between update vectors, each update's norm divided by the base norm, and the fraction of stored bfloat16 entries
that change. A zero denominator gives a null metric. --endpoints permits checkpoints at different update numbers.

Usage: python -m credit_studies.policy_replay.pilot_policy_eval {outcomes,weights} --base DIR --output JSON [OPTIONS]

P problems, D four ordered draws, R bootstrap draws, N weight entries.
"""

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml


PROBLEMS = 262
DRAWS = 4
CAP = 16_384
BUDGET = 3.75e17
RESAMPLES = 10_000
SEED = 20261127


def config_from_log(log):
    prefix = "wandb: Run data is saved locally in "
    with log.open() as stream:
        runs = {line.removeprefix(prefix).strip() for line in stream if line.startswith(prefix)}
    if len(runs) != 1:
        raise ValueError(f"{log}: expected one W&B run directory, found {len(runs)}. "
                         "Supply the evaluation job's files/config.yaml.")
    return Path(runs.pop()) / "files" / "config.yaml"


def checked_cap(folder, source):
    """Read the evaluation length cap and verify that the configuration identifies this output directory."""
    config_file = source
    try:
        if source.suffix == ".out":
            config_file = config_from_log(source)
        with config_file.open() as stream:
            cfg = yaml.safe_load(stream)
        run = Path(cfg["output_root"]["value"]) / cfg["exp"]["value"] / cfg["ablation"]["value"]
        target = run / "eval" / (cfg["ckpt"]["value"] or "base")
        evaluation = cfg["eval"]["value"]
        cap = cfg["model"]["value"]["max_new_tokens"]
        settings = (("eval.temperature", evaluation["temperature"], 1.0),
                    ("model.max_new_tokens", cap, CAP),
                    ("eval.first_box_draws", evaluation["first_box_draws"], DRAWS),
                    ("seed", cfg["seed"]["value"], 0))
    except (OSError, TypeError, KeyError, yaml.YAMLError) as exc:
        raise ValueError(f"{folder}: cannot verify pilot settings from {config_file}: {exc}") from exc

    if target.resolve() != folder.resolve():
        raise ValueError(f"{config_file} describes {target}, expected {folder}")
    for field, value, expected in settings:
        if isinstance(value, bool) or value != expected:
            raise ValueError(f"{folder}: expected {field}={expected}, got {value!r} in {config_file}")
    return cap


class Evaluation:
    def __init__(self, rows, digest, cap):
        self.cap = cap
        self.pairing = {key: [r[key] for r in rows] for key in ("prompt_id", "seed", "group")}
        ids = self.pairing["prompt_id"]
        encoded = json.dumps(ids, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != digest:
            raise ValueError("ordered prompt_id list differs from reader_identity.json val_ids_sha256")
        if not len(set(ids)) == len(set(self.pairing["group"])) == len(rows) == PROBLEMS:
            raise ValueError("expected 262 distinct prompt_id and group values")
        if any(len(r["draws"]) != DRAWS for r in rows):
            raise ValueError("expected four draws per problem")
        self.digest = digest
        self.draws = [d for r in rows for d in r["draws"]]
        self.success_PD = np.array([d["success"] for d in self.draws]).reshape(-1, DRAWS)

    @classmethod
    def read(cls, folder, source):
        cap = checked_cap(folder, source)
        identity = json.loads((folder / "reader_identity.json").read_text())
        with (folder / "outcomes.jsonl").open() as stream:
            return cls([json.loads(line) for line in stream], identity["val_ids_sha256"], cap)

    def validation_list(self):
        return dict(prompt_ids=self.pairing["prompt_id"], val_ids_sha256=self.digest)

    def summary(self):
        boxes = [d["box_start"] for d in self.draws if d["answer"] is not None]
        lengths = [d["length"] for d in self.draws]
        return dict(success_by_draw=self.success_PD.mean(axis=0).tolist(), success=self.success_PD.mean(),
                    mean_length=np.mean(lengths), mean_first_box_start=np.mean(boxes) if boxes else None,
                    draws_with_box=len(boxes), cap_hits=lengths.count(self.cap))

    def minus(self, other, resample_RP):
        for key, values in self.pairing.items():
            if values != other.pairing[key]:
                raise ValueError(f"ordered {key} values differ across evaluations")
        change_PD = self.success_PD - other.success_PD
        change_P = change_PD.mean(axis=1)
        means_R = change_P[resample_RP].mean(axis=1)
        same = sum(a["answer"] is not None and a["answer"] == b["answer"] and a["length"] == b["length"]
                   for a, b in zip(self.draws, other.draws, strict=True))
        return dict(difference_by_problem=change_P.tolist(), mean_difference=change_P.mean(),
                    ci95=np.quantile(means_R, [0.025, 0.975]).tolist(),
                    wrong_to_right=int((change_PD > 0).sum()), right_to_wrong=int((change_PD < 0).sum()),
                    unchanged=int((change_PD == 0).sum()), same_answer_and_length=same)


def progress(checkpoint, expected_step=None):
    record = json.loads((checkpoint / "flops.json").read_text())
    step, flops = record["step"], record["flops"]
    if checkpoint.name != f"checkpoint-{step}":
        raise ValueError(f"{checkpoint} differs from flops.json step {step}")
    if expected_step is not None and step != expected_step:
        raise ValueError(f"expected update {expected_step}, got {step} in {checkpoint}")
    excess = max(0.0, flops - BUDGET)
    return dict(step=step, flops=flops, overshoot_flops=excess, overshoot_percent=100 * excess / BUDGET)


def score_stage(base, checkpoints, resample_RP, expected_step=None):
    policies = {"base": base}
    summaries = {}
    for arm, (folder, policy) in zip(("plain", "step"), checkpoints, strict=True):
        cost = progress(folder.parent.parent / folder.name, expected_step)
        policies[arm] = policy
        summaries[arm] = dict(policy.summary(), **cost, folder=str(folder))
    contrasts = {f"{arm} - {ref}": policies[arm].minus(policies[ref], resample_RP)
                 for arm, ref in (("plain", "base"), ("step", "base"), ("step", "plain"))}
    return dict(policies=summaries, contrasts=contrasts)


def outcomes(args):
    base = Evaluation.read(args.base, args.base_config)
    pairs = zip(args.checkpoints or (), args.checkpoint_sources or (), strict=True)
    checkpoints = [(folder, Evaluation.read(folder, source)) for folder, source in pairs]
    rng = np.random.default_rng(SEED)
    resample_RP = rng.integers(PROBLEMS, size=(RESAMPLES, PROBLEMS))
    stages = {}
    if args.base_smoke:
        stages["smoke"] = dict(policies={}, contrasts={"base - base": base.minus(base, resample_RP)})
    else:
        stages["update_10"] = score_stage(base, checkpoints[:2], resample_RP, expected_step=10)
        stages["endpoint"] = score_stage(base, checkpoints[2:], resample_RP)
    return dict(**base.validation_list(), bootstrap_seed=SEED, problem_resamples=RESAMPLES,
                budget_flops=BUDGET, cap_tokens=base.cap,
                base=dict(base.summary(), folder=str(args.base)), stages=stages)


def print_policy(stage, name, row):
    scores = " ".join(f"{x:.4f}" for x in row["success_by_draw"])
    box = row["mean_first_box_start"]
    box_text = "NA" if box is None else f"{box:.2f}"
    detail = f"mean tokens {row['mean_length']:.2f}, first box {box_text}, cap hits {row['cap_hits']}"
    if "step" in row:
        detail += (f", update {row['step']}, FLOPs {row['flops']:.8g},"
                   f" overshoot {row['overshoot_flops']:.8g} ({row['overshoot_percent']:.3f}%)")
    print(f"{stage}\t{name}\t{scores} / {row['success']:.4f}\t{detail}")


def print_outcomes(report):
    print("stage\tpolicy or contrast\tsuccess by draw / overall, or difference [95% CI]\tcounts and measurements")
    print_policy("common", "base", report["base"])
    for stage, result in report["stages"].items():
        for name, row in result["policies"].items():
            print_policy(stage, name, row)
        for name, row in result["contrasts"].items():
            low, high = row["ci95"]
            flips = f"W->R {row['wrong_to_right']}, R->W {row['right_to_wrong']}, unchanged {row['unchanged']}"
            print(f"{stage}\t{name}\t{row['mean_difference']:.4f} [{low:.4f}, {high:.4f}]\t"
                  f"{flips}, same answer and length {row['same_answer_and_length']}")


def weight_index(folder):
    from safetensors import safe_open

    index = folder / "model.safetensors.index.json"
    if index.exists():
        names = json.loads(index.read_text())["weight_map"]
        return {name: folder / shard for name, shard in names.items()}
    shard = folder / "model.safetensors"
    with safe_open(shard, framework="pt", device="cpu") as reader:
        return dict.fromkeys(reader.keys(), shard)


def read_tensor(shard, name):
    from safetensors import safe_open

    with safe_open(shard, framework="pt", device="cpu") as reader:
        return reader.get_tensor(name)


def tensor_sums(base, plain, step):
    """Round base weights to checkpoint precision before computing differences in double precision."""
    import torch

    if not base.shape == plain.shape == step.shape:
        raise ValueError(f"weight shapes differ: {base.shape}, {plain.shape}, {step.shape}")
    if plain.dtype != step.dtype:
        raise ValueError(f"stored arm dtypes differ: plain {plain.dtype}, step {step.dtype}")
    base = base.to(plain.dtype)
    base_N = base.flatten().double()
    plain_N = plain.flatten().double() - base_N
    step_N = step.flatten().double() - base_N
    sums = dict(entries=base.numel(), base_sq=base_N.dot(base_N).item(), plain_sq=plain_N.dot(plain_N).item(),
                step_sq=step_N.dot(step_N).item(), cross=plain_N.dot(step_N).item())
    if plain.dtype == torch.bfloat16:
        for arm, tensor in (("plain", plain), ("step", step)):
            sums[f"{arm}_bf16"] = tensor.numel()
            sums[f"{arm}_changed"] = (tensor != base).count_nonzero().item()
    return sums


def weight_metrics(sums):
    base_norm = math.sqrt(sums["base_sq"])
    plain_norm = math.sqrt(sums["plain_sq"])
    step_norm = math.sqrt(sums["step_sq"])
    product = plain_norm * step_norm
    result = dict(entries=sums["entries"], change_cosine=sums["cross"] / product if product else None)
    for arm, norm in (("plain", plain_norm), ("step", step_norm)):
        n = sums[f"{arm}_bf16"]
        result[arm] = dict(relative_change=norm / base_norm if base_norm else None, bf16_entries=n,
                           changed_bf16_share=sums[f"{arm}_changed"] / n if n else None)
    return result


def weight_changes(base, plain, step):
    if plain.keys() != step.keys():
        raise ValueError("weight keys differ between the two saved policies")
    # The base checkpoint may include unused multi-token prediction weights.
    base_only = base.keys() - plain.keys()
    unexpected = (plain.keys() - base.keys()) | {k for k in base_only if not k.startswith("mtp.")}
    if unexpected:
        raise ValueError(f"policy and base weight keys differ: {sorted(unexpected)}")

    groups = defaultdict(Counter)
    for name in sorted(plain):
        sums = tensor_sums(*(read_tensor(index[name], name) for index in (base, plain, step)))
        block = re.match(r"(.+?\.(?:layers|blocks)\.\d+)\.", name)
        layer = block[1] if block else name.rsplit(".", 1)[0]
        groups[layer].update(sums)
        groups["total"].update(sums)
    return dict(base_only_tensors=sorted(base_only), layers={k: weight_metrics(v) for k, v in groups.items()})


def weights(args):
    plain = progress(args.plain)
    step = progress(args.step, expected_step=None if args.endpoints else plain["step"])
    changes = weight_changes(*(weight_index(p) for p in (args.base, args.plain, args.step)))
    return dict(base=str(args.base), plain=str(args.plain), step=str(args.step),
                checkpoints={"plain": plain, "step": step}, **changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    score = modes.add_parser("outcomes", help="compare the four-draw evaluation folders")
    runs = score.add_mutually_exclusive_group(required=True)
    runs.add_argument("--checkpoints", nargs=4, type=Path, metavar=("PLAIN_10", "STEP_10", "PLAIN_END", "STEP_END"),
                      help="evaluation folders in <run>/eval/checkpoint-<update>")
    runs.add_argument("--base-smoke", action="store_true", help="pair the common base with itself")
    score.add_argument("--base-config", type=Path, required=True, help="base evaluation's W&B files/config.yaml")
    score.add_argument("--checkpoint-sources", nargs=4, type=Path, metavar=("PLAIN_10", "STEP_10", "PLAIN_END", "STEP_END"),
                       help="evaluation job .out logs or W&B files/config.yaml paths in --checkpoints order")
    movement = modes.add_parser("weights", help="compare stored policy tensors")
    movement.add_argument("--endpoints", action="store_true",
                          help="compare the supplied endpoint checkpoints even if their updates differ")
    movement.add_argument("--plain", type=Path, required=True, help="plain checkpoint directory")
    movement.add_argument("--step", type=Path, required=True, help="step checkpoint directory")
    for mode in (score, movement):
        mode.add_argument("--base", type=Path, required=True, help="base evaluation or model directory for this mode")
        mode.add_argument("--output", type=Path, required=True, help="output JSON file")
    args = parser.parse_args()
    if args.mode == "outcomes":
        if bool(args.checkpoints) != bool(args.checkpoint_sources):
            score.error("--checkpoints and --checkpoint-sources must be supplied together")
        report = outcomes(args)
        print_outcomes(report)
    else:
        report = weights(args)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
