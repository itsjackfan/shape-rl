"""Reconstruct training and validation IDs for a reader, which forecasts answer categories from an appended prompt.
Write the IDs, near-duplicate groups and extra exclusions to JSON.

Usage: python scripts/tmp_ssl-diag/reader_training_list.py OUT_JSON CHECKPOINT_PT
       [--extra-excluded JSON | --like RECORD [--like-sha256 DIGEST]]

The extra-exclusion JSON lists prompt_id, reason and optional reader_prompt_id for each entry.
The selection record for --like must come from the same checkpoint directory with matching selection arguments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import torch

from credit import check_reader_args
from credit.data import pool
from credit.train import _Order
from shape_rl.data import check_reviewed_pairs, extra_exclusions, file_sha256


_ORDER_ARGUMENTS = (
    "cache", "tag", "seed", "world_size", "eval_problems", "fit_problems",
    "train_fraction", "passes", "max_updates",
)


def checkpoint_state(checkpoint):
    before = checkpoint.stat()
    digest = file_sha256(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    check_reader_args(saved["args"])
    arguments = {"train_fraction": 1., **saved["args"]}
    after = checkpoint.stat()
    fields = ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")
    if any(getattr(before, key) != getattr(after, key) for key in fields):
        raise ValueError("reader checkpoint changed while acquiring its arguments and digest")
    return arguments, digest


def reuse_selection(path, checkpoint, arguments, expected_digest=None):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_digest is not None and digest != expected_digest:
        raise ValueError("--like record digest differs from --like-sha256")
    previous = json.loads(raw)
    required = ("checkpoint", "checkpoint_sha256", "arguments", "prompt_ids", "groups",
                "held_out_prompt_ids", "reviewed_pairs", "extra_excluded_prompt_ids", "extra_excluded_reasons")
    if any(key not in previous for key in required):
        raise ValueError("--like record lacks required exclusion fields")
    check_reviewed_pairs(previous)
    source = Path(previous["checkpoint"]).resolve()
    if source.parent != checkpoint.parent:
        raise ValueError("--like must name a record from the same reader run")
    source_arguments, source_digest = checkpoint_state(source)
    if previous["checkpoint_sha256"] != source_digest:
        raise ValueError("--like source checkpoint digest differs")
    recorded = {"train_fraction": 1., **previous["arguments"]}
    # A record can hold largest=False for a checkpoint that does not store that argument.
    if {"largest": False, **json.loads(json.dumps(source_arguments, default=str))} != {"largest": False, **recorded}:
        raise ValueError("--like recorded arguments differ from its checkpoint")
    for name in _ORDER_ARGUMENTS:
        old, new = recorded[name], arguments[name]
        if name == "cache":
            old, new = Path(old).resolve(), Path(new).resolve()
        if old != new:
            raise ValueError(f"--like selection argument differs: {name}")
    return previous, digest


def selected_problems(arguments):
    args = argparse.Namespace(**arguments)
    data = pool(Path(args.cache))
    order = _Order(data, args, args.world_size)
    prompt_ids = pd.factorize(data.meta.prompt_id.values)[1]
    selected = sorted(str(prompt_ids[code]) for code in order.train)
    held_out = sorted(str(prompt_ids[code]) for code, problem in data.problems.items() if problem.split == "val")
    return selected, held_out


def checked_logs(checkpoint, arguments, count):
    logs = set(checkpoint.parent.glob("*.out")) | set(checkpoint.parent.glob("*.log"))
    logs.update((Path(arguments["cache"]).parent / "logs").glob(f"*-{arguments['tag']}-*.out"))
    checked = {}
    for log in sorted(logs):
        counts = [int(n) for n in re.findall(r"^\[train\] world \d+; (\d+) training problems\b", log.read_text(), re.M)]
        if counts:
            assert all(n == count for n in counts), f"training count differs in {log}: {counts}"
            checked[str(log)] = counts
    return checked


def main(out_json, checkpoint, extra_excluded=None, like=None, like_sha256=None):
    if like and extra_excluded:
        raise ValueError("--like cannot be combined with --extra-excluded")
    if like_sha256 and not like:
        raise ValueError("--like-sha256 requires --like")
    checkpoint = Path(checkpoint).resolve()
    arguments, digest = checkpoint_state(checkpoint)
    if like:
        previous, source_digest = reuse_selection(like, checkpoint, arguments, like_sha256)
        selected, held_out = previous["prompt_ids"], previous["held_out_prompt_ids"]
        groups, reviewed = previous["groups"], previous["reviewed_pairs"]
    else:
        selected, held_out = selected_problems(arguments)
        table = pd.read_parquet(Path(arguments["cache"]).parent / "cache/pool.parquet",
                                columns=["prompt_id", "group"])
        selected_groups = table.set_index("prompt_id").loc[selected, "group"]
        if selected_groups.isna().any():
            raise ValueError("training problem lacks a near-duplicate group")
        groups = sorted(set(selected_groups.astype(int)))
        reviewed = json.loads(Path(extra_excluded).read_text()) if extra_excluded else []
    reasons, decisions = extra_exclusions(reviewed, set(selected))
    checked = checked_logs(checkpoint, arguments, len(selected))
    if file_sha256(checkpoint) != digest:
        raise ValueError("reader checkpoint changed while building its record")
    result = dict(checkpoint=str(checkpoint), checkpoint_sha256=digest, arguments=arguments,
                  prompt_ids=selected, groups=groups, held_out_prompt_ids=held_out,
                  reviewed_pairs=decisions, extra_excluded_prompt_ids=sorted(reasons),
                  extra_excluded_reasons=reasons, training_logs=checked)
    if like:
        result["selection_source"] = dict(path=str(Path(like).resolve()), sha256=source_digest)
    Path(out_json).write_text(json.dumps(result, indent=2, default=str) + "\n")
    print(f"{len(selected)} training problems, {len(result['groups'])} groups, "
          f"{len(reasons)} extra exclusions, {len(checked)} checked logs; {out_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_json")
    parser.add_argument("checkpoint")
    parser.add_argument("--extra-excluded")
    parser.add_argument("--like")
    parser.add_argument("--like-sha256")
    main(**vars(parser.parse_args()))
