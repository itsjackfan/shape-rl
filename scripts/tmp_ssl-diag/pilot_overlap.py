"""Check prompts for overlap with training data for a reader, which forecasts answer categories from an appended prompt.
Count shared prompt IDs and training groups before exclusions, after exclusions and after the training length limit.
For each retained prompt, report its maximum training-set similarity: shared word trigrams divided by their union.
List pairs above 0.3 as written or above 0.5 with numbers masked. These lists identify possible overlaps for
inspection. They do not change the selected IDs. The digest identifies the final IDs in dataset order.

Usage: python scripts/tmp_ssl-diag/pilot_overlap.py OUT_JSON CHECKPOINT_PT READER_TRAINING_LIST_JSON
       [--override SETTING]
"""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir

from shape_rl import paths

from old_set_duplicates import similar_pairs
from shape_rl.data import (ReaderExclusions, answer_diverse_candidates, filter_prompt_length,
                           ordered_ids_sha256)


def counts(ids, table, trained, held_out, groups):
    ids = set(ids)
    return {
        "prompts": len(ids),
        "trained on by the reader (same prompt id)": len(ids & trained),
        "share a recorded reader training group": int(table.loc[sorted(ids), "group"].isin(groups).sum()),
        "in the reader held-out split": len(ids & held_out),
        "in neither reader split (by id)": len(ids - trained - held_out),
    }


def similarities(table, left, trained):
    result = {}
    for kind, masked, threshold in [("as written", False, .3), ("numbers masked", True, .5)]:
        largest, pairs = similar_pairs(table, left, sorted(trained), masked, threshold)
        result[kind] = {
            "largest similarity per prompt": dict(zip(left, largest.tolist())),
            "listing threshold": threshold,
            "pairs": [dict(similarity=p["similarity"], prompt_id=p["old-set id"],
                           reader_prompt_id=p["reader id"], prompt=p["old-set problem"],
                           reader_prompt=p["reader problem"]) for p in pairs],
        }
    return result


def main(out_json, checkpoint, reader_training_list, overrides=None):
    config_dir = Path(os.environ.get("SLURM_SUBMIT_DIR", paths.ROOT)) / "configs"
    with initialize_config_dir(config_dir=str(config_dir.resolve()), version_base=None):
        cfg = compose(config_name="train", overrides=["+pilot=train", *(overrides or [])])
    reader = ReaderExclusions(reader_training_list, checkpoint)
    record = reader.record
    cache = Path(cfg.data.train.answer_diverse.cache).resolve()
    pool = pd.read_parquet(cache / "pool.parquet")
    table = pool.set_index("prompt_id")
    trained = set(record["prompt_ids"])
    held_out = set(record["held_out_prompt_ids"])
    groups = set(record["groups"])
    report = {
        "reader checkpoint": str(Path(checkpoint).resolve()),
        "exclusion_list_sha256": reader.digest,
        "cache": str(cache),
        "model": str(cfg.model.path),
        "max_prompt_len": cfg.max_prompt_len,
        "reader exclusion record": str(Path(reader_training_list).resolve()),
        "reader training problems": len(trained),
        "reader held-out (val) problems": len(held_out),
        "extra excluded prompts": len(record["extra_excluded_prompt_ids"]),
    }
    for split in ("train", "val"):
        candidates = answer_diverse_candidates(cache, split, pool)
        rows, provenance = reader.split(pool, candidates, split)
        before = candidates.prompt_id.tolist()
        left = rows.prompt_id.tolist()
        final = reader.dataset(cache, split)
        if split == "train":
            final = filter_prompt_length(final, cfg.model, cfg.max_prompt_len)
        final_ids = list(final["prompt_id"])
        report[f"{split}_ids_sha256"] = ordered_ids_sha256(final_ids)
        report[f"pilot {split}"] = {
            "before filter": counts(before, table, trained, held_out, groups),
            "left after filter": counts(left, table, trained, held_out, groups),
            "final prompts": counts(final_ids, table, trained, held_out, groups),
            "ordered_prompt_ids": final_ids,
            "removed by prompt length": len(left) - len(final_ids),
            "filter": provenance,
            "3-gram Jaccard similarity for prompts left": similarities(table, final_ids, trained),
        }
        print(f"pilot {split}: {len(before)} candidates, {len(left)} after exclusions, "
              f"{len(final_ids)} final; sha256={report[f'{split}_ids_sha256']}", flush=True)
    Path(out_json).write_text(json.dumps(report, indent=2) + "\n")
    print(f"overlap report: {out_json}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_json")
    parser.add_argument("checkpoint")
    parser.add_argument("reader_training_list")
    parser.add_argument("--override", dest="overrides", action="append", default=[])
    main(**vars(parser.parse_args()))
