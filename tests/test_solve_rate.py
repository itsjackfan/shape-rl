"""The solve-rate train filter (data.by_solve_rate, configs/data/train/mixed_solve.yaml)."""
from pathlib import Path

import datasets
import pandas as pd

from shape_rl import data
from shape_rl.rollout import prompt_id

STOP = 9


def stage_a(root, rows):
    """A fake stage-A shard: rows = {question: [(n_tokens, reward)] * samples}."""
    (root / "rollout").mkdir(parents=True)
    pd.DataFrame({"prompt_id": [prompt_id(data._chat(q)) for q in rows],
                  "sample_ids": [[[1] * (n - 1) + [STOP] for n, _ in s] for s in rows.values()],
                  "sample_rewards": [[r for _, r in s] for s in rows.values()]}).to_parquet(root / "rollout/s000.prompts.parquet")


def source(qs):
    return datasets.Dataset.from_dict({"prompt": [data._chat(q) for q in qs], "answer": ["1"] * len(qs), "suite": ["math"] * len(qs)})


def test_by_solve_rate_keeps_mixed_prompts(tmp_path):
    """Mixed outcomes are kept; always or never solved are dropped; a correct sample longer than the cap counts as 0;
    truncated samples (-1) count as 0; a prompt without samples is dropped."""
    stage_a(tmp_path, {"mixed": [(5, 1), (5, 0)], "always": [(5, 1), (5, 1)], "never": [(5, 0), (5, -1)],
                       "long": [(5, 1), (11, 1)], "trunc": [(5, 1), (16, -1)]})
    ds = data.by_solve_rate({"a": source(["mixed", "always", "never"]), "b": source(["long", "trunc", "unsampled"])},
                            str(tmp_path), cap=10)
    assert sorted(m[-1]["content"].split("\n")[0] for m in ds["prompt"]) == ["long", "mixed", "trunc"]
    assert set(ds.column_names) == {"prompt", "answer", "suite"}


def test_mixed_solve_config(cfg_factory, monkeypatch):
    """data/train=[mixed_solve] reads the full counterfactual dataset under output_root at the model's response cap."""
    cfg = cfg_factory(overrides=["data/train=[mixed_solve]"])
    c = cfg.data.train
    assert list(c) == ["mixed_solve"] and c.mixed_solve.cap == cfg.model.max_new_tokens == 8192
    stage_a(Path(c.mixed_solve.rollouts), {"q": [(5, 1), (5, 0)], "r": [(5, 1), (5, 1)]})
    monkeypatch.setattr(data, "gsm8k", lambda split: source(["q"]))
    monkeypatch.setattr(data, "math", lambda split: source(["r"]))
    assert len(data.load_train(c)) == 1
