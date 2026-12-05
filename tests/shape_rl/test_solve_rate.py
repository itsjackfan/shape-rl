from pathlib import Path

import datasets
import pandas as pd

from shape_rl import data
from shape_rl.data import prompt_id

STOP = 9


def stage_a(root, rows):
    """Write one rollout shard from a list of (token count, reward) pairs per question."""
    (root / "rollout").mkdir(parents=True)
    pd.DataFrame({"prompt_id": [prompt_id(data._chat(q)) for q in rows],
                  "sample_ids": [[[1] * (n - 1) + [STOP] for n, _ in s] for s in rows.values()],
                  "sample_rewards": [[r for _, r in s] for s in rows.values()]}).to_parquet(root / "rollout/s000.prompts.parquet")


def source(qs):
    return datasets.Dataset.from_dict({"prompt": [data._chat(q) for q in qs], "answer": ["1"] * len(qs), "suite": ["math"] * len(qs)})


def test_mixed_solve_config(cfg_factory, monkeypatch):
    cfg = cfg_factory(overrides=["data/train=[mixed_solve]"])
    c = cfg.data.train
    assert list(c) == ["mixed_solve"] and c.mixed_solve.cap == cfg.model.max_new_tokens == 8192
    stage_a(Path(c.mixed_solve.rollouts), {"q": [(5, 1), (5, 0)], "r": [(5, 1), (5, 1)]})
    monkeypatch.setattr(data, "gsm8k", lambda split: source(["q"]))
    monkeypatch.setattr(data, "math", lambda split: source(["r"]))
    assert len(data.load_train(c)) == 1


def test_multiple_passes_keep_their_seeded_loader_order(tmp_path):
    questions = ['a', 'b', 'c', 'd', 'e']
    rows = source(questions)
    stage_a(tmp_path, {q: [(3, 1), (6, 1)] for q in questions})
    selected = data.by_solve_rate({'math': rows}, str(tmp_path), cap=4, passes=3, seed=19)
    expected = [prompt for seed in (19, 20, 21) for prompt in rows.shuffle(seed=seed)['prompt']]
    assert list(selected['prompt']) == expected
