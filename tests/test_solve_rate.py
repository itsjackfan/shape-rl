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


def test_passes_are_ordered_permutations(cfg_factory, monkeypatch):
    """passes = 3: the train set (after train.py's prompt-length filter) is 3 contiguous blocks, each a permutation of the
    kept prompts, in different orders."""
    from shape_rl import train

    cfg = cfg_factory(overrides=["model=tiny", "data/train=[mixed_solve]", "data.train.mixed_solve.passes=3"])
    qs = [f"q{i}" for i in range(8)]
    stage_a(Path(cfg.data.train.mixed_solve.rollouts), {q: [(5, 1), (5, 0)] for q in qs} | {"easy": [(5, 1), (5, 1)]})
    monkeypatch.setattr(data, "gsm8k", lambda split: source(qs[:4] + ["easy"]))
    monkeypatch.setattr(data, "math", lambda split: source(qs[4:]))
    names = [m[-1]["content"].split("\n")[0] for m in train.train_dataset(cfg)["prompt"]]
    blocks = [names[i * 8:(i + 1) * 8] for i in range(3)]
    assert len(names) == 24 and all(sorted(b) == qs for b in blocks) and len({tuple(b) for b in blocks}) == 3


def test_requeue_after_budget_trains_nothing(cfg_factory, monkeypatch):
    """A job preempted after its last checkpoint reached budget.max_flops returns before it builds the trainer; below the
    budget it resumes as before."""
    import json

    from shape_rl import paths, train

    cfg = cfg_factory(overrides=["model=tiny", "budget.max_flops=100", "train.bf16=false"])
    ck = paths.run_dir(cfg) / "checkpoint-7"
    ck.mkdir(parents=True)
    (ck / "shape_state.pt").touch()
    monkeypatch.setenv("SLURM_RESTART_COUNT", "1")

    class Built(Exception):
        pass

    def build(*a, **k):
        raise Built
    monkeypatch.setattr(train, "ShapeTrainer", build)
    monkeypatch.setattr(train, "train_dataset", lambda cfg: None)
    for flops in (150.0, 100.0):  # over and exactly at the budget (FlopBudget stops at done >= max_flops)
        (ck / "flops.json").write_text(json.dumps({"flops": flops}))
        assert train.run(cfg) is None
    (ck / "flops.json").write_text(json.dumps({"flops": 50.0}))
    try:
        train.run(cfg)
        assert False, "expected the trainer to be built"
    except Built:
        pass
