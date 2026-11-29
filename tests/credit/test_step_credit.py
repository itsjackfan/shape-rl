"""Test how training assigns credit, the change in predicted chance of success across a span of response tokens.
The reader forecasts answers from hidden states and other responses to the same problem.

G sampled responses (tries), T loss tokens, D reader features."""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import torch
from shape_rl.advantage import ConservedStep, group_relative


def test_weight_zero_is_plain():
    rewards = torch.tensor([0., 0., 1., 0., 1., 0., 1., 1.])
    local = slice(2, 6)  # This slice takes two responses from each of two prompt groups.
    plain = group_relative(rewards, 4)[local]
    mask = torch.arange(8)[None] < torch.tensor([6, 2, 8, 3])[:, None]
    obs = dict(plain=plain, completion_mask=mask, boxes=[(2, 3, "3")] * 4, smoke=False)
    est = ConservedStep("", "", weight=0)
    result = est(rewards, 4, local, obs)
    assert torch.equal(result, plain[:, None] * mask)
    assert np.isnan(est.metrics["supported_share"])


def test_reader_training_list_uses_checkpoint_subset(tmp_path, monkeypatch):
    import runpy

    ids = ["f", "e", "d", "c", "b", "a", "ff"]
    problems = dict.fromkeys(range(6), SimpleNamespace(split="train", loss_points=1, tokens=10))
    problems[6] = SimpleNamespace(split="val")
    pool = SimpleNamespace(meta=pd.DataFrame({"prompt_id": ids}), problems=problems)
    monkeypatch.setattr("credit.data.pool", lambda cache: pool)
    cache = tmp_path / "cache"
    cache.mkdir()
    pd.DataFrame({"prompt_id": ids, "group": range(7)}).to_parquet(cache / "pool.parquet")

    reader = tmp_path / "reader.pt"
    args = dict(cache=str(cache), seed=1, eval_problems=0, fit_problems=2, train_fraction=.5,
                passes=1, max_updates=0, world_size=2, tag="subset")
    torch.save({"args": args}, reader)
    log = tmp_path / "train.out"
    log.write_text("[train] world 2; 3 training problems; 2 updates\n")

    script = Path(__file__).parents[2] / "scripts/tmp_ssl-diag/reader_training_list.py"
    rebuild = runpy.run_path(str(script))["main"]
    target = tmp_path / "trained.json"
    extras = tmp_path / "extras.json"
    extras.write_text(json.dumps([
        dict(prompt_id="copy", reason="Same question as b.", reader_prompt_id="b"),
        dict(prompt_id="unused", reason="Same question as a.", reader_prompt_id="a"),
    ]))
    rebuild(target, reader, extras)
    record = json.loads(target.read_text())
    # The seed selects problems 0 and 4 for fit checks and problem 3 for the rest of the training subset.
    assert record["prompt_ids"] == ["b", "c", "f"] and record["groups"] == [0, 3, 4]
    assert record["checkpoint"] == str(reader) and record["arguments"] == args
    assert record["extra_excluded_prompt_ids"] == ["copy"]
    assert record["extra_excluded_reasons"] == {"copy": "Same question as b."}
    assert record["held_out_prompt_ids"] == ["ff"]
    assert record["checkpoint_sha256"] == hashlib.sha256(reader.read_bytes()).hexdigest()
    assert record["reviewed_pairs"] == [
        dict(prompt_id="copy", reason="Same question as b.", reader_prompt_id="b",
             reader_selected=True, excluded=True),
        dict(prompt_id="unused", reason="Same question as a.", reader_prompt_id="a",
             reader_selected=False, excluded=False),
    ]
    log.write_text("[train] world 2; 4 training problems; 2 updates\n")
    with pytest.raises(AssertionError, match="training count differs"):
        rebuild(target, reader)


@pytest.fixture
def pilot_cache(tmp_path):
    """Only c0 qualifies for training. The reader trained on a0, b0 shares its group and d0 is a copy."""
    cache = tmp_path / "cache"
    cache.mkdir()
    pool = pd.DataFrame([
        ("a0", 1, "train"), ("b0", 1, "train"), ("c0", 2, "train"), ("d0", 8, "train"),
        ("ab", 3, "val"), ("cd", 4, "val"), ("ff", 4, "train"),
    ], columns=["prompt_id", "group", "split"])
    pool["out"] = np.where(pool.prompt_id == "ff", "ineligible", "")
    pool["text"] = ["find the value of 123 now", "sibling", "find the value of 456 now",
                    "other copy", "find the value of 123 now", "sum of squares", "held elsewhere"]
    pool.assign(source="math", answer="1").to_parquet(cache / "pool.parquet")
    tries = [(p, g, g % 2) for p in pool.prompt_id for g in range(8)]
    pd.DataFrame(tries, columns=["prompt_id", "g", "cat"]).to_parquet(cache / "meta_test.parquet")
    reader = tmp_path / "reader.pt"
    reader.write_bytes(b"first reader")
    training_list = tmp_path / "trained.json"
    training_list.write_text(json.dumps(dict(
        checkpoint=str(reader), checkpoint_sha256=hashlib.sha256(reader.read_bytes()).hexdigest(),
        groups=[1], prompt_ids=["a0"], held_out_prompt_ids=["ab"],
        extra_excluded_prompt_ids=["d0"], extra_excluded_reasons={"d0": "Cross-group copy."},
        arguments={"cache": str(tmp_path / "cache_cue")},
        reviewed_pairs=[dict(prompt_id="d0", reason="Cross-group copy.", reader_prompt_id="a0",
                             reader_selected=True, excluded=True)],
    )))
    readout = tmp_path / "readout.pt"
    readout.write_bytes(b"normalization statistics")
    from shape_rl.data import ordered_ids_sha256

    return [f"+train_ids_sha256={ordered_ids_sha256(['c0'])}",
            f"+val_ids_sha256={ordered_ids_sha256(['ab', 'cd'])}",
            f"+exclusion_list_sha256={hashlib.sha256(training_list.read_bytes()).hexdigest()}",
            f"+readout_sha256={hashlib.sha256(readout.read_bytes()).hexdigest()}",
            f"objective.estimator.readout={readout}", f"data.train.answer_diverse.cache={cache}",
            f"data.train.answer_diverse.reader_training_list={training_list}",
            f"objective.estimator.checkpoint={reader}"]


@pytest.fixture
def local_trainer(monkeypatch):
    from shape_rl import train

    trainer = Mock(first_box=None)
    logger = Mock()
    monkeypatch.setattr(train, "ShapeTrainer", lambda **kwargs: trainer)
    monkeypatch.setattr(train, "WandbLogger", lambda *args: logger)
    monkeypatch.setattr(train, "GRPOConfig", lambda **kwargs: None)
    monkeypatch.setattr(train, "instantiate", lambda spec: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: None)
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [42])
    return trainer, logger


@pytest.fixture
def saved_policy(cfg_factory, pilot_cache, local_trainer):
    from shape_rl import paths, train

    cfg = cfg_factory(overrides=["+pilot=train", "objective.estimator.weight=.1", *pilot_cache])
    train.run(cfg)
    checkpoint = paths.run_dir(cfg) / "checkpoint-1"
    checkpoint.mkdir()
    (checkpoint / "shape_state.pt").touch()
    (checkpoint / "flops.json").write_text('{"step": 1, "flops": 8}')
    return checkpoint


def test_disabled_diagnostics_finishes(cfg_factory, local_trainer, monkeypatch):
    from shape_rl import train

    cfg = cfg_factory(overrides=["diag=null"])
    monkeypatch.setattr(train, "train_dataset", lambda cfg: [])
    trainer, logger = local_trainer
    assert train.run(cfg) is trainer
    logger.finish.assert_called_once()


def test_policy_validation_draws(cfg_factory, pilot_cache, saved_policy, monkeypatch):
    from shape_rl import evaluate, paths

    cfg = cfg_factory("eval", overrides=["+pilot=eval", "ckpt=checkpoint-1", "seed=7", *pilot_cache])
    class Tokenizer:
        def decode(self, ids, **kwargs):
            pieces = {3: r"\boxed 1", 9: "<stop>"}
            return "".join(pieces[token] for token in ids)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: Tokenizer())
    monkeypatch.setattr("shape_rl.rewards.stop_ids", lambda *args: {9})
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [42])
    class Engine:
        def __init__(self, cfg, stops, pretrained):
            assert pretrained == paths.run_dir(cfg) / "checkpoint-1"
        def run(self, prompts, n, caps, temperature, keys, collect, save, seeds):
            assert n == 4 and temperature == 1 and list(caps) == [16384, 16384]
            assert seeds == {"ab": 0xab ^ 7, "cd": 0xcd ^ 7}
            for i, key in enumerate(keys):
                collect(key, [([3, 9], True)] * i + [([], False)] * (n-i))
    monkeypatch.setattr("shape_rl.rollout.Engine", Engine)
    assert evaluate.run(cfg)["test/mean_score"] == 1/8
    records = [json.loads(line) for line in (evaluate.eval_dir(cfg) / "outcomes.jsonl").read_text().splitlines()]
    assert [(r["group"], len(r["draws"])) for r in records] == [(3, 4), (4, 4)]
    assert records[1]["draws"][0]["loss_length"] == 1
    expected = dict(reader_training_list=cfg.data.train.answer_diverse.reader_training_list,
                    checkpoint=cfg.objective.estimator.checkpoint, split="val", before=2,
                    removed_by_id=0, removed_by_group=0, removed_by_extra_id=0, left=2)
    assert all(r["reader_overlap"] == expected for r in records)


def test_audit_matches_length_filtered_training(cfg_factory, pilot_cache, tmp_path, monkeypatch):
    import runpy
    from shape_rl.data import ordered_ids_sha256

    cfg = cfg_factory(overrides=["+pilot=train", *pilot_cache])
    source = cfg.data.train.answer_diverse
    scripts = Path(__file__).parents[2] / "scripts/tmp_ssl-diag"
    monkeypatch.syspath_prepend(str(scripts))
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda _: None)
    monkeypatch.setattr("shape_rl.data.chat_prompt_ids", lambda *args: [1, 2])
    audit = runpy.run_path(str(scripts / "pilot_overlap.py"))["main"]
    target = tmp_path / "audit.json"
    audit(target, source.reader_checkpoint, source.reader_training_list,
          overrides=[*pilot_cache, "max_prompt_len=1"])
    report = json.loads(target.read_text())
    assert report["cache"] == str(Path(source.cache).resolve())
    assert report["pilot train"]["left after filter"]["prompts"] == 1
    assert report["pilot train"]["final prompts"]["prompts"] == 0
    assert report["pilot train"]["removed by prompt length"] == 1
    assert report["train_ids_sha256"] == ordered_ids_sha256([])
    assert report["val_ids_sha256"] == ordered_ids_sha256(["ab", "cd"])


def test_launcher_honors_explicit_nonpreemptible_queue(cfg_factory, tmp_path, monkeypatch, frozen_launcher):
    import runpy
    import subprocess
    import time
    from shape_rl import paths

    cfg = cfg_factory()
    launcher = frozen_launcher
    calls = []
    def scheduler(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(stderr="to start at 2026-11-27T12:00:00")
    monkeypatch.setattr(subprocess, "run", scheduler)
    monkeypatch.setattr(time, "sleep", lambda _: None)
    monkeypatch.setattr(paths, "code_hash", lambda: "frozen-source")
    launcher["main"]([
        "train", "+pilot=smoke", f"exp={cfg.exp}", f"ablation={cfg.ablation}", f"log_path={cfg.log_path}",
        f"output_root={tmp_path / 'outputs'}", "--gpus=2", "--sbatch=--no-requeue",
        "--queues=kempner_h200:kempner_krajan_lab:nvidia_h200",
    ])
    assert len(calls) == 2
    for command in calls:
        assert "--partition=kempner_h200" in command
        assert "--account=kempner_krajan_lab" in command
        assert "--gres=gpu:nvidia_h200:2" in command
        assert "--no-requeue" in command


@pytest.fixture
def frozen_launch_root(tmp_path):
    import shutil

    source = Path(__file__).parents[2]
    root = tmp_path / "frozen"
    shutil.copytree(source / "configs", root / "configs")
    names = ["cluster/launch.py", "cluster/run.sbatch", "src/shape_rl/__init__.py",
             "src/shape_rl/data.py", "src/shape_rl/paths.py"]
    for name in names:
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    (root / ".gitinfo").write_text("test-exp frozen-source\n")
    files = [*names, ".gitinfo", *[str(p.relative_to(root)) for p in (root / "configs").rglob("*") if p.is_file()]]
    (root / "frozen.json").write_text(json.dumps({"files": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in files
    }}))
    return root


@pytest.fixture
def frozen_launcher(frozen_launch_root, monkeypatch):
    import runpy
    from shape_rl import paths

    monkeypatch.setattr(paths, "ROOT", frozen_launch_root)
    monkeypatch.setenv("HF_HOME", str(frozen_launch_root.parent / "hf"))
    return runpy.run_path(str(frozen_launch_root / "cluster/launch.py"))
