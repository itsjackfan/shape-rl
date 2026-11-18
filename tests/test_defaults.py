import datasets
import pytest

from shape_rl import train


def test_eval_keeps_checkpoints_by_default(cfg_factory):
    assert cfg_factory("eval").eval.delete_evaluated is False


@pytest.mark.parametrize("objective,head", [("hvalue", "c2-head"), ("hcritic", "b3-head")])
def test_head_paths_follow_exp(cfg_factory, objective, head):
    cfg = cfg_factory(overrides=[f"objective={objective}"])
    assert cfg.objective.estimator.init == f"{cfg.output_root}/{cfg.exp}/{head}/head_seed0.pt"


@pytest.mark.slow
def test_train_saves_final_weights(cfg_factory, monkeypatch):
    rows = {"prompt": [[{"role": "user", "content": f"{i}+1?"}] for i in range(4)], "answer": ["1"] * 4, "suite": ["math"] * 4}
    monkeypatch.setattr("shape_rl.data.load_train", lambda _: datasets.Dataset.from_dict(rows))
    cfg = cfg_factory(overrides=["model=tiny", "objective=noop", "train.max_steps=1", "train.per_device_train_batch_size=4",
                                 "train.gradient_accumulation_steps=1", "train.num_generations=2", "train.bf16=false",
                                 "train.gradient_checkpointing=false", "train.save_steps=100", "+train.use_cpu=true"])
    trainer = train.run(cfg)
    assert trainer.state.global_step == 1
    assert (train.paths.run_dir(cfg) / "checkpoint-1" / "config.json").exists()
