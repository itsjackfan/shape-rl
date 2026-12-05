"""Test the training and evaluation entry points with a temporary run directory and in-memory examples."""

import datasets
import pytest

from shape_rl import evaluate, train


def test_evaluate_mocked(cfg_factory, monkeypatch):
    import lm_eval

    calls = {}

    def fake_simple_evaluate(**kw):
        calls.update(kw)
        return {"results": {t: {"exact_match,flexible-extract": 1.0, "exact_match,none": 1.0, "math_verify,none": 1.0,
                                "pass@1,create_test": 1.0, "pass_at_1,extract_code": 1.0, "exact_match,remove_whitespace": 1.0}
                            for t in kw["tasks"]}}

    monkeypatch.setattr(lm_eval, "simple_evaluate", fake_simple_evaluate)
    cfg = cfg_factory("eval", overrides=["model=tiny"])
    metrics = evaluate.run(cfg)
    assert metrics["test/mean_score"] == 1.0
    assert "pretrained=trl-internal-testing" in calls["model_args"]
    assert (evaluate.eval_dir(cfg) / "results.json").exists()


@pytest.mark.slow
@pytest.mark.parametrize("objective", ["noop", "dapo"])
def test_train_smoke(cfg_factory, monkeypatch, objective):
    rows = {"prompt": [[{"role": "user", "content": f"{i}+1?"}] for i in range(4)], "answer": ["1"] * 4, "suite": ["math"] * 4}
    monkeypatch.setattr("shape_rl.data.load_train", lambda _: datasets.Dataset.from_dict(rows))
    cfg = cfg_factory(overrides=["model=tiny", f"objective={objective}", "train.max_steps=1", "train.per_device_train_batch_size=4",
                                 "train.gradient_accumulation_steps=1", "train.num_generations=2", "train.bf16=false",
                                 "train.gradient_checkpointing=false"])
    trainer = train.run(cfg)
    hist = trainer.state.log_history
    assert trainer.state.global_step == 1 and trainer.flops_total > 0
    assert any("math/mean_score" in h for h in hist) and any("flops" in h for h in hist)


def test_weights_follow_reward_names(cfg_factory):
    cfg = cfg_factory(overrides=['objective=dapo', '+objective.trl.reward_weights={overlong:0.3,correctness:1.0}'])
    assert train.grpo_kwargs(cfg)['reward_weights'] == [1., .3]
    cfg = cfg_factory(overrides=['objective=dapo', '+objective.trl.reward_weights={correctness:1.0}'])
    with pytest.raises(ValueError, match='match the configured rewards'):
        train.grpo_kwargs(cfg)
