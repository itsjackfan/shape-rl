import json

import datasets
import pytest


@pytest.mark.slow
def test_train_smoke_diag(cfg_factory, monkeypatch):
    from shape_rl import train

    rows = {"prompt": [[{"role": "user", "content": f"{i}+1?"}] for i in range(4)], "answer": ["1"] * 4, "suite": ["math"] * 4}
    monkeypatch.setattr("shape_rl.data.load_train", lambda _: datasets.Dataset.from_dict(rows))
    # Mixed rewards give each prompt group a nonzero policy gradient.
    monkeypatch.setattr("shape_rl.rewards.Correctness.__call__",
                        lambda self, completions, **kwargs: [float(i % 2) for i in range(len(completions))])
    # Multiple policy iterations request the scoring pass measured by the layer diagnostics.
    cfg = cfg_factory(overrides=["model=tiny", "objective=grpo", "train.max_steps=1", "train.per_device_train_batch_size=4",
                                 "train.gradient_accumulation_steps=1", "train.num_generations=2", "train.bf16=false",
                                 "train.gradient_checkpointing=false", "+train.num_iterations=2",
                                 "diag.repr_every=1", "diag.optim_every=1", "diag.samples_every=1", "diag.adv_every=1"])
    trainer = train.run(cfg)
    hist = {k: v for h in trainer.state.log_history for k, v in h.items()}
    assert hist["optim/grad_norm/total"] > 0 and hist["optim/update_rel/layer00"] > 0
    assert hist["repr/res_norm/0"] > 0 and 0 <= hist["repr/w_varshare/0"] <= 1 and "adv/pos0" in hist
    with open(f"{trainer.args.output_dir}/samples/step_00001.jsonl") as f:
        rows = [json.loads(x) for x in f]
    assert len(rows) == 4 and {"prompt", "completion", "advantage", "correctness"} <= set(rows[0])
