import json
import math
from collections import defaultdict
from types import SimpleNamespace

import datasets
import pytest
import torch

from shape_rl.diagnostics import LayerStats, OptimStats
from shape_rl.trainer import OptimDiag


def test_zero_decoder_write_has_undefined_variance_share_and_cosine():
    stats = LayerStats([None], D=2)
    residual = torch.tensor([[1., 0.], [0., 1.]])
    stats.update(0, residual, torch.zeros_like(residual))
    metrics = stats.finalize(lambda value: value, "cpu")
    assert math.isnan(metrics["w_varshare/0"])
    assert math.isnan(metrics["w_cos/0"])
    assert metrics["w_norm/0"] == 0
    assert metrics["res_norm/0"] == 1


@pytest.mark.parametrize("partitioned, expected_norm", [
    ((False, False), 5.),
    ((True, True), math.sqrt(50)),
    ((False, True), math.sqrt(41)),
])
def test_optimizer_norm_counts_each_parameter_once(monkeypatch, partitioned, expected_norm):
    params = [torch.nn.Parameter(torch.tensor([1.])), torch.nn.Parameter(torch.tensor([2.]))]
    for parameter, gradient, sharded in zip(params, (3., 4.), partitioned):
        parameter.grad = torch.tensor([gradient])
        if sharded:
            parameter.ds_id = 0
    # Stand in for DeepSpeed's local-partition getters with already-local tensors.
    monkeypatch.setattr(OptimStats, "_local", staticmethod(lambda p: (p.data, p.grad)))
    model = SimpleNamespace(named_parameters=lambda: zip(("layers.0.a", "layers.0.b"), params))
    trainer = SimpleNamespace(
        model=model, is_deepspeed_enabled=False, sampled_credit=False,
        accelerator=SimpleNamespace(unwrap_model=lambda value: value, device="cpu", num_processes=2),
        state=SimpleNamespace(global_step=0), _reduce_sum=lambda value: value * 2,
        _metrics={"train": defaultdict(list)},
    )
    callback = OptimDiag(trainer, every=1)
    callback.on_train_begin(None, None, None)
    callback.on_pre_optimizer_step(None, None, None)
    with torch.no_grad():
        for parameter in params:
            parameter.add_(1)
    callback.on_optimizer_step(None, None, None)
    metrics = trainer._metrics["train"]
    assert metrics["optim/grad_norm/total"] == pytest.approx([expected_norm])
    assert metrics["optim/grad_norm/layer00"] == pytest.approx([expected_norm])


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
