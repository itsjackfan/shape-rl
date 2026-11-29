"""Test policy training with prefix values estimated by sampling continuations from a response cut at a token position.
N counts all tries (sampled responses), n local tries, T completion tokens, and C draws per prefix."""
import sys
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
import pytest
import torch

from shape_rl.advantage import SampledStep, group_relative
from shape_rl.trainer import ShapeTrainer


def engine(requests, suffix, finish=lambda j: "stop"):
    """Record requests and reverse each prompt's draws so the caller must restore their order."""
    def generate(prompts, sampling_params, use_tqdm):
        outputs = []
        for prompt, params in zip(prompts, sampling_params, strict=True):
            requests.append((prompt["prompt_token_ids"], params))
            draws = [SimpleNamespace(index=j, token_ids=suffix(j), finish_reason=finish(j)) for j in range(params.n)]
            outputs.append(SimpleNamespace(outputs=list(reversed(draws))))
        return outputs

    return SimpleNamespace(mode="colocate", tensor_parallel_size=1, enable_sleep_mode=False, temperature=.9,
                           repetition_penalty=1., top_k=-1, top_p=1., min_p=0., generation_kwargs={"top_p": .8},
                           max_completion_length=7, llm=SimpleNamespace(generate=generate))


def test_flat_groups_draw_only_when_switched_on_and_keep_credit_and_metric_names(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    rewards_N = torch.tensor([0., 1., 1., 1.])  # Both tries in the second group earn the same reward.
    ids = torch.ones(4, 5, dtype=torch.long)
    obs = dict(prompt_ids=torch.arange(10, 14)[:, None], prompt_mask=torch.ones(4, 1), completion_ids=ids,
               completion_mask=torch.ones_like(ids), boxes=[(5, 5, None)] * 4, plain=group_relative(rewards_N, 2),
               try_weights=torch.ones(4), answers=["7"] * 4, step=0, training_seed=0,
               completion_lengths=torch.full((4,), 5), first_box_grader=SimpleNamespace(stops=set(), grade_ids=lambda ids, answer: [1.] * len(ids)),
               output_dir=tmp_path, rank=0, flop_model=SimpleNamespace(forward=lambda lengths: 0.))
    runs = {}
    for weight, switch in ((1., False), (1., True), (0., False)):
        requests = []
        estimator = SampledStep("td", weight, 2, 2, 3, switch)
        adv_nT = estimator(rewards_N, 2, slice(0, 4), dict(obs, generation=engine(requests, lambda j: [9])))
        runs[weight, switch] = adv_nT, estimator.metrics, {prompt[0] for prompt, _ in requests}
    (skip, skip_metrics, skip_rows), (every, every_metrics, every_rows), (plain, plain_metrics, _) = runs.values()
    assert (skip_rows, every_rows) == ({10, 11}, {10, 11, 12, 13})
    assert torch.equal(skip, every)
    assert torch.equal(plain, obs["plain"][:, None] * obs["completion_mask"])
    assert (skip_metrics["grid_points"], skip_metrics["sampled_points"], skip_metrics["branch_draws"]) == (8, 4, 8)
    assert skip_metrics["sampled_grid_points"] == skip_metrics["nonflat_grid_points"] == 4
    assert skip_metrics["rank_0/branch_draws"] == 8
    assert every_metrics["sampled_points"] == 8
    assert not any(key.startswith("own_residual/") for key in plain_metrics)
    assert "split_half/nonflat_groups/early_pearson" in skip_metrics
    assert "split_half/all_groups/early_pearson" in every_metrics
    assert "own_residual/fixed_512/mean" in skip_metrics


@pytest.fixture
def weight_check_trainer():
    trainer_weight, engine_weight = torch.ones(8), torch.ones(8)
    name = "model.layers.0.mlp.down_proj.weight"
    model = SimpleNamespace(training=True, named_parameters=lambda: [(name, trainer_weight)])
    engine_model = SimpleNamespace(named_parameters=lambda: [(name, engine_weight)])
    runner = SimpleNamespace(model=engine_model)
    executor = SimpleNamespace(driver_worker=SimpleNamespace(model_runner=runner))
    generation = SimpleNamespace(mode="colocate", tensor_parallel_size=1, enable_sleep_mode=False,
                                 model=model, _dist=SimpleNamespace(gather_params=lambda params: nullcontext()),
                                 llm=SimpleNamespace(llm_engine=SimpleNamespace(model_executor=executor)))
    trainer = SimpleNamespace(model=model, vllm_generation=generation,
                              accelerator=SimpleNamespace(device="cpu", gather=lambda x: x),
                              _metrics={"train": defaultdict(list)}, log=lambda metrics: None)
    return trainer, trainer_weight, engine_weight


@pytest.mark.parametrize("second_weight", [1., 2.])
def test_engine_weight_agreement_logs_movement(weight_check_trainer, second_weight):
    trainer, trainer_weight, engine_weight = weight_check_trainer
    ShapeTrainer._check_sampled_engine_weights(trainer)
    trainer_weight.fill_(second_weight)
    engine_weight.fill_(second_weight)
    ShapeTrainer._check_sampled_engine_weights(trainer)
    metrics = trainer._metrics["train"]
    assert metrics["engine_weights/rank_0/matches_trainer"] == [1., 1.]
    assert metrics["engine_weights/rank_0/changed_from_first"] == [0., float(second_weight != 1.)]


def test_engine_weight_mismatch_still_aborts(weight_check_trainer):
    trainer, _, engine_weight = weight_check_trainer
    ShapeTrainer._check_sampled_engine_weights(trainer)
    engine_weight.fill_(2.)
    with pytest.raises(RuntimeError, match="mismatched engine weights"):
        ShapeTrainer._check_sampled_engine_weights(trainer)
