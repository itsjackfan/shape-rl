from types import SimpleNamespace

import pytest
import torch
from trl import GRPOTrainer
from trl.trainer.utils import shuffle_sequence_dict

from shape_rl.advantage import group_relative
from shape_rl.paired_credit import counterfactual_delta, prefix_eligible, prefix_loss
from shape_rl.trainer import ShapeTrainer


@pytest.mark.parametrize('ones', [0, 1, 4, 7, 8])
def test_counterfactual_delta(ones):
    rewards = torch.tensor([1.] * ones + [0.] * (8 - ones))
    expected = []
    for i in range(8):
        zero, one = rewards.clone(), rewards.clone()
        zero[i], one[i] = 0., 1.
        expected.append(group_relative(one, 8)[i] - group_relative(zero, 8)[i])
    torch.testing.assert_close(counterfactual_delta(rewards, 8), torch.stack(expected))


def test_causal_prefix_eligibility():
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(0, 0, 'x' if 98 in row else None) for row in rows])
    assert prefix_eligible([1] * 256 + [99], grader, 16384)
    assert prefix_eligible([1] * 256 + [98], grader, 16384)
    assert not prefix_eligible([1] * 255 + [99], grader, 16384)
    assert not prefix_eligible([1] * 255 + [98], grader, 16384)
    assert not prefix_eligible([1] * 255, grader, 16384)


@pytest.mark.parametrize('weight', [0., 0.7])
def test_zero_correction_preserves_base_loss_and_gradient(monkeypatch, weight):
    trainer = object.__new__(ShapeTrainer)
    trainer.model = SimpleNamespace(training=True)
    trainer.current_gradient_accumulation_steps = 3
    logps = torch.randn(2, 300, requires_grad=True)
    inputs = dict(completion_mask=torch.ones_like(logps), paired_coefficient=torch.zeros(2))

    def base(self, model, inputs):
        self._paired_logps = logps
        return weight * logps.square().mean() / 3

    monkeypatch.setattr(GRPOTrainer, '_compute_loss', base)
    expected = base(trainer, None, inputs)
    loss = trainer._compute_loss(None, inputs)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, logps, retain_graph=True)[0],
                               torch.autograd.grad(expected, logps)[0])
    assert trainer._paired_logps is None
    assert not trainer._capture_paired_logps


def test_prefix_gradient_swap_tail_and_shuffle():
    logps = torch.randn(4, 400, requires_grad=True)
    mask = torch.ones_like(logps)
    mask[0, 19] = 0
    delta = torch.tensor([0., 0.5, -0.3, 0.2])
    loss = prefix_loss(logps, delta, mask, 3)
    grad = torch.autograd.grad(loss, logps)[0]
    assert not grad[:, 256:].any()
    assert not grad[0].any()
    swapped = torch.autograd.grad(prefix_loss(logps, -delta, mask, 3), logps)[0]
    torch.testing.assert_close(grad + swapped, torch.zeros_like(grad))
    batch = shuffle_sequence_dict(dict(logps=logps, correction=delta, mask=mask))
    shuffled = prefix_loss(batch['logps'], batch['correction'], batch['mask'], 3)
    torch.testing.assert_close(shuffled, loss)
    torch.testing.assert_close(torch.autograd.grad(shuffled, logps)[0], grad)
    torch.testing.assert_close(grad[1, :256], torch.full((256,), -0.5 / (4 * 256 * 3)))


@pytest.mark.parametrize('weight', [0., 0.8])
def test_real_trl_loss_capture_and_correction(monkeypatch, weight):
    from collections import defaultdict

    trainer = object.__new__(ShapeTrainer)
    trainer.model = SimpleNamespace(training=True)
    trainer.current_gradient_accumulation_steps = 2
    trainer._scoring = False
    trainer._metrics = {'train': defaultdict(list)}
    trainer.accelerator = SimpleNamespace(gather=lambda x: x, reduce=lambda x, **kw: x)
    trainer.args = SimpleNamespace(delta=None)
    for key, value in dict(aux_loss_enabled=False, top_entropy_quantile=1., off_policy_mask_threshold=None,
                           importance_sampling_level='sequence', beta=0., loss_type='grpo', epsilon_low=.2,
                           epsilon_high=.2, use_vllm=True, vllm_importance_sampling_correction=True,
                           _entropy_bonus_enabled=False).items():
        setattr(trainer, key, value)
    logps = torch.randn(2, 300, requires_grad=True)
    calls = []

    def scoring(*args, **kwargs):
        calls.append(1)
        return logps, torch.ones_like(logps), None

    monkeypatch.setattr(GRPOTrainer, '_get_per_token_logps_and_entropies', scoring)
    inputs = dict(prompt_ids=torch.ones(2, 3, dtype=torch.long), prompt_mask=torch.ones(2, 3),
                  completion_ids=torch.ones(2, 300, dtype=torch.long), completion_mask=torch.ones(2, 300),
                  advantages=torch.tensor([1., -1.]), importance_sampling_ratio=torch.full((2, 1), weight))
    baseline = GRPOTrainer._compute_loss(trainer, None, inputs)
    baseline_grad = torch.autograd.grad(baseline, logps, retain_graph=True)[0]
    coefficient = torch.tensor([0.2, -0.1])
    loss = trainer._compute_loss(None, dict(inputs, paired_coefficient=coefficient))
    assert len(calls) == 2
    expected = baseline + prefix_loss(logps, coefficient, inputs['completion_mask'], 2)
    torch.testing.assert_close(loss, expected)
    gradient = torch.autograd.grad(loss, logps, retain_graph=True)[0]
    torch.testing.assert_close(gradient, torch.autograd.grad(expected, logps)[0])
    torch.testing.assert_close(gradient[:, 256:], baseline_grad[:, 256:])
    assert gradient[:, :256].abs().sum() > 0
    assert trainer._paired_logps is None


def test_uniform_groups_get_one_fork_and_omitted_stop_is_absorbing(tmp_path, monkeypatch):
    from shape_rl.paired_credit import PairedControl

    fitted = tmp_path / 'fit.json'
    fitted.write_text('{"lambda": 0.5, "live_value": 0.25}')
    estimator = PairedControl(fitted, None, None, stop_only=True)
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(len(row), len(row), None) for row in rows],
                             grade_ids=lambda rows, answers: [0.] * len(rows))
    obs = dict(plain=torch.zeros(8), generation=SimpleNamespace(generation_kwargs={}, max_completion_length=16384),
               completion_ids=torch.ones(8, 3000, dtype=torch.long), completion_lengths=torch.full((8,), 3000),
               first_box_grader=grader, answers=['0'] * 8,
               flop_model=SimpleNamespace(forward=lambda lengths: 0.))

    def draw(obs, first, points, counts, seed, horizon):
        assert points == [(i, 256) for i in range(8)]
        assert counts == [1] * 8 and horizon == 2048
        results = [(i, 256, [[1] * 300], [0.], [SimpleNamespace(finish_reason='stop')]) for i in range(8)]
        return [], 16384, results, (8, 8, 352, 2048, .01), 0.

    monkeypatch.setattr('shape_rl.paired_credit._draw_prefixes', draw)
    actual = estimator(torch.zeros(8), 8, slice(0, 8), obs)
    torch.testing.assert_close(actual, torch.zeros(8))
    expected = -0.125 * counterfactual_delta(torch.zeros(8), 8)
    torch.testing.assert_close(obs['paired_coefficient'], expected)
    assert estimator.metrics['branch_draws'] == 8
    assert all(row['fork_ended'] for row in obs['paired_replay']['rows'])


def test_physical_absorption_uses_first_box_length(tmp_path):
    from shape_rl.paired_credit import PairedControl, physical_forecast

    fitted = tmp_path / 'physical.json'
    fitted.write_text('{"form":"physical","beta_stop":1,"beta_hidden":0,"live_reward_inverse_length":0.1,"live_inverse_length":0.2,"live_f_mean":0.3}')
    estimator = PairedControl(fitted, None, None)
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(500, 510, '1') for row in rows],
                             grade_ids=lambda rows, answers: [1.] * len(rows))
    # Native sampler continued beyond the first completed box; only the box-end loss length enters B.
    value, absorbed, reward, length = estimator._components(
        dict(first_box_grader=grader, answers=['1']), 0, [1] * 2304, False, -0.4)
    assert absorbed and reward == 1 and length == 510
    assert value == [256 * .6 / 510, 0.]
    assert not estimator.hidden
    assert physical_forecast(False, None, 2304, -.4, .1, .2) == pytest.approx(.02)
    assert physical_forecast(True, 0., 600, -.4, .1, .2) == pytest.approx(-256 * .4 / 600)


@pytest.mark.slow
def test_real_trainer_applies_auxiliary_with_zero_base(cfg_factory, monkeypatch):
    import datasets
    from shape_rl import train

    rows = dict(prompt=[[{'role': 'user', 'content': f'{i}+1?'}] for i in range(4)],
                answer=['1'] * 4, suite=['math'] * 4)
    monkeypatch.setattr('shape_rl.data.load_train', lambda _: datasets.Dataset.from_dict(rows))
    original = ShapeTrainer._generate_and_score_completions

    def prepared(self, inputs):
        result = original(self, inputs)
        result['paired_coefficient'] = torch.full_like(result['advantages'], .2)
        assert not result['advantages'].any()
        return result

    monkeypatch.setattr(ShapeTrainer, '_generate_and_score_completions', prepared)
    cfg = cfg_factory(overrides=['model=tiny', 'objective=noop', 'train.max_steps=1',
        'train.per_device_train_batch_size=4', 'train.gradient_accumulation_steps=1',
        'train.num_generations=2', 'train.bf16=false', 'train.gradient_checkpointing=false'])
    trainer = train.run(cfg)
    assert trainer.state.global_step == 1
    assert trainer._paired_logps is None
    assert any(item.get('loss', 0.) > 0 for item in trainer.state.log_history)


def test_physical_stop_only_selects_nested_fit(tmp_path):
    import json
    from shape_rl.paired_credit import PairedControl

    path = tmp_path / 'fit.json'
    path.write_text(json.dumps(dict(form='physical', beta_stop=.4, beta_hidden=.1,
                                   stop_only=dict(beta_stop=.7, beta_hidden=0.))))
    joint = PairedControl(path, None, None)
    stop = PairedControl(path, None, None, stop_only=True)
    assert joint.weights == [.4, .1] and joint.hidden
    assert stop.weights == [.7, 0.] and not stop.hidden
