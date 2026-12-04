from types import SimpleNamespace

import torch
from trl import GRPOTrainer
from trl.trainer.utils import shuffle_sequence_dict

from shape_rl.paired_credit import PairedControl, prefix_loss
from shape_rl.paired_suffix import PairedSuffix, suffix_loss
from shape_rl.trainer import ShapeTrainer


def test_suffix_gradient_mask_swap_and_shuffle():
    logps = torch.randn(3, 2308, requires_grad=True)
    lengths = torch.tensor([270, 2304, 0])
    coefficient = torch.tensor([.2, -.3, 0.])
    loss = suffix_loss(logps, lengths, coefficient, 4)
    grad = torch.autograd.grad(loss, logps, retain_graph=True)[0]
    assert not grad[:, :256].any() and not grad[:, 2304:].any()
    assert not grad[0, 270:].any() and not grad[2].any()
    torch.testing.assert_close(grad[0, 256:270], torch.full((14,), -.2 / 12))
    swapped = suffix_loss(logps, lengths, -coefficient, 4)
    torch.testing.assert_close(loss + swapped, torch.zeros_like(loss))
    shuffled = shuffle_sequence_dict(dict(logps=logps, lengths=lengths, coefficient=coefficient))
    torch.testing.assert_close(suffix_loss(**dict(logps_NT=shuffled['logps'],
        lengths_N=shuffled['lengths'], coefficient_N=shuffled['coefficient']), accumulation=4), loss)


def test_suffix_loss_reuses_factual_pass_and_ignores_importance_weight(monkeypatch):
    trainer = object.__new__(ShapeTrainer)
    trainer.model = SimpleNamespace(training=True)
    trainer.current_gradient_accumulation_steps = 2
    factual = torch.randn(2, 400, requires_grad=True)
    fork = torch.randn(2, 300, requires_grad=True)
    calls = []

    def score(model, ids, mask, width):
        calls.append(width)
        assert ids.shape == (2, 303)
        return fork, None, None

    def base(self, model, inputs):
        self._paired_logps = factual
        return factual.sum() * 0

    monkeypatch.setattr(trainer, '_get_per_token_logps_and_entropies', score)
    monkeypatch.setattr(GRPOTrainer, '_compute_loss', base)
    lengths = torch.tensor([[270, 300], [280, 290]])
    coefficients = torch.tensor([[-.1, .2], [.3, -.4]])
    inputs = dict(prompt_ids=torch.ones(2, 3, dtype=torch.long), prompt_mask=torch.ones(2, 3),
        completion_mask=torch.ones(2, 400), paired_coefficient=torch.tensor([.4, .6]),
        paired_suffix_ids=torch.ones(2, 330, dtype=torch.long),
        paired_suffix_mask=torch.arange(330)[None, :] < lengths[:, 1, None],
        paired_suffix_lengths=lengths, paired_suffix_coefficients=coefficients,
        importance_sampling_ratio=torch.zeros(2, 1))
    actual = trainer._compute_loss(None, inputs)
    expected = (prefix_loss(factual, inputs['paired_coefficient'], inputs['completion_mask'], 2)
        + suffix_loss(factual, lengths[:, 0], coefficients[:, 0], 2)
        + suffix_loss(fork, lengths[:, 1], coefficients[:, 1], 2))
    torch.testing.assert_close(actual, expected)
    for actual_grad, expected_grad in zip(torch.autograd.grad(actual, (factual, fork), retain_graph=True),
                                          torch.autograd.grad(expected, (factual, fork)), strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    assert calls == [300]


def test_suffix_batch_uses_same_physical_values_and_actual_tokens(monkeypatch):
    estimator = object.__new__(PairedSuffix)
    torch.nn.Module.__init__(estimator)
    estimator.weights = [.4976023489564942, 0.]
    estimator.flops = 0.
    obs = dict(plain=torch.zeros(3), completion_ids=torch.ones(3, 2400, dtype=torch.long),
        prompt_mask=torch.ones(3, 8), flop_model=SimpleNamespace(forward=lambda x: float(x.sum())))
    factual = torch.tensor([[.2, 0.], [.4, 0.], [0., 0.]])
    fork = torch.tensor([[.3, 0.], [.1, 0.], [0., 0.]])
    records = [dict(row=3, factual_ids=[1] * 2304, fork_ids=[2] * 300,
                   outcomes=[dict(length=290), dict(length=301)]),
               dict(row=4, factual_ids=[1] * 2304, fork_ids=[2] * 2304,
                   outcomes=[dict(length=2304), dict(length=500)])]

    def prepare(self, rewards, G, local, obs):
        obs['paired_replay'] = dict(rows=records, factual=factual, fork=fork, delta=torch.ones(3))
        obs['paired_coefficient'] = torch.tensor([.1, -.2, 0.])
        return obs['plain']

    monkeypatch.setattr(PairedControl, 'forward', prepare)
    estimator.forward(torch.zeros(6), 3, slice(3, 6), obs)
    assert obs['paired_suffix_lengths'].tolist() == [[290, 300], [2304, 500], [0, 0]]
    assert obs['paired_suffix_mask'].sum(1).tolist() == [300, 500, 1]
    expected = estimator.weights[0] * torch.stack((-factual[:, 0], fork[:, 0]), dim=1) / 256
    torch.testing.assert_close(obs['paired_suffix_coefficients'], expected)
    torch.testing.assert_close(obs['paired_coefficient'], torch.tensor([.1, -.2, 0.]))
