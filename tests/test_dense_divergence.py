import json
import random
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from shape_rl.branches import point_seed
from shape_rl.data import ReaderExclusions, is_sampled_credit
from shape_rl.dense_divergence import DenseDivergence
from shape_rl.paired_credit import PairedControl
from shape_rl.paired_suffix import suffix_loss


@pytest.fixture
def actor(tmp_path):
    path = tmp_path / 'physical.json'
    path.write_text(json.dumps(dict(form='physical', stop_only=dict(beta_stop=.5, beta_hidden=0),
        live_reward_inverse_length=.1, live_inverse_length=.2)))
    return DenseDivergence(path, None)


@pytest.fixture
def native_obs(monkeypatch):
    calls = []

    def generate(requests, sampling_params, use_tqdm):
        calls.append((requests, sampling_params))
        torch.rand(3)
        random.random()
        np.random.rand()
        results = []
        for request in requests:
            successes = 3 if request['prompt_token_ids'][-1] == 1 else 6
            draws = [SimpleNamespace(index=i, token_ids=[7 if i < successes else 8] * (i + 1),
                                     finish_reason='stop') for i in reversed(range(8))]
            results.append(SimpleNamespace(outputs=draws))
        return results

    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(SamplingParams=lambda **kw: SimpleNamespace(**kw)))
    generation = SimpleNamespace(mode='colocate', tensor_parallel_size=1, enable_sleep_mode=False,
        repetition_penalty=1., temperature=1., top_p=1., top_k=-1, min_p=0.,
        generation_kwargs=dict(max_tokens=16384, stop_token_ids=[99]), max_completion_length=16384,
        llm=SimpleNamespace(generate=generate))
    grader = SimpleNamespace(stops={99},
        boundaries=lambda rows: [(len(row), len(row), None) for row in rows],
        grade_ids=lambda rows, answers: [float(row[-1] == 7) for row in rows])
    records = [dict(row=4 + i, factual_ids=[1] * 2304, fork_ids=[2] * 2304) for i in range(2)]
    obs = dict(plain=torch.zeros(2), completion_ids=torch.ones(2, 3000, dtype=torch.long),
        completion_lengths=torch.full((2,), 3000), prompt_ids=torch.tensor([[0, 7, 8], [0, 7, 9]]),
        prompt_mask=torch.tensor([[0, 1, 1], [0, 1, 1]]), answers=['1', '1'],
        generation=generation, first_box_grader=grader, training_seed=0, step=0,
        flop_model=SimpleNamespace(forward=lambda lengths: float(2 * lengths.sum())),
        paired_replay=dict(rows=records))
    return obs, calls


@pytest.mark.parametrize('eligible', [True, False])
def test_native_dense_values_cost_rng_and_full_batch_gradient(actor, native_obs, monkeypatch, eligible):
    obs, calls = native_obs
    records = obs['paired_replay']['rows']
    physical = torch.tensor([.1, -.2])

    def parent(self, rewards, G, local, obs):
        self.flops = 123.
        self.metrics = dict(reader_seconds=0., reader_prefill_tokens=0., reader_flops=0.)
        obs['paired_coefficient'] = physical.clone()
        obs['paired_replay'] = dict(rows=records, delta=torch.tensor([3., 4.]))
        return obs['plain']

    monkeypatch.setattr(PairedControl, 'forward', parent)
    monkeypatch.setattr(actor, '_witnesses', lambda *args: (torch.ones(8, 2, dtype=torch.long), []))
    rewards = torch.zeros(8)
    rewards[5] = float(eligible)
    python_state, numpy_state = random.getstate(), np.random.get_state()
    torch_state = torch.random.get_rng_state()
    actor.forward(rewards, 4, slice(4, 6), obs)
    assert random.getstate() == python_state
    np.testing.assert_array_equal(np.random.get_state()[1], numpy_state[1])
    assert np.random.get_state()[2:] == numpy_state[2:]
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    torch.testing.assert_close(obs['paired_coefficient'], physical)

    expected = torch.zeros(2, 2)
    if eligible:
        expected[0] = torch.tensor([1., -1.]) * 3 * (3 / 8 - 6 / 8) / (2 * 512)
        requests, params = calls[0]
        assert requests == [{'prompt_token_ids': [7, 8] + [side] * 768} for side in (1, 2)]
        assert all(p.n == 8 and p.max_tokens == 15616 and p.stop_token_ids == [99] for p in params)
        assert [p.seed for p in params] == [point_seed(811, 0, 0, row, 768) for row in (8, 9)]
        assert obs['paired_replay']['dense']['rows'][0]['scores'] == [1.] * 3 + [0.] * 5
        assert actor.metrics['dense_draws'] == 16 and actor.metrics['dense_tokens'] == 72
        assert actor.metrics['dense_prefix_tokens'] == 16 * 770
        assert actor.metrics['dense_flops'] == 2 * (16 * 770 + 72)
    else:
        assert calls == [] and actor.metrics['dense_draws'] == 0
        assert actor.metrics['dense_flops'] == 0
    assert actor.metrics['divergent_queries'] == actor.metrics['divergent_reader_flops'] == 0
    torch.testing.assert_close(obs['paired_suffix_coefficients'], expected)
    assert obs['paired_suffix_lengths'].tolist() == ([[768, 768], [0, 0]] if eligible else [[0, 0], [0, 0]])

    factual = torch.randn(2, 800, requires_grad=True)
    fork = torch.randn(2, 800, requires_grad=True)
    lengths, coefficients = obs['paired_suffix_lengths'], obs['paired_suffix_coefficients']
    loss = (suffix_loss(factual, lengths[:, 0], coefficients[:, 0], 2)
            + suffix_loss(fork, lengths[:, 1], coefficients[:, 1], 2))
    gradients = torch.autograd.grad(loss, (factual, fork))
    for side, gradient in enumerate(gradients):
        expected_gradient = torch.zeros_like(gradient)
        expected_gradient[:, 256:768] = -expected[:, side, None] / 4
        torch.testing.assert_close(gradient, expected_gradient)
    torch.testing.assert_close(gradients[0], -gradients[1])


def test_dense_global_row_namespace_separates_ranks_sides_and_physical_draws(actor, native_obs):
    obs, calls = native_obs
    actor._values(obs, [0], slice(4, 6), torch.empty(0, 2))
    obs['paired_replay']['rows'] = [dict(row=6, factual_ids=[1] * 2304, fork_ids=[2] * 2304)]
    actor._values(obs, [0], slice(6, 8), torch.empty(0, 2))
    seeds = [param.seed for _, params in calls for param in params]
    assert seeds == [point_seed(811, 0, 0, row, 768) for row in (8, 9, 12, 13)]
    assert len({seed + draw for seed in seeds for draw in range(8)}) == 32
    assert point_seed(71, 0, 0, 4, 256) not in seeds


def test_empty_rank_still_joins_dense_cost_collective(actor, native_obs):
    obs, calls = native_obs
    remote = torch.tensor([[2., 16., 50., 60., 1., 220.]], dtype=torch.float64)
    actor.gather = lambda local: torch.cat((local, remote))
    values = actor._values(obs, [], slice(4, 6), torch.empty(0, 2))
    assert values.shape == (0, 2) and calls == []
    assert actor.flops == 0 and actor.metrics['dense_draws'] == 16
    assert actor.metrics['dense_decode_seconds'] == 1.


def test_dense_route_records_physical_fit_without_reader_artifacts(actor, tmp_path):
    cfg = OmegaConf.create(dict(objective=dict(estimator=dict(
        _target_='shape_rl.dense_divergence.DenseDivergence', fit=str(tmp_path / 'physical.json')))))
    assert is_sampled_credit(cfg)
    reader = object.__new__(ReaderExclusions)
    reader.checkpoint_path, reader.record, reader.digest = tmp_path / 'x.pt', {'checkpoint_sha256': 'x'}, 'y'
    identity = reader.identity(cfg)
    assert len(identity['dense_divergence_fit_sha256']) == 64
    assert actor.witness_reader is None
