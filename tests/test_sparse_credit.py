"""Sparse conditioning keeps known endpoints fixed and uses native seeded draws."""
import hashlib
import json
import sys
from types import SimpleNamespace

import numpy as np
import torch

from shape_rl.advantage import group_relative
from shape_rl.branches import point_seed
from shape_rl.credit_allocation import posterior, prior_at, uniform_counts
from shape_rl.hidden_credit import HiddenStep


def test_covariance_conditioning_and_uniform_budget():
    fit = dict(calibration=[0., 1.], eta=.5, rho=.8, cost_edges=[], cost_table=[2.])
    prior = prior_at(np.array([.5, .3, .7, 1.]), [-1, 0, 1, 2],
                     np.array([True, False, False, True]), fit)
    outcomes = np.zeros((4, 2))
    outcomes[1, 0] = 1.
    updated = posterior(prior, np.array([0, 1, 0, 0]), outcomes)
    expected = prior[0] + prior[1][:, 1] / (prior[1][1, 1] + prior[2][1]) * .7
    np.testing.assert_allclose(updated, expected)
    assert updated[0] == .5 and updated[-1] == 1.
    counts = uniform_counts([prior], 6., 2, seed=1)[0]
    assert counts.sum() == 3 and counts[0] == counts[-1] == 0
    assert (counts <= 2).all()


def test_hidden_hybrid_uses_actual_batch_and_preserves_native_sampling(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(SamplingParams=SimpleNamespace))
    checkpoint = tmp_path / 'reader.pt'
    checkpoint.write_bytes(b'fixture')
    calibration = tmp_path / 'prior.json'
    calibration.write_text(json.dumps(dict(
        checkpoint_sha256=hashlib.sha256(b'fixture').hexdigest(),
        prior=dict(calibration=[0., 1.], eta=.5, rho=.8, cost_edges=[], cost_table=[2.]),
        direct_k=8, reduction=8, max_count=8, budget_scale=.9)))
    requests = []

    def generate(prompts, sampling_params, use_tqdm):
        result = []
        for prompt, param in zip(prompts, sampling_params, strict=True):
            requests.append((prompt['prompt_token_ids'], param))
            draws = [SimpleNamespace(index=j, token_ids=[9 if j % 2 == 0 else 8], finish_reason='stop')
                     for j in range(param.n)]
            result.append(SimpleNamespace(outputs=draws[::-1]))
        return result

    generation = SimpleNamespace(mode='colocate', tensor_parallel_size=1, enable_sleep_mode=False,
                                 repetition_penalty=1., temperature=1., top_p=1., top_k=-1, min_p=0.,
                                 generation_kwargs={}, max_completion_length=16,
                                 llm=SimpleNamespace(generate=generate))
    rewards = torch.tensor([0., 1., 0., 0.])
    obs = dict(plain=group_relative(rewards, 2), completion_mask=torch.ones(4, 8),
               boxes=[(8, 8, None)] * 4, prompt_ids=torch.tensor([[3, 4]] * 4),
               prompt_mask=torch.ones(4, 2), completion_ids=torch.arange(8).expand(4, 8),
               completion_lengths=torch.full((4,), 8), try_weights=torch.ones(4),
               flop_model=SimpleNamespace(forward=lambda lengths: float(2 * lengths.sum())),
               generation=generation, first_box_grader=SimpleNamespace(
                   grade_ids=lambda rows, answers: [float(row[-1] == 9) for row in rows]),
               answers=['a'] * 4, prompt_keys=['p', 'p', 'flat', 'flat'], training_seed=0, step=0,
               output_dir=tmp_path, rank=0)
    estimator = HiddenStep(str(checkpoint), None, 1., boundary_rule='fixed', grid=2,
                           sparse_calibration=str(calibration))
    estimator.reader = SimpleNamespace(values=lambda prompt, response, positions:
                                      ({t:{2:.2, 4:.5, 6:.7}[t] for t in positions}, 8, 10.))
    result = estimator(rewards, 2, slice(0, 4), obs)
    assert result.shape == (4, 8) and torch.isfinite(result).all()
    assert estimator.metrics['sparse_batch_tries'] == 4
    assert estimator.metrics['sparse_eligible_tries'] == 2
    assert estimator.metrics['mc8_branch_draws'] == 48
    assert estimator.metrics['branch_draws'] == 5
    assert estimator.metrics['sparse_predicted_tokens'] <= estimator.metrics['sparse_budget_tokens']
    assert estimator.metrics['reader_flops'] == 52
    assert estimator.flops == 52 + 2 * (estimator.metrics['branch_prefix_tokens'] + estimator.metrics['branch_tokens'])
    records = json.loads(next((tmp_path / 'sparse_allocations').glob('*.json')).read_text())
    assert {r['prompt_id'] for r in records['rows']} == {'p'}
    by_seed = {param.seed:(tokens, param) for tokens, param in requests}
    for row in records['rows']:
        for t, count in zip(row['positions'], row['counts'], strict=True):
            if count:
                tokens, param = by_seed[point_seed(71, 0, 0, row['global_row'], t)]
                assert tokens == [3, 4] + list(range(t))
                assert param.n == count and param.max_tokens == 16 - t
