import json
from types import SimpleNamespace

import numpy as np
import torch

from shape_rl.advantage import group_relative
from shape_rl.peer_step import PeerStep, pair_differences, peer_coefficients, rank_difference


def fitted(tmp_path, weight=.4):
    path = tmp_path/'peer.json'
    path.write_text(json.dumps(dict(base_model='unused', representation='last64',
        slopes=dict(nohidden=[], lexical=[.7], geometry=[.7, -.2]),
        shrinkage=dict(nohidden=weight, lexical=weight, geometry=weight))))
    return path


def observations(rewards, tokens, eligible):
    completion = torch.cat((tokens.clone(), torch.ones(len(tokens), 44, dtype=torch.long)), dim=1)
    completion[~eligible, 0] = 99
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(len(r), len(r), None) for r in rows])
    return dict(plain=group_relative(rewards, 8), completion_ids=completion,
        completion_lengths=torch.full((len(tokens),), 300), completion_mask=torch.ones_like(completion),
        prompt_ids=torch.ones(len(tokens), 10, dtype=torch.long), prompt_mask=torch.ones(len(tokens), 10),
        prompt_keys=[f'root-{i//8}' for i in range(len(tokens))],
        generation=SimpleNamespace(generation_kwargs={}, max_completion_length=16384),
        first_box_grader=grader, flop_model=SimpleNamespace(forward=lambda lengths: 0.), step=0)


def test_exact_rank_difference_preserves_constant_and_tied_rational_zero():
    first = np.array([0., 1., 2., 3., 4., 5.])
    second = np.array([2., 1., 0., 3., 5., 4.])
    assert rank_difference(first, second, np.ones(6)) == 0.
    assert rank_difference(first, second, np.zeros(6)) == 0.
    tied = np.array([1., 1., 3., 3., 5., 5.])
    assert rank_difference(tied, tied*7+3, [1, 0, 1, 0, 1, 0]) == 0.
    # Different rational weight vectors give the same binary-reward transfer.
    assert rank_difference(np.array([0., 0., 0., 0., 1.]), np.array([0., 0., 1., 2., 2.]),
                           [0, 1, 0, 1, 1]) == 0.
    assert rank_difference(first, second, [0, 1, 0, 1, 1, 0]) == -rank_difference(
        second, first, [0, 1, 0, 1, 1, 0])


def test_common_support_excludes_both_targets_and_is_antisymmetric():
    tokens = torch.tensor([[i+1]*128+[i%3+1]*128 for i in range(8)])
    hidden = torch.arange(8*7, dtype=torch.float32).view(8, 7).sin()
    reward = torch.tensor([0., 1., 0., 1., 1., 0., 1., 0.])
    eligible = torch.tensor([True]*7+[False])
    actual = pair_differences(tokens, hidden, reward, eligible, 8, (.7, -.2))
    torch.testing.assert_close(actual, -actual.T, rtol=0, atol=0)
    altered = reward.clone()
    altered[:2] = 1-reward[:2]
    changed = pair_differences(tokens, hidden, altered, eligible, 8, (.7, -.2))
    assert actual[0, 1] == changed[0, 1]
    altered = reward.clone()
    altered[7] = 1000
    torch.testing.assert_close(actual, pair_differences(tokens, hidden, altered, eligible, 8, (.7, -.2)),
                               rtol=0, atol=0)
    assert torch.count_nonzero(actual[7]) == torch.count_nonzero(actual[:, 7]) == 0


def test_pair_replacement_uses_vanilla_sample_std_and_leaves_suffix(tmp_path):
    rewards = torch.tensor([0., 1., 0., 1., 1., 0., 1., 0.])
    tokens = torch.ones(8, 256, dtype=torch.long)
    eligible = torch.ones(8, dtype=torch.bool)
    obs = observations(rewards, tokens, eligible)
    estimator = PeerStep(fitted(tmp_path, 1.), arm='nohidden')
    shaped = estimator(rewards, 8, slice(0, 8), obs)
    torch.testing.assert_close(shaped[:, :256], torch.zeros(8, 256), atol=1e-7, rtol=0)
    torch.testing.assert_close(shaped[:, 256:], obs['plain'][:, None].expand(8, 44), atol=0, rtol=0)
    assert estimator.reader is None and estimator.metrics['branch_draws'] == 0
    exact = rewards[:, None]-rewards[None, :]
    torch.testing.assert_close(peer_coefficients(rewards, eligible, exact, 8, 1.),
                               torch.zeros(8, dtype=torch.float64), atol=0, rtol=0)
    for constant in (0., 1.):
        reward = torch.full((8,), constant)
        difference = pair_differences(tokens, None, reward, eligible, 8, (.7,))
        assert torch.count_nonzero(difference) == 0
        assert torch.count_nonzero(peer_coefficients(reward, eligible, difference, 8, 1.)) == 0


def test_rank_slices_gather_remote_support_and_verify_empty_geometry_rank(tmp_path, monkeypatch):
    rewards = torch.tensor([0., 1., 0., 1., 1., 0., 1., 0.])
    tokens = torch.tensor([[i+1]*128+[i%3+1]*128 for i in range(8)])
    eligible = torch.tensor([False]*4+[True]*4)
    full = observations(rewards, tokens, eligible)
    monkeypatch.setattr('accelerate.utils.gather_object', lambda keys: full['prompt_keys'])
    verified = []
    monkeypatch.setattr('credit.kernels.verify', lambda **kwargs: verified.append(kwargs))
    for arm in ('lexical', 'geometry'):
        estimator = PeerStep(fitted(tmp_path), arm=arm)
        obs = {key: value[:4] if torch.is_tensor(value) else value for key, value in full.items()}
        obs['prompt_keys'] = full['prompt_keys'][:4]
        hidden = torch.zeros(8, 2560)
        gathered = [tokens, eligible]+([hidden] if arm == 'geometry' else [])+[torch.zeros(2, 3)]
        calls = []

        def gather(value):
            calls.append(value.shape)
            return gathered[len(calls)-1]

        estimator.gather = gather
        result = estimator(rewards, 8, slice(0, 4), obs)
        torch.testing.assert_close(result, full['plain'][:4, None].expand(4, 300), atol=0, rtol=0)
        assert len(calls) == (4 if arm == 'geometry' else 3)
        assert estimator.reader is None
    assert verified == [dict(forward_only=True)]
