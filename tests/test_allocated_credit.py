import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shape_rl.allocated_credit import AllocatedControl, allocation_features, fixed_gate
from shape_rl.paired_credit import PairedControl


def frozen_gate(tmp_path, width=17, tie_probability=.5):
    physical = tmp_path/'physical.json'
    physical.write_text(json.dumps(dict(form='physical', live_reward_inverse_length=.03,
        live_inverse_length=.04, stop_only=dict(beta_stop=.49760235, beta_hidden=0.))))
    matrix = np.zeros((width, 2))
    matrix[0] = [1., 100.]
    model = tmp_path/'gate.npz'
    np.savez(model, geometry_mean=np.zeros(width), geometry_scale=np.ones(width), geometry_coef=matrix)
    deployment = tmp_path/'deployment.json'
    deployment.write_text(json.dumps(dict(beta=.49760235, priors=[.03, .04], base_model='frozen',
        representation='last64', model_path=str(model),
        arms=dict(geometry=dict(width=width, threshold=.01, tie_probability=tie_probability)))))
    return physical, deployment


def observation():
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(len(r), len(r), None) for r in rows],
                             grade_ids=lambda rows, answers: [0.]*len(rows))
    return dict(plain=torch.zeros(8), generation=SimpleNamespace(generation_kwargs={}, max_completion_length=16384),
        completion_ids=torch.ones(8, 3000, dtype=torch.long), completion_lengths=torch.full((8,), 3000),
        completion_mask=torch.ones(8, 3000), prompt_ids=torch.ones(8, 10, dtype=torch.long),
        prompt_mask=torch.ones(8, 10), first_box_grader=grader, answers=['0']*8, training_seed=1, step=0,
        flop_model=SimpleNamespace(forward=lambda lengths: 0.))


def test_allocation_features_do_not_read_focal_suffix_or_other_groups():
    generator = torch.Generator().manual_seed(9)
    tokens = torch.randint(1, 20, (16, 256), generator=generator)
    hidden = torch.randn(16, 2560, generator=generator)
    observations = torch.tensor([[i % 2, 500+i*300, 600+i*500] for i in range(16)], dtype=torch.float64)
    eligible = torch.ones(16, dtype=torch.bool)
    prompts = torch.full((16,), 100)
    expected = allocation_features(tokens, hidden, observations, eligible, prompts, 8, [.03, .04], 29)
    changed = observations.clone()
    changed[0] = torch.tensor([1., 16000., 16384.])
    changed[8:] = torch.tensor([1., 300., 310.])
    actual = allocation_features(tokens, hidden, changed, eligible, prompts, 8, [.03, .04], 29)
    np.testing.assert_array_equal(expected[0], actual[0])
    assert not np.array_equal(expected[1], actual[1])


def test_fixed_gate_is_partition_invariant_and_never_uses_batch_ranking():
    scores = np.array([.1, .2, .3, .2, .2, .2, .4, .2])
    whole = fixed_gate(scores, .2, .5, 37, 1, 3, 0)
    pieces = np.concatenate([fixed_gate(scores[:3], .2, .5, 37, 1, 3, 0),
                             fixed_gate(scores[3:], .2, .5, 37, 1, 3, 3)])
    np.testing.assert_array_equal(whole, pieces)
    assert not whole[0] and whole[2] and whole[6]
    changed = scores.copy()
    changed[0] = 1e6
    np.testing.assert_array_equal(whole[1:], fixed_gate(changed, .2, .5, 37, 1, 3, 0)[1:])


@pytest.mark.parametrize('probability', [0., .5, 1.])
def test_allocated_fork_keeps_exact_paid_coefficients_and_common_seeds(tmp_path, monkeypatch, probability):
    physical, deployment = frozen_gate(tmp_path, tie_probability=probability)
    ordinary = PairedControl(physical, None, 'actor', branch_seed=71, stop_only=True)
    allocated = AllocatedControl(deployment, 'geometry', physical, 'actor', branch_seed=71)
    calls = []

    def draw(obs, first, points, counts, seed, horizon):
        calls.append((points, seed))
        assert counts == [1]*len(points) and horizon == 2048
        rows = [(i, 256, [[1]*400], [0.], [SimpleNamespace(finish_reason='stop')]) for i, _ in points]
        return [], 16384, rows, (len(points), len(points), 144*len(points), 256*len(points), .01), 0.

    monkeypatch.setattr('shape_rl.paired_credit._draw_prefixes', draw)
    full, selected = observation(), observation()
    rewards = torch.tensor([0., 1., 0., 1., 0., 0., 0., 1.])
    ordinary(rewards, 8, slice(0, 8), full)
    result = allocated(rewards, 8, slice(0, 8), selected)
    paid = torch.tensor(selected['paired_replay']['allocation']['selected'])
    assert result is selected['plain']
    assert calls[0][1] == calls[1][1] == 71
    assert calls[1][0] == [(i, 256) for i in paid.nonzero().flatten().tolist()]
    torch.testing.assert_close(selected['paired_coefficient'], full['paired_coefficient']*paid, atol=0, rtol=0)


def test_empty_geometry_rank_verifies_kernels_and_enters_all_gathers(tmp_path, monkeypatch):
    from credit import kernels

    physical, deployment = frozen_gate(tmp_path, width=29)
    allocated = AllocatedControl(deployment, 'geometry', physical, 'actor')
    calls = []
    monkeypatch.setattr(kernels, 'setup', lambda: calls.append('setup'))
    monkeypatch.setattr(kernels, 'verify', lambda **kw: calls.append('verify'))
    obs = observation()
    gathered = []

    def gather(value):
        gathered.append(value)
        return value

    allocated.gather = gather
    paid = allocated.select_rows(torch.zeros(8), 8, slice(0, 8), obs, [False]*8)
    assert calls == ['setup', 'verify'] and len(gathered) == 5
    assert paid == [False]*8 and allocated.feature_reader is None
