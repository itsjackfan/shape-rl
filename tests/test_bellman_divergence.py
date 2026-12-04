import json
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from shape_rl.bellman_divergence import BellmanDivergence
from shape_rl.data import ReaderExclusions, is_sampled_credit
from shape_rl.paired_credit import PairedControl


@pytest.fixture
def estimator(tmp_path):
    artifacts = {
        'fit': dict(form='physical', stop_only=dict(beta_stop=.5, beta_hidden=0),
                    live_reward_inverse_length=.1, live_inverse_length=.2),
        'scalar_model': dict(models={'512': dict(witness=[.5, .1], status=[.68]),
                                    '2048': dict(status=[.6798029556650251])}),
        'reader_plan': {}, 'bellman_fit': dict(fits=dict(status=dict(alpha=.32505119788551))),
    }
    paths = {}
    for key, value in artifacts.items():
        path = tmp_path / f'{key}.json'
        path.write_text(json.dumps(value))
        paths[key] = str(path)
    actor = BellmanDivergence(base_model=None, **paths)
    actor.artifacts = paths
    return actor


def test_bellman_route_and_frozen_fit_identity(estimator, tmp_path):
    cfg = OmegaConf.create(dict(objective=dict(estimator=dict(
        _target_='shape_rl.bellman_divergence.BellmanDivergence', **estimator.artifacts))))
    assert is_sampled_credit(cfg)
    reader = object.__new__(ReaderExclusions)
    reader.checkpoint_path, reader.record, reader.digest = tmp_path / 'x.pt', {'checkpoint_sha256': 'x'}, 'y'
    identity = reader.identity(cfg)
    assert identity['divergent_bellman_fit'] == estimator.artifacts['bellman_fit']
    assert len(identity['divergent_bellman_fit_sha256']) == 64


@pytest.mark.parametrize('status_only', [False, True])
def test_backup_changes_only_divergent_value(estimator, monkeypatch, status_only):
    estimator.status_only = status_only
    obs = dict(plain=torch.zeros(3), completion_ids=torch.ones(3, 2400, dtype=torch.long), step=0)
    physical = torch.tensor([.1, -.2, .3])

    def parent(self, rewards, G, local, obs):
        obs['paired_coefficient'] = physical.clone()
        obs['paired_replay'] = dict(delta=torch.tensor([2., 3., 4.]), rows=[
            dict(row=5, fork_ids=[2] * 2304, outcomes=[
                dict(absorbed=True, reward=1.), dict(absorbed=False, reward=None)])])
        return obs['plain']

    monkeypatch.setattr(PairedControl, 'forward', parent)
    monkeypatch.setattr(estimator, '_witnesses', lambda *a: (torch.zeros(3, 2), []))
    monkeypatch.setattr(estimator, '_queries', lambda *a: ([1], [], []))
    monkeypatch.setattr(estimator, '_margins', lambda queries: torch.tensor([[2., -1.]]))
    monkeypatch.setattr(estimator, '_costs', lambda *a: None)
    estimator.forward(torch.zeros(8), 4, slice(4, 7), obs)
    gap = estimator.alpha * (1 - estimator.live_status)
    gap += 0 if status_only else (1 - estimator.alpha) * .3
    expected = torch.zeros(3, 2)
    expected[1] = torch.tensor([1., -1.]) * 3 * gap / (2 * 512)
    torch.testing.assert_close(obs['paired_suffix_coefficients'], expected)
    torch.testing.assert_close(obs['paired_coefficient'], physical)
    assert obs['paired_suffix_lengths'].tolist() == [[0, 0], [768, 768], [0, 0]]


def test_status_needs_same_witness_eligibility_but_no_reader(estimator):
    estimator.status_only = True
    records = [dict(row=i, factual_ids=[1] * 2304, fork_ids=[2] * 2304) for i in range(4)]
    records[2]['fork_ids'] = [2] * 768
    obs = dict(paired_replay=dict(rows=records), first_box_grader=SimpleNamespace(
        stops={99}, boundaries=lambda rows: [(len(r), len(r), None) for r in rows]))
    metadata = torch.tensor([[900, 910], [1000, 1010], [800, 810], [1100, 1110]])
    rows, queries, _ = estimator._queries(torch.tensor([1., 0., 0., 0.]), 4, slice(0, 4), obs, metadata, [])
    assert rows == [1, 3] and queries == []
    assert estimator.witness_reader is None and estimator._margins(queries).shape == (0, 2)


@pytest.mark.parametrize('original_length,fork_finish,marker,cap,expected', [
    (3000, 'length', None, 16384, [False, False]),
    (2304, 'length', None, 16384, [True, False]),
    (3000, 'stop', None, 16384, [False, True]),
    (2304, 'length', None, 2304, [True, True]),
    (3000, 'length', 98, 16384, [True, True]),
    (3000, 'length', 99, 16384, [True, True]),
])
def test_at_cut_absorption_reuses_physical_grading(estimator, monkeypatch,
        original_length, fork_finish, marker, cap, expected):
    ids = [1] * original_length
    if marker is not None:
        ids[2303] = marker
    grader = SimpleNamespace(stops={99},
        boundaries=lambda rows: [(len(r), len(r), '1' if 98 in r else None) for r in rows],
        grade_ids=lambda rows, answers: [float(98 in r) for r in rows])
    obs = dict(plain=torch.zeros(2), generation=SimpleNamespace(generation_kwargs={}, max_completion_length=cap),
        completion_ids=torch.tensor([ids, ids]), completion_lengths=torch.full((2,), len(ids)),
        first_box_grader=grader, answers=['1', '1'], flop_model=SimpleNamespace(forward=lambda lengths: 0.))

    def draw(obs, first, points, counts, seed, horizon):
        assert horizon == 2048
        results = [(i, 256, [ids[:2304]], [0.], [SimpleNamespace(finish_reason=fork_finish)]) for i in range(2)]
        return [], cap, results, (2, 2, 4096, 512, .01), 0.

    monkeypatch.setattr('shape_rl.paired_credit._draw_prefixes', draw)
    PairedControl.forward(estimator, torch.zeros(2), 2, slice(0, 2), obs)
    outcomes = obs['paired_replay']['rows'][0]['outcomes']
    assert [item['absorbed'] for item in outcomes] == expected
    values = estimator._values(obs, [0], slice(0, 2), torch.zeros(1, 2))
    targets = [float(marker == 98) if absorbed else estimator.live_status for absorbed in expected]
    torch.testing.assert_close(values, (1 - estimator.alpha) * torch.full((1, 2), .5)
                               + estimator.alpha * torch.tensor([targets]))


def test_native_values_are_unclipped_and_keep_absorption_backup(estimator):
    estimator.native_model = 'head.npz'
    obs = dict(plain=torch.zeros(1), paired_replay=dict(rows=[dict(row=0, outcomes=[
        dict(absorbed=True, reward=1.), dict(absorbed=False, reward=None)])]))
    initial = torch.tensor([[1.4, -.3]], dtype=torch.float64)
    values = estimator._values(obs, [0], slice(0, 1), initial)
    expected = (1 - estimator.alpha) * initial + estimator.alpha * torch.tensor([[1., estimator.live_status]])
    torch.testing.assert_close(values, expected)
    torch.testing.assert_close(obs['paired_replay']['bellman']['initial_values'], initial)


def test_native_query_uses_only_raw_causal_tokens(estimator):
    estimator.native_model = 'head.npz'
    estimator.witness_reader = object()
    metadata = torch.tensor([[900, 910], [1000, 1010]])
    obs = dict(plain=torch.zeros(1), prompt_ids=torch.tensor([[0, 7, 8]]),
        prompt_mask=torch.tensor([[0, 1, 1]]), paired_replay=dict(rows=[
            dict(row=0, factual_ids=[1] * 2304, fork_ids=[2] * 2304)]),
        first_box_grader=SimpleNamespace(stops={99}, boundaries=lambda rows: [(0, 0, None) for _ in rows]))
    rows, queries, records = estimator._queries(torch.ones(2), 2, slice(0, 1), obs, metadata, [])
    assert rows == [0]
    assert queries == [[7, 8] + [1] * 768, [7, 8] + [2] * 768]
    assert [record['candidate_offset'] for record in records] == [2, 2]
