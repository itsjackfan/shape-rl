from types import SimpleNamespace

import pytest
import torch

from shape_rl.paired_credit import PairedControl
from shape_rl.witness_divergence import WitnessDivergence, live_at, select_witness


def test_divergent_actor_uses_sampled_exclusions_and_records_frozen_inputs(tmp_path):
    from omegaconf import OmegaConf
    from shape_rl.data import ReaderExclusions, is_sampled_credit

    artifacts = {}
    for key in ('fit', 'scalar_model', 'reader_plan'):
        path = tmp_path / f'{key}.json'
        path.write_text('{}')
        artifacts[key] = str(path)
    cfg = OmegaConf.create(dict(objective=dict(estimator=dict(
        _target_='shape_rl.witness_divergence.WitnessDivergence', checkpoint=None, **artifacts))))
    assert is_sampled_credit(cfg)
    reader = object.__new__(ReaderExclusions)
    reader.checkpoint_path, reader.record, reader.digest = tmp_path / 'excluded.pt', {'checkpoint_sha256': 'x'}, 'y'
    identity = reader.identity(cfg)
    for key, path in artifacts.items():
        assert identity[f'divergent_{key}'] == path
        assert len(identity[f'divergent_{key}_sha256']) == 64


def test_common_witness_and_live_action_support():
    rewards = [1., 1., 0., 1., 0., 0., 0., 0.]
    lengths = [200, 300, 20, 300, 50, 50, 50, 50]
    assert select_witness(0, rewards, lengths, 8) == 1
    assert select_witness(1, rewards, lengths, 8) == 0
    assert select_witness(0, [1.] + [0.] * 7, lengths, 8) is None
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(0, 0, '1' if 98 in row else None) for row in rows])
    assert live_at([1] * 769, grader)
    assert not live_at([1] * 768, grader)
    assert not live_at([1] * 767 + [99, 1], grader)
    assert not live_at([1] * 767 + [98, 1], grader)


@pytest.mark.parametrize('mode', ['gold', 'witness'])
def test_both_queries_share_nonfocal_witness_and_gold_has_identical_support(monkeypatch, mode):
    estimator = object.__new__(WitnessDivergence)
    torch.nn.Module.__init__(estimator)
    estimator.mode = mode
    estimator.witness_reader = SimpleNamespace(tokenizer=None)
    captured = []

    def query(tokenizer, prompt, prefix, gold, tokens, prebox):
        captured.append((prefix, tokens, prebox))
        return prefix, 0

    monkeypatch.setattr('shape_rl.witness_divergence.make_query', query)
    metadata = torch.tensor([[900, 910], [1000, 1010], [800, 810], [1100, 1110]])
    rewards = torch.tensor([1., 1., 0., 0.])
    obs = dict(paired_replay=dict(rows=[dict(row=0, factual_ids=[1] * 2304, fork_ids=[2] * 2304)]),
        first_box_grader=SimpleNamespace(stops={99}, boundaries=lambda rows: [(0, 0, None) for row in rows]),
        prompt_ids=torch.tensor([[7, 8]]), prompt_mask=torch.ones(1, 2), answers=['1'])
    witnesses = [[10], [11], [], []]
    rows, queries, records = estimator._queries(rewards, 4, slice(0, 1), obs, metadata, witnesses)
    assert rows == [0] and len(queries) == 2
    assert [record['witness'] for record in records] == [1, 1]
    assert captured == [([1] * 768, [11] if mode == 'witness' else None, 1000),
                        ([2] * 768, [11] if mode == 'witness' else None, 1000)]


@pytest.mark.parametrize('mode', ['gold', 'witness'])
def test_divergent_coefficients_keep_prefix_and_same_pair_support(monkeypatch, mode):
    estimator = object.__new__(WitnessDivergence)
    torch.nn.Module.__init__(estimator)
    estimator.mode = mode
    estimator.calibration = [.5, .1]
    estimator.witness_reader = SimpleNamespace(margins=lambda queries: torch.tensor([2., -1.]))
    monkeypatch.setattr(estimator, '_margins', lambda queries: torch.tensor([[2., -1.]]))
    obs = dict(plain=torch.zeros(3), completion_ids=torch.ones(3, 2400, dtype=torch.long), step=0)
    physical = torch.tensor([.1, -.2, .3])

    def parent(self, rewards, G, local, obs):
        obs['paired_coefficient'] = physical.clone()
        obs['paired_replay'] = dict(delta=torch.tensor([2., 3., 4.]),
            rows=[dict(row=1, fork_ids=[2] * 2304)])
        return obs['plain']

    monkeypatch.setattr(PairedControl, 'forward', parent)
    monkeypatch.setattr(estimator, '_witnesses', lambda *a: (torch.zeros(3, 2), []))
    monkeypatch.setattr(estimator, '_queries', lambda *a: ([1], [[1], [2]], []))
    monkeypatch.setattr(estimator, '_costs', lambda *a: None)
    estimator.forward(torch.zeros(3), 3, slice(0, 3), obs)
    expected = torch.zeros(3, 2)
    expected[1] = torch.tensor([1., -1.]) * (3 * .3 / (2 * 512))
    torch.testing.assert_close(obs['paired_suffix_coefficients'], expected)
    torch.testing.assert_close(obs['paired_coefficient'], physical)
    assert obs['paired_suffix_lengths'].tolist() == [[0, 0], [768, 768], [0, 0]]
    assert obs['paired_suffix_mask'].sum(1).tolist() == [1, 768, 1]
