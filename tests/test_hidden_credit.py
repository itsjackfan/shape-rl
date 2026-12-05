"""The hidden reader preserves the sampled TD rule and skips flat groups."""
from types import SimpleNamespace

import pytest
import torch

from shape_rl.advantage import group_relative
from shape_rl.hidden_credit import FrozenPrefixReader, HiddenStep
from shape_rl.predictive_adapter import PredictiveValueAdapter
from shape_rl.sampled_credit import td_coefficients


def test_frozen_prefix_reader_normalizes_causal_features(monkeypatch):
    class Decoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity() for _ in range(20)])
            self.norm = torch.nn.RMSNorm(2, eps=1e-5)
            self.norm.weight.data.copy_(torch.tensor([2., 3.]))

        def forward(self, input_ids, use_cache):
            assert input_ids.tolist() == [[3, 4, 5, 6]] and not use_cache
            hidden = torch.stack((input_ids.float(), input_ids.float() + 1), dim=-1)
            for layer in self.layers:
                hidden = layer(hidden)
            return hidden

    reader = FrozenPrefixReader.__new__(FrozenPrefixReader)
    reader.decoder = Decoder()
    reader.device = 'cpu'
    reader.adapter = PredictiveValueAdapter(2, hidden=4, dropout=0.)
    features = []

    def predict(context, mask, endpoint):
        features.append((context.clone(), mask.clone(), endpoint.clone()))
        return torch.tensor([.25])

    monkeypatch.setattr(reader.adapter, 'predict', predict)
    values, tokens, flops = reader.values([3, 4], [5, 6, 99], [0, 2])
    assert values == {0: .25, 2: .25} and tokens == 4 and flops > 0
    assert not reader.decoder.layers[19]._forward_hooks
    raw = torch.tensor([[3., 4.], [4., 5.], [5., 6.], [6., 7.]])
    normalized = raw * torch.rsqrt(raw.square().mean(-1, keepdim=True) + 1e-5)
    normalized *= torch.tensor([2., 3.])
    root_context, root_mask, root_endpoint = features[0]
    assert not root_mask.any() and not root_context.any()
    torch.testing.assert_close(root_endpoint[0], normalized[1].half())
    context, mask, endpoint = features[1]
    assert mask.tolist() == [[False] * 15 + [True]]
    assert not context[:, :-1].any()
    torch.testing.assert_close(context[0, -1], normalized[2:4].mean(0).half())
    torch.testing.assert_close(endpoint[0], normalized[3].half())


@pytest.mark.parametrize('grid', [2, 16])
def test_group_root_control_matches_terminal_position_formula(grid):
    rewards = torch.tensor([0., 1., 1., 1.])
    plain = group_relative(rewards, 2)
    mask = torch.tensor([[1., 0., 1., 1., 1., 0., 1., 1.],
                         [1., 1., 0., 1., 1., 1., 0., 0.],
                         [1.] * 8, [1.] * 8])
    boxes = [(6, 8, 'answer'), (5, 6, 'answer'), (8, 8, None), (8, 8, None)]
    obs = dict(plain=plain, completion_mask=mask, boxes=boxes,
               try_weights=torch.ones(4), sample_positions=[])
    estimator = HiddenStep('unused', None, 1., boundary_rule='fixed', grid=grid,
                           group_root_only=True, preserve_response_mean=True)
    actual = estimator(rewards, 2, slice(0, 4), obs)
    final = torch.zeros_like(mask)
    final[0, 4 if grid == 2 else 0:8] = 1
    final[1, 4 if grid == 2 else 0:6] = 1
    fraction = (final * mask).sum(1) / mask.sum(1)
    expected = plain[:, None] * (1 + final - fraction[:, None]) * mask
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(1) / mask.sum(1), plain)
    assert torch.count_nonzero(actual[mask == 0]) == 0
    assert torch.count_nonzero(actual[2:]) == 0
    assert obs['sample_positions'] == ([[2, 4], [2, 4], [], []] if grid == 2 else [[], [], [], []])
    assert estimator.reader is None and estimator.correction is None
    assert estimator.flops == estimator.metrics['reader_prefill_tokens'] == 0
    assert estimator.metrics['reader_flops'] == estimator.metrics['adapter_flops'] == 0


def test_group_root_control_rejects_paid_calibration():
    with pytest.raises(ValueError, match='Group-root control'):
        HiddenStep('unused', None, 1., group_root_only=True, sparse_calibration='unused')


def test_hidden_credit_reuses_td_and_charges_one_prefix_pass():
    class Reader:
        def values(self, prompt, response, positions):
            assert prompt == [3, 4] and response == list(range(8))
            assert list(positions) == [2, 4, 6]
            return {2: .2, 4: .5, 6: .7}, 8, 10.

    estimator = HiddenStep('unused', 'unused', 1., boundary_rule='fixed', grid=2)
    estimator.reader = Reader()
    rewards = torch.tensor([0., 1., 0., 0.])
    plain = group_relative(rewards, 2)
    mask = torch.ones(4, 8)
    boxes = [(8, 8, None)] * 4
    obs = dict(plain=plain, completion_mask=mask, boxes=boxes,
               prompt_ids=torch.tensor([[0, 3, 4]] * 4),
               prompt_mask=torch.tensor([[0, 1, 1]] * 4),
               completion_ids=torch.arange(8).expand(4, 8),
               try_weights=torch.ones(4), sample_positions=[],
               flop_model=SimpleNamespace(forward=lambda lengths: float(lengths.sum() * 2)))
    actual = estimator(rewards, 2, slice(0, 4), obs)
    std = torch.tensor([2**-.5, 2**-.5, 0., 0.])
    expected, _ = td_coefficients(plain, std, mask, boxes,
                                  [{2: .2, 4: .5, 6: .7}] * 2 + [{}, {}],
                                  rewards, torch.tensor([.5, .5, 0., 0.]), 1.)
    torch.testing.assert_close(actual, expected)
    assert obs['sample_positions'] == [[2, 4, 6], [2, 4, 6], [], []]
    assert estimator.metrics['reader_prefill_tokens'] == 16
    assert estimator.flops == 52

    mask[0, -1] = 0
    original = estimator(rewards, 2, slice(0, 4), obs)
    estimator.preserve_response_mean = True
    centered = estimator(rewards, 2, slice(0, 4), obs)
    torch.testing.assert_close(centered.sum(1) / mask.sum(1), plain)
    torch.testing.assert_close(centered[:, 1:7].diff(), original[:, 1:7].diff())
    assert centered[0, -1] == 0
    estimator.token_normalize_residual = True
    normalized = estimator(rewards, 2, slice(0, 4), obs)
    lengths = mask.sum(1)
    plain_tokens = plain[:, None] * mask
    torch.testing.assert_close(normalized.sum(1) / lengths, plain)
    torch.testing.assert_close((normalized - plain_tokens) / lengths[:, None],
                               (centered - plain_tokens) / lengths.mean())


def test_first_cut_vote_excludes_focal_and_aligns_global_groups():
    estimator = HiddenStep('unused', None, 1., sparse_calibration='unused', first_cut_prior='reader')
    positions = [[], [], [512], [256], [512], [512], [], []]
    zero = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0, 0, 0])

    def gather(local_zero):
        torch.testing.assert_close(local_zero, zero[2:10])
        return zero

    estimator.gather = gather
    obs = dict(plain=torch.ones(8), completion_lengths=torch.tensor([800] * 4 + [256, 800, 800, 800]),
               boxes=[(800, 800, None)] * 5 + [(256, 280, 'answer')] + [(800, 800, None)] * 2)
    selected, others = estimator._first_cut_rows(
        obs, positions, torch.tensor([True] * 7 + [False]), 8, slice(2, 10))
    assert others == [3, 3, 4, 4, 4, 4, 4, 4]
    assert selected == [False, False, True, False, False, False, True, False]
    estimator.gather = lambda value: value
    selected, _ = estimator._first_cut_rows(
        dict(plain=torch.ones(1), completion_lengths=torch.tensor([800]), boxes=[(800, 800, None)]),
        [[]], torch.tensor([True]), 1, slice(0, 1))
    assert selected == [False]


def test_first_cut_preserves_sparse_plan_and_uses_matched_native_draw(monkeypatch, tmp_path):
    import hashlib
    import json
    import sys

    from shape_rl.branches import point_seed
    from shape_rl.credit_allocation import calibrated

    monkeypatch.setitem(sys.modules, 'vllm', SimpleNamespace(SamplingParams=SimpleNamespace))
    checkpoint = tmp_path / 'reader.pt'
    checkpoint.write_bytes(b'fixture')
    calibration = tmp_path / 'prior.json'
    calibration.write_text(json.dumps(dict(
        checkpoint_sha256=hashlib.sha256(b'fixture').hexdigest(),
        prior=dict(calibration=[.2, .8], eta=.25, rho=.8, cost_edges=[], cost_table=[2.]),
        direct_k=8, reduction=8, max_count=8, budget_scale=.9)))
    lengths = torch.tensor([300] * 5 + [800] * 3)
    rewards = torch.tensor([0., 1., 0., 1., 0., 1., 0., 1.])
    mask = (torch.arange(800)[None, :] < lengths[:, None]).float()
    boxes = [(int(n), int(n), None) for n in lengths]
    requests, reads, results, evidence, metrics = {}, {}, {}, {}, {}

    for mode in (None, 'reader', 'group'):
        directory = tmp_path / str(mode)
        directory.mkdir()
        requests[mode], reads[mode] = [], []

        def generate(prompts, sampling_params, use_tqdm):
            outputs = []
            for prompt, params in zip(prompts, sampling_params, strict=True):
                requests[mode].append((prompt['prompt_token_ids'], vars(params)))
                outputs.append(SimpleNamespace(outputs=[SimpleNamespace(
                    index=j, token_ids=[9], finish_reason='stop') for j in range(params.n)]))
            return outputs

        def read(prompt, response, positions):
            reads[mode].append(list(positions))
            return {t: .2 if t == 256 else .7 for t in positions}, len(prompt) + max(positions), 10.

        generation = SimpleNamespace(mode='colocate', tensor_parallel_size=1, enable_sleep_mode=False,
                                     repetition_penalty=1., temperature=1., top_p=1., top_k=-1, min_p=0.,
                                     generation_kwargs={}, max_completion_length=1024,
                                     llm=SimpleNamespace(generate=generate))
        obs = dict(plain=group_relative(rewards, 8), completion_mask=mask, boxes=boxes,
                   prompt_ids=torch.tensor([[3, 4]] * 8), prompt_mask=torch.ones(8, 2),
                   completion_ids=torch.arange(800).expand(8, 800), completion_lengths=lengths,
                   try_weights=torch.ones(8), sample_positions=[],
                   flop_model=SimpleNamespace(forward=lambda n: float(2 * n.sum())),
                   generation=generation, first_box_grader=SimpleNamespace(
                       grade_ids=lambda rows, answers: [float(row[-1] == 9) for row in rows]),
                   answers=['a'] * 8, prompt_keys=['p'] * 8, training_seed=0, step=0,
                   output_dir=directory, rank=0)
        estimator = HiddenStep(str(checkpoint), None, 1., boundary_rule='fixed', grid=512,
                               sparse_calibration=str(calibration), first_cut_prior=mode)
        estimator.reader = SimpleNamespace(values=read)
        results[mode] = estimator(rewards, 8, slice(0, 8), obs)
        metrics[mode] = estimator.metrics
        evidence[mode] = json.loads(next((directory / 'sparse_allocations').glob('*.json')).read_text())
        if mode is None:
            assert not (directory / 'first_cut_allocations').exists()
            continue
        early = json.loads(next((directory / 'first_cut_allocations').glob('*.json')).read_text())
        assert len(early['rows']) == 8 and early['eta'] == .25
        center = float(calibrated(.2, [.2, .8])) if mode == 'reader' else .5
        value = .75 * center + .25
        for row in early['rows']:
            assert row['prior'] == center and row['posterior'] == value
            assert row['outcome'] == 1. and row['root'] == .5
            assert row['other_zero_cut_siblings'] == (4 if row['local_row'] < 5 else 5)
            assert row['seed'] == point_seed('71/first-cut-256', 0, 0, row['global_row'], 256)
        values = [{256: value} for _ in range(8)]
        for row in evidence[mode]['rows']:
            values[row['global_row']].update(zip(row['positions'], row['posterior'], strict=True))
        expected, _ = td_coefficients(obs['plain'], rewards.std().expand(8), mask, boxes, values,
                                      rewards, torch.full((8,), .5), 1.)
        torch.testing.assert_close(results[mode], expected)
        assert estimator.metrics['first_cut_draws'] == 8
        assert estimator.metrics['branch_tokens'] == len(requests[mode])
        assert estimator.flops == estimator.metrics['reader_flops'] + estimator.metrics['branch_flops']

    assert reads[None] == [[512]] * 3
    assert reads['reader'] == reads['group'] == [[256]] * 5 + [[256, 512]] * 3
    assert requests['reader'] == requests['group']
    for mode in ('reader', 'group'):
        assert evidence[mode]['rows'] == evidence[None]['rows']
        assert evidence[mode]['metrics']['sparse_budget_tokens'] == evidence[None]['metrics']['sparse_budget_tokens']
        assert requests[mode][:len(requests[None])] == requests[None]
        assert len(requests[mode]) == len(requests[None]) + 8
        for _, params in requests[mode][len(requests[None]):]:
            assert params['n'] == 1 and params['max_tokens'] == 768
        assert metrics[mode]['branch_draws'] == metrics[None]['branch_draws'] + 8
        assert metrics[mode]['branch_tokens'] == metrics[None]['branch_tokens'] + 8
        assert metrics[mode]['paid_prediction_brier'] == metrics[None]['paid_prediction_brier']
