"""Test forecasts of a later hidden state from a prefix (a response cut at a token position) and the intervening text.

N windows, B batch rows, T tokens, L saved layer summaries, D hidden features, Z encoded features."""
import json

import numpy as np
import pandas as pd
import pytest
import torch
from torch import nn

from credit_studies.next_state import chunk_states
from credit_studies.next_state.encode import export
from credit_studies.next_state.train import Forecast, Forecasts, checking_errors, load_rows, train
from credit_studies.spr.cat_train import build


def test_shard_joins_response_tokens_and_both_states(tmp_path, monkeypatch):
    for folder in ('cache_plain', 'cache', 'bench', 'readout'):
        (tmp_path / folder).mkdir()
    plain = tmp_path / 'cache_plain'
    meta = pd.DataFrame({
        'prompt_id': ['a', 'a', 'b', 'c'], 'g': [1, 0, 0, 0], 'group': [1, 1, 2, 8],
        'source': 'math', 'T1': [1300, 1200, 1000, 1200], 'split': ['train', 'train', 'val', 'val'],
    })
    meta.to_parquet(plain / 'meta_0.parquet')
    index = pd.DataFrame({'try': [1, 0, 2, 1, 0, 2, 0, 3, 3, 1, 1, 0],
                          't': [768, 1024, 768, 256, 256, 256, 768, 256, 768, 0, 512, 512]})
    index.to_parquet(plain / 'index_0.parquet')
    saved_NLD = np.arange(len(index) * 4 * 2).reshape(-1, 4, 2).astype(np.float16)
    np.save(plain / 'states_0.npy', saved_NLD)
    written = meta.iloc[[3, 1, 0]][['prompt_id', 'g']].assign(t_written=[-1, -1, 1024])
    written.to_parquet(tmp_path / 'readout/written.parquet')
    pd.DataFrame({'prompt_id': ['dev']}).to_parquet(tmp_path / 'bench/bench_meta.parquet')
    pd.DataFrame({'prompt_id': ['dev'], 'group': [8]}).to_parquet(tmp_path / 'cache/pool.parquet')
    tokens = np.arange(1400)
    tries = {'a': (None, None, [tokens, tokens + 2000]), 'b': (None, None, [tokens + 4000])}

    class Layer(nn.Module):
        def __init__(self, factor):
            super().__init__()
            self.factor = factor

        def forward(self, ids_BTD):
            return ids_BTD * self.factor

    class Decoder(nn.Module):
        """Layer 16 returns the token IDs, layer 32 returns their negatives and the other layers return zeros."""
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.zeros(1))
            self.layers = nn.ModuleList(Layer({15: 1, 31: -1}.get(k, 0)) for k in range(32))

        def forward(self, input_ids, use_cache):
            expected_BT = np.stack([tokens + offset for offset in (0, 2000, 4000)])[:, 256:768]
            np.testing.assert_array_equal(input_ids.numpy(), expected_BT)
            assert not use_cache
            for layer in self.layers:
                layer(input_ids[..., None].expand(-1, -1, 2).float())

    monkeypatch.setattr(chunk_states, 'A_ROOT', tmp_path)
    monkeypatch.setattr(chunk_states, 'PLAIN', plain)
    monkeypatch.setattr(chunk_states, 'load_tries', lambda prompts, sources: tries)
    chunk_states.extract(Decoder(), 0, tmp_path)
    prefix, text, later, training = load_rows(tmp_path, [0], 'cpu', plain)
    np.testing.assert_array_equal(prefix, saved_NLD[[3, 4, 5], 1])
    np.testing.assert_array_equal(later, saved_NLD[[0, 6, 2], 1])
    np.testing.assert_array_equal(text, np.repeat(np.float16([767, 2767, 4767])[:, None], 2, axis=1))
    assert training.tolist() == [True, True, False]
    # The first token window runs from 256 through 767, so its mean is 511.5.
    with np.load(tmp_path / 'shard_0.npz') as saved:
        np.testing.assert_array_equal(saved['text_last_l32'][:, 0], np.float16([-767, -2767, -4767]))
        np.testing.assert_array_equal(saved['text_mean_l16'][:, 0], np.float16([511.5, 2511.5, 4511.5]))
        np.testing.assert_array_equal(saved['text_mean_l32'][:, 0], np.float16([-511.5, -2511.5, -4511.5]))


@pytest.mark.parametrize(('arm', 'ignored'), [('text_only', 'prefix'), ('zero_text', 'text')])
def test_forecast_and_gradients_ignore_excluded_input(arm, ignored):
    models = Forecasts(Forecast(D=3), torch.randn(3), torch.ones(3))
    prefix_BD, text_BD = torch.randn(2, 5, 3)
    model = models[arm]

    def forecast_and_gradient(prefix_BD, text_BD):
        prediction_BD = models(prefix_BD, text_BD)[arm]
        gradients = torch.autograd.grad(prediction_BD.square().mean(), model.parameters())
        return (prediction_BD, *gradients)

    expected = forecast_and_gradient(prefix_BD, text_BD)
    poison_BD = torch.full_like(prefix_BD, torch.nan)
    inputs = (poison_BD, text_BD) if ignored == 'prefix' else (prefix_BD, poison_BD)
    actual = forecast_and_gradient(*inputs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_value_loader_reproduces_prefix_features(tmp_path):
    width = 2560
    initial = Forecast(D=width)
    prefix_BD, text_BD = torch.randn(2, 3, width)
    mu_D, sd_D = torch.randn(width), torch.rand(width) + 0.1
    models = Forecasts(initial, mu_D, sd_D)

    def check_saved(name, model):
        model.save_encoder(tmp_path, name, initial)
        ck = torch.load(tmp_path / f'model_{name}.pt', weights_only=False)
        assert ck['layer'] == 16 and ck['random'] == (name == 'random') and ck['kind'] == 'spr'
        net = build(ck, width)
        net.load_state_dict(ck['state'])
        loaded_BZ = net.f(torch.tensor((prefix_BD.numpy() - ck['mu']) / ck['sd']))
        torch.testing.assert_close(loaded_BZ, model.encode(prefix_BD))

    joint = models(prefix_BD, torch.zeros_like(text_BD))
    torch.testing.assert_close(joint['text'], joint['zero_text'])
    check_saved('random', models['text'])

    predictions = models(prefix_BD, text_BD)
    sum(v.square().mean() for v in predictions.values()).backward()
    torch.optim.Adam(models.parameters()).step()
    # The two encoders start with identical weights. Only one receives the intervening text during training.
    assert not torch.equal(models['text'].encode(prefix_BD), models['zero_text'].encode(prefix_BD))
    for name in ('text', 'zero_text'):
        check_saved(name, models[name])


def test_forecast_and_references_score_the_same_rows():
    later_ND = torch.arange(514, dtype=torch.float32)[:, None] / 100
    prefix_ND = later_ND.square()
    text_ND = -prefix_ND
    checking_N = torch.arange(1, 514, 2)

    def copy_text(prefix_BD, text_BD):
        return {'text_only': text_BD}

    mean_D = later_ND[::2].mean(0)
    errors = checking_errors(copy_text, (prefix_ND, text_ND, later_ND), checking_N, mean_D)
    target_ND = later_ND[1::2]
    for name, prediction in [('text_only', text_ND[1::2]), ('current_state', prefix_ND[1::2]),
                             ('training_mean', mean_D)]:
        np.testing.assert_allclose(errors[f'{name}_check_mse'], (prediction - target_ND).square().mean(), rtol=1e-6)


@pytest.fixture(scope='module')
def fitted(tmp_path_factory):
    folder = tmp_path_factory.mktemp('fit')
    prefix_ND, text_ND, later_ND = torch.randn(3, 514, 3, generator=torch.Generator().manual_seed(5))
    train_N = torch.arange(514) % 2 == 0
    prefix_ND[train_N, 0] *= 4
    prefix_ND[~train_N, 1] += 30
    train((prefix_ND, text_ND, later_ND, train_N), folder)
    return folder, prefix_ND[train_N], later_ND[train_N].mean(0), later_ND[~train_N]


def test_log_counts_each_update_and_selects_each_encoder(fitted):
    folder, _, mean_D, held_ND = fitted
    records = [json.loads(line) for line in (folder / 'losses.jsonl').read_text().splitlines()]
    updates = [r for r in records if 'batch' in r]
    # Alternating 514 windows gives 257 training rows and 257 checking rows. Each training pass ends with one row.
    assert [r['rows'] for r in updates] == [256, 1] * 10
    checks = [r for r in records if 'current_state_check_mse' in r]
    assert [r['rows'] for r in checks] == [257] * 10
    for row in checks:
        np.testing.assert_allclose(row['training_mean_check_mse'], (held_ND - mean_D).square().mean(), rtol=1e-6)
    for name in ('text', 'zero_text', 'text_only'):
        assert all(np.isfinite(r[f'{name}_train_mse']) for r in updates)
        assert all(np.isfinite(r[f'{name}_check_mse']) for r in checks)
    for name in ('text', 'zero_text'):
        best = min(checks, key=lambda r: r[f'{name}_check_mse'])
        selected = next(r for r in records if r.get('encoder') == name)
        assert selected['selected_pass'] == best['pass']
        assert selected['selected_check_mse'] == best[f'{name}_check_mse']


def test_development_archives_align_points_and_use_training_statistics(fitted):
    folder, training_ND, _, _ = fitted
    saved = pd.DataFrame({'row': [-1, 3, 6, 5], 'trace_id': ['a', 'a', 'a', 'b'], 't': [0, 25, 30, 25]})
    states_NLD = np.random.default_rng(7).normal(size=(4, 4, 3)).astype(np.float16)
    points = saved.iloc[[3, 1, 2]]
    raw_ND = states_NLD[[3, 1, 2], 1].astype(np.float32)
    export(saved, states_NLD, points, folder)
    mu_D = training_ND.numpy().mean(0)
    sd_D = training_ND.numpy().std(0) + 1e-3
    net = Forecast(D=3)
    for name in ('text', 'zero_text', 'random', 'pca'):
        with np.load(folder / f'{name}.npz') as archive:
            np.testing.assert_array_equal(archive['keys'], points.trace_id)
            np.testing.assert_array_equal(archive['t'], points.t)
            states_NZ = archive['states']
        if name == 'pca':
            _, _, vt = np.linalg.svd(training_ND.numpy() - mu_D, full_matrices=False)
            np.testing.assert_allclose(abs(states_NZ), abs((raw_ND - mu_D) @ vt.T), rtol=1e-4, atol=1e-5)
        else:
            ck = torch.load(folder / f'model_{name}.pt', weights_only=False)
            net.load_state_dict(ck['state'])
            expected_NZ = net.f(torch.from_numpy((raw_ND - mu_D) / sd_D)).detach()
            np.testing.assert_allclose(states_NZ, expected_NZ, rtol=1e-4, atol=1e-6)
