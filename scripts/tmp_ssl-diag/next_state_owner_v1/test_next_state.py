"""Synthetic experiment checks. N: windows, B: batch rows, T: tokens, D: state width."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from torch import nn

import chunk_states
from encode import export
from train import Encoder, Forecaster, checking_errors, load_rows, train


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

    class Decoder(nn.Linear):
        def forward(self, input_ids, output_hidden_states, use_cache):
            expected_BT = np.stack([tokens + offset for offset in (0, 2000, 4000)])[:, 256:768]
            np.testing.assert_array_equal(input_ids.numpy(), expected_BT)
            assert output_hidden_states and not use_cache
            ids_BTD = input_ids[..., None].expand(-1, -1, 2)
            return SimpleNamespace(hidden_states=[ids_BTD * 0] * 16 + [ids_BTD])

    monkeypatch.setattr(chunk_states, 'A_ROOT', tmp_path)
    monkeypatch.setattr(chunk_states, 'PLAIN', plain)
    monkeypatch.setattr(chunk_states, 'load_tries', lambda prompts, sources: tries)
    chunk_states.extract(Decoder(1, 1), 0, tmp_path)
    prefix, text, later, training = load_rows(tmp_path, [0], 'cpu', plain)
    np.testing.assert_array_equal(prefix, saved_NLD[[3, 4, 5], 1])
    np.testing.assert_array_equal(later, saved_NLD[[0, 6, 2], 1])
    np.testing.assert_array_equal(text, np.repeat(np.float16([767, 2767, 4767])[:, None], 2, axis=1))
    assert training.tolist() == [True, True, False]


def test_zero_text_training_ignores_even_nonfinite_text():
    model = Forecaster(3, use_text=False)
    prefix_BD = torch.randn(5, 3)

    def outputs_and_gradients(text_BD):
        prediction_BD = model(prefix_BD, text_BD)
        gradients = torch.autograd.grad(prediction_BD.square().mean(), model.parameters())
        return (prediction_BD, *gradients)

    zero = outputs_and_gradients(torch.zeros_like(prefix_BD))
    poisoned = outputs_and_gradients(torch.full_like(prefix_BD, torch.nan))
    torch.testing.assert_close(poisoned, zero, rtol=0, atol=0)


def test_checking_references_and_forecast_use_identical_rows(tmp_path):
    later_ND = torch.arange(514, dtype=torch.float32)[:, None] / 100
    prefix_ND = later_ND.square()
    text_ND = -prefix_ND
    train_N = torch.arange(514) % 2 == 0
    train((prefix_ND, text_ND, later_ND, train_N), tmp_path)
    records = [json.loads(line) for line in (tmp_path / 'losses.jsonl').read_text().splitlines()]
    held = ~train_N

    def held_mse(prediction):
        return np.square(prediction - later_ND[held].numpy()).mean()

    current = held_mse(prefix_ND[held].numpy())
    mean = held_mse(2.56)  # even rows run from 0.00 through 5.12
    for name in ('text', 'zero_text'):
        checks = [r for r in records if f'{name}_check_mse' in r]
        assert len(checks) == 10
        for r in checks:
            assert r['rows'] == 257
            np.testing.assert_allclose([r['current_state_check_mse'], r['training_mean_check_mse']],
                                       [current, mean], rtol=1e-6)
        losses = [r for r in records if f'{name}_train_mse' in r]
        assert [r['rows'] for r in losses] == [256, 1] * 10
        best = min(checks, key=lambda r: r[f'{name}_check_mse'])
        selection = next(r for r in records if r.get('encoder') == name)
        assert selection['selected_pass'] == best['pass']
        assert selection['selected_check_mse'] == best[f'{name}_check_mse']

    class CopyText(nn.Module):
        def forward(self, prefix_BD, text_BD):
            return text_BD

    errors = checking_errors(CopyText(), (prefix_ND, text_ND, later_ND), torch.where(held)[0],
                             later_ND[train_N].mean(0))
    forecast = held_mse(text_ND[held].numpy())
    np.testing.assert_allclose(errors, [forecast, current, mean], rtol=1e-6)


def test_export_keeps_the_requested_point_order(tmp_path):
    saved = pd.DataFrame({'row': [-1, 3, 6, 5], 'trace_id': ['a', 'a', 'a', 'b'], 't': [0, 25, 30, 25]})
    states_NLD = np.arange(32, dtype=np.float16).reshape(4, 4, 2)
    points = saved.iloc[[3, 1, 2]]
    raw_ND = torch.from_numpy(states_NLD[[3, 1, 2], 1]).float()
    expected = {}
    for name in ('text', 'zero_text'):
        encoder = Encoder(2)
        torch.save(encoder.state_dict(), tmp_path / f'{name}_encoder.pt')
        expected[name] = encoder(raw_ND).detach().numpy()
    export(saved, states_NLD, points, tmp_path)
    np.testing.assert_array_equal(np.load(tmp_path / 'raw.npy'), raw_ND)
    for name, encoded_ND in expected.items():
        np.testing.assert_allclose(np.load(tmp_path / f'{name}.npy'), encoded_ND, rtol=1e-5)
