"""N prefix rows, J tries, D features. Tensor oracles for the intermediate target."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn.functional as F

from credit import data
from credit.estimator import Pass, PassResult, Readout, future_log_weights, std_refs
from credit.evaluate import _values
from credit.train import _record, parse_args
from test_open_set import _checkpoint, shifted_reader, small_reader


def test_future_join_and_strict_cutoffs(tmp_path, monkeypatch):
    meta = pd.DataFrame(dict(prompt_id='p', g=range(6), cat=range(6), split='train',
                             y1=False, T1=[1024, 1024, 1024, 768, 1024, 1024]))
    cue, plain = tmp_path / 'cache_cue', tmp_path / 'cache_plain'
    for folder, tries in [(cue, meta), (plain, meta.iloc[::-1])]:
        folder.mkdir()
        tries.to_parquet(folder / 'meta_0.parquet', index=False)
        # Row order and local try numbers differ between the caches. Try 5 lacks its ordinary future.
        pairs = [(j, t) for j, row in enumerate(tries.itertuples()) for t in sorted({256, 768, row.T1})
                 if (folder, row.g, t) != (plain, 5, 768)]
        pd.DataFrame(pairs, columns=['try', 't']).to_parquet(folder / 'index_0.parquet')
        vectors = np.zeros((len(pairs), 4, 2), np.float16)
        vectors[:, 3] = [[tries.iloc[j].g, t] for j, t in pairs]
        np.save(folder / 'states_0.npy', vectors)
        (folder / 'done_0').touch()
    (tmp_path / 'readout').mkdir()
    meta.assign(t_written=[900, 900, 900, 900, 768, 900]).to_parquet(tmp_path / 'readout/written.parquet')
    monkeypatch.setattr(data, 'A_ROOT', tmp_path)
    pooled = data.pool(cue, 512)
    rows = pooled.problems[0].groups[256].rows_N
    selected, vectors = pooled.future.bank(rows[::-1])
    np.testing.assert_array_equal(selected, [3, 4, 5])
    np.testing.assert_array_equal(vectors, [[2, 768], [1, 768], [0, 768]])
    assert pooled.future.bank(rows[1:]) is None


def _log_weights(points, keys):
    rows = []
    for query in range(len(points)):
        peers = [j for j in range(len(points)) if j != query]
        direction = points[query] - points[peers].mean(0)
        centered = keys[peers] - keys[peers].mean(0)
        rows.append((F.cosine_similarity(direction[None], centered) / .2).log_softmax(0))
    return torch.stack(rows)


def _assert_legacy_forecast(ce, points, refs, rows, eligible, stats, plain):
    # The running reader's exact future-term operations on this eligible batch.
    label = future_log_weights(plain, plain).exp()
    logp = future_log_weights(points[rows] / stats[1], refs[eligible] / stats[3])
    legacy = -(label * logp).sum(1)
    assert torch.equal(ce, legacy)
    before = torch.autograd.grad(legacy.sum(), (points, refs))
    after = torch.autograd.grad(ce.sum(), (points, refs))
    assert all(torch.equal(a, b) for a, b in zip(before, after))


def test_window_mean_follows_try_and_position_across_shards(tmp_path):
    script = Path(__file__).parents[1] / 'scripts/tmp_ssl-diag/future_window_means.py'
    build = runpy.run_path(str(script))['build_means']
    source, plain, output = (tmp_path / name for name in ('cache', 'cache_plain', 'cache_plain_mean512_l32'))
    tries = [('p', 0), ('q', 0), ('p', 1)]
    source.mkdir()
    plain.mkdir()

    def shard(folder, number, identities, pairs):
        pd.DataFrame(identities, columns=['prompt_id', 'g']).to_parquet(folder / f'meta_{number}.parquet')
        pd.DataFrame(pairs, columns=['try', 't']).to_parquet(folder / f'index_{number}.parquet')
        (folder / f'done_{number}').touch()

    for number, ticks in [(2, range(8, -1, -1)), (1, range(17, 8, -1))]:
        pairs = [(i, 256 + 32 * k) for k in ticks for i in range(3) if (i, k) != (2, 3)]
        shard(source, number, tries, pairs)
        vectors = np.zeros((len(pairs), 4, 2), np.float16)
        vectors[:, 3] = [[(t - 256) // 32 + 20 * i, 12000] for i, t in pairs]
        np.save(source / f'states_{number}.npy', vectors)

    shard(plain, 8, tries[::-1], [(0, 768), (2, 768)])
    shard(plain, 4, tries[1:2], [(0, 768)])
    assert build(source, plain, output, layer=32, batch_size=3) == (3, 1)
    saved = np.load(output / 'states_8.npy')
    assert saved.dtype == np.float16
    np.testing.assert_array_equal(saved, [[np.nan, np.nan], [8.5, 12000]])
    np.testing.assert_array_equal(np.load(output / 'states_4.npy'), [[28.5, 12000]])

    meta = pd.DataFrame(tries, columns=['prompt_id', 'g'])
    index = pd.DataFrame({'try': [0, 2], 't': 256})
    valid, labels = data._future_shard(plain, '8', meta, index, 512, 'mean512')
    assert valid.all()
    np.testing.assert_array_equal(labels, saved[::-1])
    unchanged = (output / 'states_8.npy').stat()
    (output / 'states_4.npy').unlink()
    assert build(source, plain, output) == (1, 0)
    assert (output / 'states_8.npy').stat().st_mtime_ns == unchanged.st_mtime_ns
    np.testing.assert_array_equal(np.load(output / 'states_4.npy'), [[28.5, 12000]])


@pytest.mark.parametrize('option,choice', [('--future-label', 'mean512'), ('--future-keys', 'ordinary'),
                                           ('--future-keys', 'none')])
def test_future_choices_require_horizon_and_match_on_resume(tmp_path, option, choice):
    with pytest.raises(SystemExit):
        parse_args(['train', 'cache', 'out', option, choice])
    horizon = ['--future-horizon', '512']
    readout = Readout()
    checkpoint = _checkpoint(tmp_path, readout, *horizon)
    checkpoint.save('checkpoint.pt')
    path = tmp_path / 'checkpoint.pt'
    legacy = torch.load(path, weights_only=False)
    assert (legacy['args'].pop('future_label'), legacy['args'].pop('future_keys')) == ('single', 'answer')
    torch.save(legacy, path)
    checkpoint.resume('cpu')
    changed = _checkpoint(tmp_path, readout, *horizon, option, choice)
    with pytest.raises(ValueError, match=option[2:].replace('-', '_')):
        changed.resume('cpu')
    changed.save('checkpoint.pt')
    changed.resume('cpu')
    with pytest.raises(ValueError, match=option[2:].replace('-', '_')):
        checkpoint.resume('cpu')


@pytest.mark.parametrize('key_choice', ['answer', 'ordinary', 'none'])
def test_future_replaces_only_eligible_hard_labels(key_choice):
    points = torch.tensor([[1., 2.], [5., 1.], [3., 4.], [0., 1.]], requires_grad=True)
    refs = torch.tensor([[1., 3.], [0., 1.], [5., 1.], [2., 2.]], requires_grad=True)
    plain = torch.tensor([[5., 0.], [1., 4.], [1., 0.]])
    owners = torch.tensor([2, 1, 3, 0])
    rows = np.array([0, 2, 3])
    eligible = owners[rows]
    mask = torch.ones(4, dtype=torch.bool)
    stats = [torch.zeros(2), torch.tensor([1., 2.]), torch.zeros(2), torch.tensor([2., 1.])]
    cats, ro = torch.tensor([0, 0, 1, 0]), Readout()
    off = torch.tensor([[3., 1.], [2., 0.], [0., 3.], [4., 1.]])

    def cue(items, adapter, grad=False):
        return torch.stack([off[i] for i, _ in items]) if adapter == 'off' else points

    encoder = SimpleNamespace(has_stream=False, cue=cue)
    options = {} if key_choice == 'answer' else {'future_keys': key_choice}
    ps = Pass(None, encoder, None, 'adapted', *stats, beta=2., boundary='one', **options)
    ps._try_ids = list(range(4))
    handles = dict(enumerate(range(4)))
    later = torch.tensor([.7, 0., .3])
    history = {i: [(768, later, True)] for i in handles if i != owners[0].item()}
    result = PassResult()
    bank = (rows, plain.numpy())
    args = (handles, refs, owners.tolist(), owners, mask, 256, cats, ro)
    divisor = torch.tensor(7., requires_grad=True)
    ps._position(*args, True, divisor, history, result, future_bank=bank)

    label = _log_weights(plain, plain).exp()
    keys = refs[eligible] / stats[3] if key_choice == 'answer' else plain
    soft = -(label * _log_weights(points[rows] / stats[1], keys)).sum(1)
    sc, cnt, tgt, u, _ = ro.terms(points, owners, mask, 256, std_refs(refs, *stats[2:]), cats, *stats[:2])
    logp = ro.logits(sc, cnt, u).log_softmax(-1)
    # Row 1 keeps its answer. Row 0 has no later forecast. Rows 1 through 3 keep both forecast units.
    forecast = -(later * logp[1:].masked_fill(later == 0, 0.)).sum()
    numerator = -logp[1, tgt[1]] + 2 * forecast
    if key_choice != 'none':
        numerator = numerator + soft.sum()
    expected = numerator / 7.
    # d(L/d)/dd = -L/d² exposes the scalar actually sent to backward, including any detached term.
    torch.testing.assert_close(-divisor.grad * 7., expected)
    params = (points, refs, ro.coefficients())
    for param, grad in zip(params, torch.autograd.grad(expected, params)):
        torch.testing.assert_close(param.grad, grad)
    record = _record(result, 0., 0., 1, 0., 'cpu', 1, False)
    assert record['future_rows'] == 3
    if key_choice == 'none':
        assert record['future']['on'] == pytest.approx(soft.mean().item())
    else:
        assert 'future' not in record

    checked = PassResult()
    ps._position(*args, False, 7., {}, checked, future_bank=bank)
    off_ce = -(label * _log_weights(off[eligible] / stats[1], keys)).sum()
    expected_sums = dict(future_n=3, future_on=soft.sum().item(), future_off=off_ce.item(),
                         future_uniform=3 * np.log(2), future_entropy=-(label * label.log()).sum().item())
    assert checked.sums == pytest.approx(expected_sums)
    if key_choice == 'answer':
        current = ps._future_term(bank, points, owners, std_refs(refs, *stats[2:]), handles, 256, PassResult(), True)
        _assert_legacy_forecast(current, points, refs, rows, eligible, stats, plain)
    else:
        perturbed = PassResult()
        ps._position(handles, refs.flip(0) * 3., *args[2:], False, 7., {}, perturbed, future_bank=bank)
        assert perturbed.sums == checked.sums


@pytest.mark.parametrize('key_choice', ['answer', 'none'])
def test_empty_bank_reproduces_option_off_batch(shifted_reader, key_choice):
    fixture, encoder, tries, stats, delta = shifted_reader
    reader = Pass(fixture, encoder, tries, 'adapted', *stats, beta=2., boundary='one', future_keys=key_choice)
    ro = Readout()

    def batch():
        passed = reader.run(0, ro, grad=True, norm=4.)
        log = _record(passed, 0., 0., 1, 0., 'cpu', 1, False)
        del log['sec']
        return log, [x[2] for x in passed.records], delta.grad.clone(), ro.coefficients().grad.clone()

    baseline, losses, cue_grad, ro_grad = batch()
    assert 'future_rows' not in baseline
    ro.zero_grad()
    delta.grad = None
    fixture.future = data.FutureStates(np.zeros(8, bool), None)
    log, new_losses, new_cue_grad, new_ro_grad = batch()
    if key_choice == 'none':
        assert log.pop('future') == {'on': None}
    assert log.pop('future_rows') == 0 and log == baseline
    assert new_losses == losses and torch.equal(new_cue_grad, cue_grad) and torch.equal(new_ro_grad, ro_grad)


def test_old_set_score_excludes_own_future():
    points = pd.DataFrame(dict(prompt_id='p', g=[0, 1, 2, 0], t=[256, 256, 256, 768],
                               trace_id=['p-0', 'p-1', 'p-2', 'p-0']))
    meta = points.iloc[:3].assign(cat=[0, 1, 2], y1=[1., 1., 0.])
    cues = np.array([[3., 1.], [1., 1.], [0., 2.], [7., 9.]], np.float32)
    refs = cues[:3].copy()
    q = torch.tensor([1., 0., 1., 0., -3.])
    readout = dict(xmu=0., xsd=1., amu=0., asd=1., params=q.numpy(), comparator=q.numpy(), unm_grade=.3)
    states = dict(keys=points.trace_id, ts=points.t, akeys_p=meta.prompt_id, akeys_g=meta.g,
                  on=cues, off=cues, aon=refs, aoff=refs)

    def score():
        return _values(points, meta, states, readout, dict(readout=q, args={'future_horizon': 512}), 'old')['on'][0]

    before = score()
    cues[3] = [-91., 12.]
    refs[0] = [-7., 53.]
    meta.loc[0, 'y1'] = 0.
    assert np.isfinite(before)
    assert score() == before
