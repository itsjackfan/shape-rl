"""Test how training penalizes hidden-state shifts relative to the model without the adapter.
The penalty uses states at prefixes, responses cut at a token position, and at answer endpoints.

N cached states, D features."""
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from credit.estimator import Pass, Readout
from credit.train import _record, parse_args, run
from test_open_set import shifted_reader, small_reader


@pytest.mark.parametrize('paired', [False, True])
def test_penalty_record_matches_backward_divisor(shifted_reader, paired):
    data, encoder, tries, stats, _ = shifted_reader
    ps = Pass(data, encoder, tries, 'adapted', *stats, beta=2., shift_penalty=.5)
    result = ps.run(0, Readout([0., 0., 1., 0., -3.]), grad=True, norm=8.,
                    bank_rng=np.random.default_rng(3) if paired else None)
    record = _record(result, 0., 0., 1, time.time(), 'cpu', 1, False)
    # The mean standardized shifts have mean squares 2.5 and 0 at the two prefix positions, and 0.3125 at the answers.
    assert record['shift_prefix_penalty'] == pytest.approx(.15625)
    assert record['shift_reference_penalty'] == pytest.approx(.0390625)
    assert record['shift_penalty'] == pytest.approx(.1953125)
    assert record['shift_prefix_rms'] == pytest.approx(np.sqrt(.625))
    assert record['shift_reference_rms'] == pytest.approx(np.sqrt(.3125))
    assert not result.shift_totals.requires_grad


@pytest.mark.parametrize('empty', [True, False])
def test_rank_averaged_penalty_and_pooled_rms(shifted_reader, monkeypatch, empty):
    data, encoder, tries, stats, _ = shifted_reader
    if empty:
        data.problems[0].groups = {}
        data.problems[0].loss_points = 0
    result = Pass(data, encoder, tries, 'adapted', *stats, shift_penalty=.5).run(
        0, Readout(), grad=True, norm=8.)
    def reduce(value, op=None):
        if value.ndim == 2:
            value += value.new_tensor([[.15625, 4., -4., 2.], [.0390625, 3., .75, -2.25]])
        elif op is None:
            value[2] += 4  # The simulated second process contributes four forecast points.

    monkeypatch.setattr('credit.train.dist.all_reduce', reduce)
    record = _record(result, 0., 0., 1, time.time(), 'cpu', 2, False)
    assert record['shift_penalty'] == pytest.approx(.09765625 if empty else .1953125)
    assert record['shift_prefix_rms'] == pytest.approx(np.sqrt(.625) if empty else 0.)
    assert record['shift_reference_rms'] == 0.


def test_opposite_position_shifts_cancel_in_pooled_rms(shifted_reader):
    data, encoder, tries, stats, delta = shifted_reader
    with torch.no_grad():
        delta[3:5] = torch.tensor([[-4., 2.], [-4., 2.]])
    result = Pass(data, encoder, tries, 'adapted', *stats, shift_penalty=.5).run(
        0, Readout(), grad=True, norm=8.)
    record = _record(result, 0., 0., 1, time.time(), 'cpu', 1, False)
    assert record['shift_prefix_rms'] == 0.
    assert record['shift_prefix_penalty'] == pytest.approx(.3125)


def test_zero_penalty_does_not_read_frozen_cache(shifted_reader):
    data, encoder, tries, stats, delta = shifted_reader
    ps = Pass(data, encoder, tries, 'adapted', *stats, beta=2.)
    ro = Readout()
    monitored = ps.run(0, ro, grad=True, norm=4.)
    assert monitored.shift_totals is None
    gradients = [delta.grad.clone(), ro.coefficients().grad.clone()]
    delta.grad.zero_()
    ro.zero_grad()
    del data.states_ND
    plain = ps.run(0, ro, grad=True, norm=4.)
    assert monitored.records == plain.records
    assert torch.equal(delta.grad, gradients[0])
    assert torch.equal(ro.coefficients().grad, gradients[1])


@pytest.fixture
def training_reader(shifted_reader):
    data, encoder, tries, stats, _ = shifted_reader
    data.problems[1] = SimpleNamespace(**(vars(data.problems[0]) | dict(split='checking')))
    init = dict(zip(('xmu', 'xsd', 'amu', 'asd'), [s.numpy() for s in stats]))
    init['params'] = [1., 0., 1., 0., -3.]
    return data, encoder, tries, init


@pytest.mark.parametrize('penalty', [0., .5])
def test_shift_logs_resume_and_extend(training_reader, tmp_path, penalty):
    data, encoder, tries, init = training_reader
    base = ['train', 'cache', str(tmp_path), '--spr-beta', '2', '--spr-boundary', 'one',
            '--shift-penalty', str(penalty)]

    def train(tag, updates, *flags):
        args = parse_args(base + ['--tag', tag, '--max-updates', str(updates), *flags])
        run(args, encoder, data, tries, init)
        return torch.load(tmp_path / tag / 'checkpoint.pt', weights_only=False)

    full = train('full', 2)
    first = train('split', 1)
    restored = train('split', 2, '--extend')
    assert torch.equal(full['readout'], restored['readout'])
    assert restored['state']['log']['updates'][0] == first['state']['log']['updates'][0]
    for record in restored['state']['log']['updates']:
        assert ('shift_penalty' in record) == bool(penalty)
