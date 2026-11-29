"""Test adapted-reference training with an optional frozen cache and a checkpoint restart."""
from types import SimpleNamespace

import pytest
import torch
from credit.train import parse_args, run
from test_open_set import shifted_reader, small_reader


@pytest.fixture
def training_reader(shifted_reader):
    data, encoder, tries, stats, _ = shifted_reader
    data.problems[1] = SimpleNamespace(**(vars(data.problems[0]) | dict(split='checking')))
    init = dict(zip(('xmu', 'xsd', 'amu', 'asd'), [s.numpy() for s in stats]))
    init['params'] = [1., 0., 1., 0., -3.]
    return data, encoder, tries, init


def test_training_logs_resume_and_extend(training_reader, tmp_path):
    data, encoder, tries, init = training_reader
    base = ['train', 'cache', str(tmp_path), '--spr-beta', '2', '--spr-boundary', 'one']

    def train(tag, updates, *flags):
        args = parse_args(base + ['--tag', tag, '--max-updates', str(updates), *flags])
        run(args, encoder, data, tries, init)
        return torch.load(tmp_path / tag / 'checkpoint.pt', weights_only=False)

    full = train('full', 2)
    first = train('split', 1)
    restored = train('split', 2, '--extend')
    assert torch.equal(full['readout'], restored['readout'])
    assert restored['state']['log']['updates'][0] == first['state']['log']['updates'][0]
