"""Exact results of three training updates on a small synthetic reader, one case per training recipe in use.

The expected numbers in training_exact.json were produced by this code and are compared to the last bit: a change
here changes what the reader learns. They do not show that the numbers are right, only that they did not move.
"""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from credit.train import parse_args, run
from test_open_set import small_reader  # noqa: F401  (a fixture)

CASES = {
    'plain': [],
    'peer match': ['--peer-match'],
    'paired banks': ['--peer-match', '--paired-banks'],
    'paired banks, singleton pairs skipped': ['--peer-match', '--paired-banks', '--skip-singleton-pairs'],
    'unseen-answer slot': ['--unseen-match'],
}
UPDATE_FIELDS = ('update', 'on', 'points', 'tokens', 'grad_norm', 'mismatch_totals')
EXPECTED = Path(__file__).with_name('training_exact.json')


def exact(value):
    """Floats as hexadecimal strings, so that equality means equality of every bit."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return {str(key): exact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [exact(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value).hex()
    if isinstance(value, np.integer):
        return int(value)
    return value


def train(reader, folder, flags):
    data, encoder, tries, stats = reader
    data.problems[1] = SimpleNamespace(**(vars(data.problems[0]) | dict(split='checking')))
    init = dict(zip(('xmu', 'xsd', 'amu', 'asd'), [s.numpy() for s in stats]))
    init['params'] = [1., 0., 1., 0., -3.]
    torch.manual_seed(0)
    np.random.seed(0)
    run(parse_args(['train', 'cache', str(folder), '--spr-beta', '2', '--spr-boundary', 'one', '--eval-every', '1',
                    '--log-every', '1', '--max-updates', '3', '--tag', 'run', *flags]), encoder, data, tries, init)
    saved = torch.load(folder / 'run/checkpoint.pt', weights_only=False)
    log = saved['state']['log']
    return exact(dict(readout=saved['readout'], handle=saved['handle'],
                      updates=[{key: row[key] for key in UPDATE_FIELDS if key in row} for row in log['updates']],
                      checking=[row['checking'] for row in log['evals']]))


@pytest.mark.parametrize('name', CASES)
def test_training_run_is_unchanged(small_reader, tmp_path, name):  # noqa: F811
    assert train(small_reader, tmp_path, CASES[name]) == json.loads(EXPECTED.read_text())[name]
