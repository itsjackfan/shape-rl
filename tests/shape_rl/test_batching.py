"""Test how training assigns problems to workers, normalizes the loss and reconstructs batches after a restart."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from credit.estimator import Readout
from credit.train import _Checkpoint, _Order, parse_args


def _table(points, tokens=None):
    tokens = range(len(points)) if tokens is None else tokens
    problems = {p: SimpleNamespace(split='train', tokens=t, loss_points=n)
                for p, (t, n) in enumerate(zip(tokens, points, strict=True))}
    problems[-1] = SimpleNamespace(split='val', tokens=1000, loss_points=1000)
    return SimpleNamespace(problems=problems)


def _args(*flags):
    return parse_args(['train', 'cache', 'out', '--tag', 'twin', *flags])


def _schedule(order):
    return np.array([[order.problem(u, rank) for rank in range(order.world)]
                     for u in range(order.max_updates)])


def _checkpoint(path, args):
    empty_state = SimpleNamespace(state_dict=dict, load_state_dict=lambda _: None)
    return _Checkpoint(path, args, empty_state, Readout(), None, empty_state, 0)


def test_original_order_with_token_ties_and_short_group():
    data = _table(range(1, 11), [p // 2 for p in range(10)])
    args = _args('--seed', '3', '--max-updates', '6')
    assert _schedule(_Order(data, args, 4)).tolist() == [
        [8, 9, 8, 9], [4, 5, 6, 7], [0, 1, 2, 3],
        [0, 1, 3, 2], [5, 4, 6, 7], [9, 8, 9, 8],
    ]


@pytest.mark.parametrize('seed', [1, 3])
def test_mixed_updates_balance_points_and_shuffle_each_pass(seed):
    data = _table(range(1, 33))
    flags = ['--seed', str(seed), '--passes', '2']
    plain = _schedule(_Order(data, _args(*flags), 4))
    mixed = _schedule(_Order(data, _args(*flags, '--mixed-lengths'), 4))
    for pas, batches in enumerate(np.split(mixed, 2)):
        columns = np.random.default_rng(1000 * seed + pas).permutation(8)
        assert batches.tolist() == [[j, 15 - j, 16 + j, 31 - j] for j in columns]
    # Adjacent groups range from 1+2+3+4 to 29+30+31+32. Each mixed group sums to 66 points.
    assert np.ptp((plain + 1).sum(axis=1)) == 112
    assert np.ptp((mixed + 1).sum(axis=1)) == 0


def test_ties_and_repeated_occurrences_in_full_and_partial_passes():
    data = _table([p % 3 + 1 for p in range(10)], [p // 2 for p in range(10)])
    flags = ['--seed', '3', '--max-updates', '5']
    mixed = _schedule(_Order(data, _args(*flags, '--mixed-lengths'), 4))
    assert mixed.tolist() == [[9, 4, 7, 2], [6, 0, 8, 8], [9, 3, 1, 5],
                              [0, 1, 4, 5], [3, 6, 7, 2]]

    for largest in ([], ['--largest']):
        plain = _schedule(_Order(data, _args(*flags, *largest), 4))
        mixed = _schedule(_Order(data, _args(*flags, *largest, '--mixed-lengths'), 4))
        for segment in (slice(0, 3), slice(3, 5)):
            np.testing.assert_array_equal(np.sort(mixed[segment], axis=None), np.sort(plain[segment], axis=None))


def test_loss_divisor_uses_full_training_pool_with_train_fraction():
    counts = [1, 2, 5, 7, 8, 9, 11]
    data = _table(counts)
    flags = ['--train-fraction', '.5', '--fit-problems', '1', '--mixed-lengths', '--unseen-match']
    plain, one, zero, half = [_Order(data, _args(*flags, *power), 2) for power in
                              ([], ['--loss-power', '1'], ['--loss-power', '0'], ['--loss-power', '.5'])]
    for p in plain.train:
        assert plain.divisor(p) == one.divisor(p) == float(np.mean(counts))
        assert counts[p] / zero.divisor(p) == 1.
        assert counts[p] / half.divisor(p) == pytest.approx(np.sqrt(counts[p]) / np.mean(np.sqrt(counts)))


@pytest.mark.parametrize('extend', [[], ['--extend', '--max-updates', '20']])
def test_checkpoint_checks_optional_batch_arguments(tmp_path, extend):
    path = tmp_path / 'checkpoint.pt'
    _checkpoint(tmp_path, _args()).save(path.name)
    original = torch.load(path, weights_only=False)['args']
    assert 'mixed_lengths' not in original and 'loss_power' not in original
    _checkpoint(tmp_path, _args('--loss-power', '1', *extend)).resume('cpu')

    flags = ['--mixed-lengths', '--loss-power', '0']
    _checkpoint(tmp_path, _args(*flags)).save(path.name)
    saved = torch.load(path, weights_only=False)['args']
    assert saved['mixed_lengths'] is True and saved['loss_power'] == 0.
    _checkpoint(tmp_path, _args(*flags, *extend)).resume('cpu')
    with pytest.raises(ValueError, match='mixed_lengths'):
        _checkpoint(tmp_path, _args('--loss-power', '0', *extend)).resume('cpu')
    with pytest.raises(ValueError, match='loss_power'):
        _checkpoint(tmp_path, _args('--mixed-lengths', *extend)).resume('cpu')


@pytest.mark.parametrize('world', [3, 4])
def test_reconstruct_mixed_schedule_after_extension_and_resume(tmp_path, world):
    data = _table(range(1, 49))
    flags = ['--train-fraction', '.75', '--fit-problems', '2', '--unseen-match', '--loss-power', '.5']
    per_pass = 36 // world
    plain = _schedule(_Order(data, _args(*flags, '--max-updates', str(per_pass + 1)), world))
    consumed = plain[:0]
    for end in (3, 6, len(plain), len(plain)):
        start = len(consumed)
        args = _args(*flags, '--mixed-lengths', '--max-updates', str(end))
        args.extend = 0 < start < end
        order = _Order(data, args, world)
        checkpoint = _checkpoint(tmp_path, args)
        checkpoint.resume('cpu')

        batches = _schedule(order)
        np.testing.assert_array_equal(batches[:start], consumed)
        for segment in (slice(start, min(end, per_pass)), slice(max(start, per_pass), end)):
            np.testing.assert_array_equal(np.sort(batches[segment], axis=None), np.sort(plain[segment], axis=None))

        checkpoint.save('checkpoint.pt')
        consumed = batches
