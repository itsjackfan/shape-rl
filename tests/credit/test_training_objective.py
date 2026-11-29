"""Check distributed problem assignment and the objective reported by training."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from credit.train import _Order, _paired_summary, parse_args, run
from test_open_set import small_reader


def test_incomplete_update_draws_distinct_problems_from_the_pass():
    problems = {i: SimpleNamespace(split='train', tokens=i, loss_points=1) for i in range(9)}
    args = parse_args(['cache', 'out'])
    order = _Order(SimpleNamespace(problems=problems), args, world=4)
    complete_groups = {frozenset(range(4)), frozenset(range(4, 8))}
    fills = set()
    for pass_index in range(8):
        groups = [
            [order.problem(pass_index * 3 + update, rank) for rank in range(4)]
            for update in range(3)
        ]
        assert all(len(set(group)) == 4 for group in groups)
        assert complete_groups <= {frozenset(group) for group in groups}
        last = next(group for group in groups if 8 in group)
        fills.add(tuple(last))
    assert len(fills) > 1
    with pytest.raises(ValueError, match='problems'):
        _Order(SimpleNamespace(problems=problems), args, world=10)


@pytest.mark.parametrize('keys', [None, 'ordinary', 'answer', 'none'])
@pytest.mark.parametrize('late_scored', [True, False])
def test_update_reports_each_contribution_to_optimized_loss(small_reader, tmp_path, keys, late_scored):
    data, encoder, tries, stats = small_reader
    data.problems[0].groups[256].loss_N[:] = True
    data.problems[0].groups[512].loss_N[-1] = late_scored
    points = 4 + int(late_scored)
    data.problems[0].loss_points = points
    data.problems[1] = SimpleNamespace(**(vars(data.problems[0]) | {'split': 'checking'}))
    early = {256: data.problems[0].groups[256]}
    data.problems[2] = SimpleNamespace(**(vars(data.problems[0]) | {'groups': early, 'loss_points': 3}))
    encoder.cue = lambda items, adapter, grad=False: torch.zeros(len(items), 2, requires_grad=grad)
    if keys:
        data.future = SimpleNamespace(bank=lambda rows:
            (np.arange(3), np.eye(3, 2)) if len(rows) == 3 else None)
    initial = dict(zip(('xmu', 'xsd', 'amu', 'asd'), [s.numpy() for s in stats]))
    initial['params'] = [0.] * 5
    flags = ['cache', str(tmp_path), '--max-updates', '2', '--readout-lr', '0']
    if keys:
        flags += ['--later-state', keys]
    state = run(parse_args(flags), encoder, data, tries, initial)
    record = next(row for row in state['log']['updates'] if row['points'] == points)
    objective = record['objective']
    hard_sum = (points - 3) * math.log(3) if keys else math.log(2) + (points - 1) * math.log(3)
    hard_rows = points - 3 if keys else points
    later_rows = 3 if keys in ('ordinary', 'answer') else 0
    later_sum = later_rows * math.log(2)
    assert record['points'] == points
    assert record['on'] == pytest.approx((math.log(2) + (points - 1) * math.log(3)) / points)
    total = hard_sum + 4 * math.log(3) + later_sum
    assert objective['per_scored_point'] == pytest.approx(total / points)
    assert objective['total_per_point'] == objective['per_scored_point']
    assert objective['differentiated'] == pytest.approx(total / np.mean([points, 3]))
    assert objective['hard_answer'] == pytest.approx({'mean': hard_sum / hard_rows, 'rows': hard_rows})
    assert objective['self_prediction'] == pytest.approx({'mean': 2 * math.log(3), 'rows': 2})
    assert objective['later_state']['rows'] == later_rows
    if later_rows:
        assert objective['later_state']['mean'] == pytest.approx(math.log(2))
    else:
        assert objective['later_state']['mean'] is None


def test_training_interval_omits_draws_without_selected_points():
    records = [(0, 0, 0, 3., 0.), (1, 1, 1, 1., 0.)]
    summary, _ = _paired_summary(records, {0: 1., 1: 1.}, {}, None)
    assert summary['<=256']['ci95'] == [2., 2.]
