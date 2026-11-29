import numpy as np
import pandas as pd
import torch

from peer_absence_test import cell_summary, paired_difference, read_scores


def synthetic_scores(queries):
    """Each problem has one matched pair. The two remaining tries centre it at zero."""
    problems = np.repeat(['a', 'b'], 4)
    tries = np.tile(np.arange(4), 2)
    points = pd.DataFrame({'prompt_id': problems, 'g': tries, 'trace_id': np.arange(8),
                           't': 256, 'first': np.tile([512, 512, 256, 256], 2)})
    # The absent try comes second in problem a and first in problem b.
    meta = points[['prompt_id', 'g']].assign(cat=[0, 1, 0, 2, 1, 0, 0, 2])
    x_ND = np.zeros((8, 2), np.float32)
    x_ND[[0, 1, 4, 5]] = queries
    states = {'keys': points.trace_id.to_numpy(), 'ts': points.t.to_numpy(),
              'akeys_p': problems, 'akeys_g': tries, 'on': x_ND,
              'aon': np.tile([[0, 0], [0, 0], [1, 0], [-1, 0]], (2, 1))}
    return read_scores(points, meta, states, 'on', (torch.ones(2), torch.ones(2)))


def test_higher_mismatch_for_absent_answer_wins():
    scores = synthetic_scores([[1, 0], [0, 1], [0, 1], [1, 0]])
    assert cell_summary(scores)['<=256'] == {'right': 1., 'ci95': [1., 1.], 'problems': 2, 'pairs': 2}


def test_constant_mismatch_splits_credit():
    scores = synthetic_scores([[1, 0]] * 4)
    assert cell_summary(scores)['<=256']['right'] == 0.5


def test_exchanging_query_states_complements_share():
    queries = np.array([[1, 0], [0, 1], [1, 0], [1, 0]])
    original = cell_summary(synthetic_scores(queries))['<=256']['right']
    swapped = cell_summary(synthetic_scores(queries[[1, 0, 3, 2]]))['<=256']['right']
    assert original == 0.75
    assert swapped == 1 - original


def test_paired_difference_uses_only_shared_pairs_and_resamples_them_together():
    left = synthetic_scores([[1, 0], [0, 1], [1, 0], [0, 1]])
    extra = left.iloc[:1].rename(index={0: 99}, level='present')
    right = pd.concat([extra, left.iloc[::-1]])
    assert paired_difference(left, right)['<=256'] == {
        'right': 0., 'ci95': [0., 0.], 'problems': 2, 'pairs': 2}
