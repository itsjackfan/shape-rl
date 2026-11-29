"""Test whether state mismatch identifies the response whose answer is missing from the shared bank.
The bank contains answer states from the remaining responses to the same problem.

N points, D hidden features.
"""
import numpy as np
import pandas as pd
import torch

from credit_studies.peer_banks.peer_absence import cell_summary, read_scores


def synthetic_scores(queries):
    """Return one score per matched pair. The bank has zero query states and opposite answer references."""
    problems = np.repeat(['a', 'b'], 4)
    tries = np.tile(np.arange(4), 2)
    points = pd.DataFrame({'prompt_id': problems, 'g': tries, 'trace_id': np.arange(8),
                           't': 256, 'first': np.tile([512, 512, 256, 256], 2)})
    # The response with an answer absent from the shared bank comes second in problem a and first in problem b.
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
