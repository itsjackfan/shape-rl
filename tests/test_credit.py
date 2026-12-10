import numpy as np

from shaperl.credit import Estimator, token_advantages
from shaperl.data import boxed_letter, chunk_ends
from shaperl.hmm import LEVELS, ValueChain, beta_kernel


def rollout(letter, continuations):
    return dict(question='q', rollout=letter, prompt_ids=[0] * 10, tokens=list(range(300)), ends=[100, 200], options=4,
                answer='B', letter=letter, group='ABBCDBAA', continuations=continuations)


def estimator(**kwargs):
    return Estimator(reference_map=[1., 0., 0.], reference_scale=1., own_map=[1., 0., 0.], own_scales=[1., 1.], mean_tokens=100.,
                     mean_abs_read=.05, prior=list(np.ones(len(LEVELS)) / len(LEVELS)), **kwargs)


def test_kernel_rows_are_distributions_with_the_right_mean():
    k = beta_kernel(100.)
    assert np.allclose(k.sum(1), 1)
    assert np.allclose(k[10:41] @ LEVELS, LEVELS[10:41], atol=.01)


def test_posterior_is_normalized():
    evidence = np.ones((4, len(LEVELS)))
    g = ValueChain().posterior(evidence, np.zeros(3), np.full(3, .5), np.ones(len(LEVELS)) / len(LEVELS))
    assert g.shape == (4, len(LEVELS)) and np.allclose(g.sum(1), 1)


def test_credit_follows_the_continuations():
    rollouts = [rollout('B', ['BBBBBBBB', 'BBBBBBBB']), rollout('C', ['CCCCCCCC', 'CCCCCCCC'])]
    probs = {f'q/{r["rollout"]}': np.full((4, 4), .25) for r in rollouts}
    credits, counts = estimator(pilot=8)(rollouts, probs)
    assert [len(c) for c in credits] == [3, 3] and list(counts[0]) == [8, 8]
    assert credits[0][0] > 0 > credits[1][0]


def test_allocation_stays_within_the_cap():
    e = estimator(pilot=3, threshold=1e-6, length_line=[100., 0., 100.], cap=32)
    counts = e.allocate(rollout('B', ['B' * 32, 'C' * 32]), np.zeros(3))
    assert all(3 <= n <= 32 for n in counts)


def test_token_advantages_add_chunk_credit():
    a = token_advantages(.5, rollout('B', ['', '']), [.1, -.2, 0.])
    assert np.allclose(a[[0, 150, 250]], [.6, .3, .5])


def test_answer_parsing_and_chunking():
    assert boxed_letter('so \\boxed{\\text{C}}') == 'C' and boxed_letter('no answer') == '-'
    pieces = ['x'] * 30 + ['\n\n'] + ['x'] * 30 + ['\n\n'] + ['x'] * 30 + ['\n\n'] + ['x'] * 30 + ['\n\n'] + ['\\boxed{A}']
    assert chunk_ends(pieces, max_chunks=4) is not None
