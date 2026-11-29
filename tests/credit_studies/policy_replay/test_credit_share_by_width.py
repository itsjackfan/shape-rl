"""Test how the spacing between scored positions affects loss-weighted credit and agreement between two sets of draws.
Credit is the change in a response's chance of ending with a correct answer.
"""
import numpy as np
import pandas as pd

from credit_studies.policy_replay.credit_share_by_width import cell, stretches


def test_forward_mask_and_loss_mass_through_the_box_close():
    # Positions 99 and 101 are equally close to 100. Only 101 meets the minimum spacing of 100 tokens.
    trace = pd.DataFrame(dict(trace_id="p-0", prompt_id="p", T1=1325, E=1400, mention=1225,
                              mean=.25, std=.5, y1=1, t=[99, 101, 200, 201, 301, 1325],
                              a=[1, .25, 1, 1, .75, 1], b=[1, .25, 1, .5, .75, 1]))
    frame = stretches(trace, 100)
    assert frame.length.tolist() == [101, 100, 100, 1099]
    assert frame.interior.tolist() == [False, True, True, False]
    assert frame.early.tolist() == [False, True, False, False]
    assert not frame.before_mention.any()
    np.testing.assert_allclose(frame.mass * (1400 * .5001), [0, 50, 0, 274.75])
    np.testing.assert_allclose(frame.replicated * (1400 * .5001), [0, 50, -25, 274.75])


def test_fallback_keeps_short_try_mass_and_skips_flat_group_draws():
    trace = pd.DataFrame(dict(trace_id="p-0", prompt_id="p", T1=50, E=60, mention=50,
                              mean=.5, std=.25, y1=0, t=[10, 40], a=1, b=1))
    short = stretches(trace, 64)
    assert short.mass.tolist() == [.5 / .2501]
    assert not short.interior.any()
    flat = stretches(trace.assign(std=0, mean=0), 8)
    assert flat.mass.tolist() == [0]


def test_undefined_ranks_stay_in_pooled_moments_and_problem_resamples():
    # On problem p, response x ranks the two changes identically in both halves. Response y ties them in the first half.
    frame = pd.DataFrame(dict(problem=list("ppppqq"), trace=list("xxyyzz"),
                              interior=[True] * 4 + [False, True],
                              mass=[1, 2, 3, 4, 8, 2], replicated=[1, 2, 0, 0, 8, -1],
                              length=10, a=[0, 1, 0, 0, 0, 1], b=[0, 1, 0, 1, 0, -1]))
    counts, _, estimate, bootstrap = cell(frame, "interior", np.array([[2, 0], [0, 2]]))
    assert counts == (3, 5, 1, 2)
    np.testing.assert_allclose(estimate, [60, 1, -1 / np.sqrt(21), -(np.sqrt(21) + 1) / 10, 10])
    np.testing.assert_allclose(bootstrap[:, 0], [100, 20])
    assert np.isnan(bootstrap[1, 1:4]).all()
