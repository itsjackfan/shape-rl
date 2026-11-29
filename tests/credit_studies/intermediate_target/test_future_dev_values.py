"""Test the predicted chance of a correct answer at a prefix, a response cut at a token position.
Peers are other responses to the same problem. Their later hidden states determine the weights on their grades.

D hidden features."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from credit_studies.intermediate_target.future_dev_extract import first_written, peer_requests, stretch_means
from credit_studies.intermediate_target.future_dev_values import peer_values


def read(own, peers):
    points = pd.DataFrame([('p', own, 123)], columns=['prompt_id', 'g', 't'])
    ids = [('p', g, 123) for g, *_ in peers]
    means = {key: np.array(key_D, np.float16) for key, (_, key_D, _, _) in zip(ids, peers)}
    cues = {key: np.array(cue_D, np.float32) for key, (_, _, cue_D, _) in zip(ids, peers)}
    grades = {('p', g): grade for g, _, _, grade in peers}
    return peer_values(points, means, cues, grades, np.array([3, 1], np.float32),
                       np.array([2, 1], np.float32))[0]


def test_two_peer_forecast_ignores_own_future_and_grade_after_reordering():
    # The centered query points along [1, 1]. The peer cosines are ±1/sqrt(2), so dividing by 0.2 gives a logit gap
    # of 10/sqrt(2) in favor of the correct peer.
    own = (4, [np.nan, np.nan], [2, 1], np.nan)
    a, b = (1, [-2, 0], [2, -1], 0), (6, [2, 0], [-2, 1], 1)
    expected = 1 / (1 + np.exp(-10 / np.sqrt(2)))
    np.testing.assert_allclose(read(4, [a, own, b]), expected)
    np.testing.assert_allclose(read(0, [(2, *b[1:]), (0, [91, 0], own[2], 0), (7, *a[1:])]), expected)
    assert np.isnan(read(4, [a, own]))


def test_peer_request_uses_strict_other_cutoffs_and_deduplicates_measured_depths():
    points = pd.DataFrame([('p', 0, 20), ('p', 0, 20), ('p', 0, 21)], columns=['prompt_id', 'g', 't'])
    meta = pd.DataFrame([('p', 0, 1), ('p', 1, 533), ('p', 2, 700), ('p', 3, 532)],
                        columns=['prompt_id', 'g', 'cutoff'])
    # At depth 20, two cutoffs exceed 20 + 512. At depth 21 only one does, too few for a forecast.
    assert peer_requests(points, meta) == {('p', 1, 20), ('p', 2, 20)}


def test_stretch_samples_prefix_lengths_after_prompt_and_rounds_only_finished_mean():
    states = torch.arange(1100, dtype=torch.float32).square()[:, None] / 128
    means = stretch_means(states, 11, [37, 401])
    for value, t in zip(means[:, 0], [37, 401]):
        sample = [np.float16((11 + t + 32 * j - 1) ** 2 / 128) for j in range(1, 17)]
        assert value == np.float16(np.mean(sample, dtype=np.float32))


def test_written_cutoff_matches_first_standalone_answer_before_corrected_end(byte_tokens):
    tokenizer, ids = byte_tokens(['ab', '2', ' ', '2', '\n', 'x'])
    assert first_written(tokenizer, ids, '2', 6) == 4
    assert first_written(tokenizer, ids, '2', 3) == 3


def test_standard_cue_reuse_requires_the_same_try_and_exact_depth(tmp_path):
    from credit_studies.intermediate_target.future_dev_extract import standard_cues

    points = pd.DataFrame([('p', 2, 'a'), ('q', 2, 'b')], columns=['prompt_id', 'g', 'trace_id'])
    np.savez(tmp_path / 'states_old_0.npz', keys=['b', 'a', 'a'], ts=[777, 649, 777],
             on=np.array([[18.], [62.], [93.]], np.float32))
    states = standard_cues(tmp_path, points, vectors=True)
    assert states['q', 2, 777].tolist() == [18.]
    assert states['p', 2, 777].tolist() == [93.]
    wanted = {('p', 2, 650), ('p', 2, 777), ('q', 2, 649)}
    assert wanted - standard_cues(tmp_path, points, vectors=False).keys() == {('p', 2, 650), ('q', 2, 649)}
