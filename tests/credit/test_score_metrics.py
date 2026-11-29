"""Check rank eligibility, whole-problem intervals, and saved change summaries.

N points, S stretches, P problems, R bootstrap draws.
"""
import json
import sys

import numpy as np
import pandas as pd
import pytest

from credit import evaluate, metrics
from credit_studies import yardstick


def test_flat_predictions_count_in_rank_and_pairing():
    measured = np.array([0., .2, .6, .8, .9])
    flat = np.zeros(5)
    problems = np.full(5, 'p')
    start, end = np.arange(4), np.arange(1, 5)
    rank, actual = metrics.change_score(flat, measured, problems, start, end)
    assert rank == 0
    assert actual == {'p': (0., 4)}
    difference = metrics.comparison(actual, {'p': (1., 4)}, ['p'], np.zeros((3, 1), int), empty={})
    assert difference == {'mean': -1., 'ci95': [-1., -1.], 'shared_problems': 1}


def test_empty_bootstrap_draws_do_not_change_interval():
    observed, draws = metrics.resampled_rank({'p': (.5, 3)}, ['p', 'q'], np.array([[0, 0], [1, 1], [0, 1]]))
    assert observed == .5
    np.testing.assert_allclose(draws, [.5, np.nan, .5], equal_nan=True)
    assert metrics.q95(draws) == [.5, .5]
    assert metrics.q95(np.full(2, np.nan)) is None


def test_yardstick_pools_sparse_pre_answer_bands(tmp_path, monkeypatch):
    positions = np.arange(1, 17) * 256
    outcomes = np.array([[1] * (i % 9) + [0] * (8 - i % 9) for i in range(16)])
    points = pd.DataFrame(dict(prompt_id='p', trace_id='p0', g=0, t=positions, T1=5000,
                               first=3500, v=outcomes.mean(1), v_out=list(outcomes)))
    values = tmp_path / 'values.npz'
    np.savez(values, keys=points.trace_id, t=positions, on=points.v)
    out = tmp_path / 'table.json'
    monkeypatch.setattr(yardstick, 'score_points', lambda which: (points, None))
    monkeypatch.setattr(sys, 'argv', ['yardstick', str(out), 'old', f'reader={values}'])
    yardstick.main()
    report = json.loads(out.read_text())
    cell = report['spans of every fourth point | before the answer, all distances']
    assert cell['spans'] == 9
    assert cell['problem rank']['reader']['spans'] == 9


def test_summary_names_mean_squared_change_and_counts_signs():
    outcomes = np.array([[1] * (i % 5) + [0] * (4 - i % 5) for i in range(16)])
    outcomes[12] = outcomes[8]
    outcomes = np.concatenate([outcomes, outcomes], axis=1)
    measured = outcomes.mean(1)
    positions = np.arange(1, 17) * 256
    points = pd.DataFrame(dict(prompt_id='p', trace_id='p0', t=positions, T1=5000,
                               first=5000, v=measured, v_out=list(outcomes)))
    predicted = measured.copy()
    predicted[15] = predicted[11]
    methods = {key: predicted for key in ('on', 'off', 'cross A', 'cross B', 'comparator')}
    report = evaluate._summary(points, methods, 'old')
    cell = report['spans of every fourth point']['all spans']
    assert cell['mean squared true change'] == pytest.approx(.29167)
    assert cell['on']['sign agreement'] == pytest.approx(10.5 / 11, abs=5e-5)
    assert cell['on']['sign agreement count'] == 11
