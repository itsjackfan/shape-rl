"""Test whether a later hidden state from the same or a matched response predicts a change in success probability.
Each span connects two scored positions of a sampled response.

N points, D hidden features, S spans, F regression features, R resamples, P problems.
"""
import numpy as np
import pandas as pd
import pytest

from credit_studies.own_ending.later_state_hindsight import (cue_features, fitted_changes, fitted_report, linear_fit,
                              matching_spans, ordinary_geometry, quadratic_fit)


def points_with_donor():
    rows = []
    for trace, shift in [('own', 0), ('donor', 10)]:
        for position in range(0, 600, 100):
            rows.append({'trace_id': trace, 'prompt_id': 'p', 'g': trace,
                         't': position + shift, 'first': 2000, 'T1': 2100})
    return pd.DataFrame(rows)


def test_future_does_not_need_an_ordinary_read_or_continuation_label():
    points = points_with_donor()
    endpoint_N = np.zeros(len(points), bool)
    endpoint_N[:5] = True
    available_N = np.ones(len(points), bool)
    rows, counts = matching_spans(points, np.ones(len(points)), endpoint_N, available_N)
    assert rows.tolist() == [[0, 4, 5, 11]]
    assert counts['matched future'] == {'spans': 1, 'tries': 1, 'problems': 1}


@pytest.mark.parametrize('change', ['problem', 'grade', 'band', 'at_answer', 'not_later', 'outside_caliper'])
def test_exchange_rejects_unmatched_or_nonfuture_states(change):
    points = points_with_donor()
    grade_N = np.ones(len(points))
    endpoint_N = np.zeros(len(points), bool)
    endpoint_N[:5] = True
    available_N = np.zeros(len(points), bool)
    available_N[:6] = True
    available_N[11] = True
    if change == 'problem':
        points.loc[11, 'prompt_id'] = 'q'
    elif change == 'grade':
        grade_N[11] = 0
    elif change == 'band':
        points.loc[11, 'first'] = 1000
    elif change == 'at_answer':
        points.loc[11, 'first'] = points.loc[11, 't']
    elif change == 'not_later':
        points.loc[11, 't'] = 400
    else:
        points.loc[11, 't'] = 629
    rows, _ = matching_spans(points, grade_N, endpoint_N, available_N)
    assert rows.shape == (0, 4)


def test_own_future_at_first_answer_is_excluded():
    points = points_with_donor()
    points.loc[5, 'first'] = points.loc[5, 't']
    endpoint_N = np.zeros(len(points), bool)
    endpoint_N[:5] = True
    rows, counts = matching_spans(points, np.ones(len(points)), endpoint_N, np.ones(len(points), bool))
    assert rows.shape == (0, 4)
    assert counts['strictly pre-answer future']['spans'] == 0


def test_future_requires_a_positive_token_lead():
    points = points_with_donor()
    points.loc[5, 't'] = points.loc[4, 't']
    endpoint_N = np.zeros(len(points), bool)
    endpoint_N[:5] = True
    rows, _ = matching_spans(points, np.ones(len(points)), endpoint_N, np.ones(len(points), bool))
    assert rows.shape == (0, 4)


@pytest.mark.parametrize(('horizon', 'future'), [(1, 500), (2, 600), (4, 800), (8, 1200), ('last', 1300)])
def test_all_distances_uses_the_requested_measured_future(horizon, future):
    points = pd.DataFrame([
        {'trace_id': trace, 'prompt_id': 'p', 't': t + shift, 'first': 1424, 'T1': 1400}
        for trace, shift in [('own', 0), ('peer', 10)] for t in range(0, 1500, 100)])
    points = points.sample(frac=1, random_state=0).reset_index(drop=True)
    endpoints = (points.trace_id == 'own') & points.t.isin([0, 400])
    grade = np.ones(len(points))
    available = np.ones(len(points), bool)
    rows, _ = matching_spans(points, grade, endpoints.to_numpy(), available, horizon, 'all')
    assert points.t.to_numpy()[rows].tolist() == [[0, 400, future, future + 10]]
    early, _ = matching_spans(points, grade, endpoints.to_numpy(), available, horizon, 'early')
    assert not len(early)  # The span ends exactly 1,024 tokens before the answer.
    available[rows[0, 2]] = False
    missing, _ = matching_spans(points, grade, endpoints.to_numpy(), available, horizon, 'all')
    assert not len(missing)


def test_cosines_compare_both_ends_to_the_same_future():
    cues_ND = np.array([[1., 0.], [0., 1.], [0., 2.], [3., 0.]])
    features = cue_features(cues_ND, np.array([[0, 1, 2, 3]]))
    np.testing.assert_allclose(features['own'], [[0., 1.]], atol=1e-8)
    np.testing.assert_allclose(features['exchanged'], [[1., 0.]], atol=1e-8)


def test_ordinary_cosines_use_measured_parquet_rows_and_last_saved_layer(tmp_path):
    # The synthetic start and a measured state share a token position. The row labels index another table,
    # so using them as offsets into the state array would select the wrong state or go out of bounds.
    saved = pd.DataFrame({'trace_id': ['b', 'a', 'a', 'a', 'a'],
                          't': [30, 0, 30, 20, 0], 'row': [99, -1, 42, 12, 88]})
    saved.to_parquet(tmp_path / 'bench_points.parquet')
    vectors = np.ones((5, 4, 2), np.float16)
    vectors[:, 3] = [[3, 0], [-1, 0], [0, 2], [0, 1], [1, 0]]
    np.save(tmp_path / 'bench_states.npy', vectors)
    points = saved.iloc[[4, 3, 2, 0]].reset_index(drop=True)
    features = ordinary_geometry(tmp_path, points, np.array([[0, 1, 2, 3]]))
    np.testing.assert_allclose(features['own'], [[0., 1.]])
    np.testing.assert_allclose(features['exchanged'], [[1., 0.]])


def test_held_out_labels_cannot_change_their_predictions():
    x_SF = np.arange(12, dtype=float)[:, None]
    folds_S = np.repeat(np.arange(3), 4)
    y_S = 2 * x_SF[:, 0] + 1
    first = linear_fit(x_SF, y_S, folds_S)
    changed = y_S.copy()
    changed[folds_S == 1] += 1000
    second = linear_fit(x_SF, changed, folds_S)
    np.testing.assert_array_equal(first[folds_S == 1], second[folds_S == 1])
    assert np.isfinite(first).all()


@pytest.mark.parametrize('fit', [linear_fit, quadratic_fit])
def test_single_group_reports_unavailable_gains_even_with_three_matched_spans(fit):
    points = pd.DataFrame({'prompt_id': [0, 0, 0], 'trace_id': ['a', 'a', 'a']})
    x = np.arange(3)
    zero = np.zeros(3)
    geometry = dict.fromkeys(('own', 'exchanged'), x[:, None])
    changes, contrasts = fitted_changes(zero, zero, x[:, None], geometry, zero, x, zero, fit)
    fitted = np.all([np.isfinite(v) for v in changes.values()], axis=0)
    report = fitted_report(points, x, x, changes, contrasts, fitted, np.array([0]), np.array([[0]]))
    assert report['without fitted predictions'] == 3
    assert report['rankable problems'] == 0
    for contrast in ('own minus exchanged', 'ordinary + controls minus ordinary'):
        assert report['within-try rank'][contrast]['difference'] is None


def test_signed_future_geometry_improves_paired_within_try_rank():
    from credit_studies.own_ending.own_ending_controls import _rank_block

    position_S = np.tile([-1., 0., 1.], 6)
    grade_S = np.tile(np.repeat([-1., 1.], 3), 3)
    problem_S = np.repeat(np.arange(3), 6)
    trace_S = np.repeat(np.arange(6), 3)
    measured_S = grade_S * position_S
    ordinary_S = np.zeros(18)
    allocation_S = 0.2 * grade_S
    geometry = {'own': np.column_stack((np.zeros(18), position_S)),
                'exchanged': np.zeros((18, 2))}
    changes, contrasts = fitted_changes(ordinary_S, allocation_S, grade_S[:, None],
                                       geometry, grade_S, measured_S, problem_S)
    draws_RP = np.array([[0, 1, 2], [0, 0, 0], [1, 1, 1], [2, 2, 2]])
    report = _rank_block(changes, contrasts, measured_S, problem_S, trace_S,
                         np.arange(3), draws_RP)['within-try rank']
    assert report['ordinary + controls + own']['rank'] == 1.
    for baseline in ('ordinary', 'ordinary + length', 'ordinary + controls'):
        assert report[f'ordinary + controls + own minus {baseline}']['difference'] > 0.99
    assert report['own minus exchanged']['difference'] > 0.99


def test_quadratic_control_gain_counts_only_problems_with_rankable_tries():
    # Problem 3 has one span per response. Its spans can be ranked only when pooled across responses.
    x = np.tile([-2., -1., 0., 1., 2.], 4)
    problems = np.repeat(np.arange(4), 5)
    traces = np.where(problems == 3, np.arange(len(x)) + 4, problems)
    points = pd.DataFrame({'prompt_id': problems, 'trace_id': traces})
    zero = np.zeros(len(x))
    geometry = dict.fromkeys(('own', 'exchanged'), zero[:, None])
    for fit, gain in [(linear_fit, 0.), (quadratic_fit, 1.)]:
        changes, contrasts = fitted_changes(zero, zero, x[:, None], geometry, zero, x**2, problems, fit)
        report = fitted_report(points, np.arange(len(x)), x**2, changes, contrasts,
                               np.ones(len(x), bool), np.arange(4), np.arange(4)[None, :])
        assert report['rankable problems'] == 3
        control = report['within-try rank']['ordinary + controls minus ordinary']
        assert control['difference'] == gain
        assert control['spans'] == 15
