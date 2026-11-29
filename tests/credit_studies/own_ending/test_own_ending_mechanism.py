"""Test how a response's grade, length and similarity to its own ending predict credit on held-out groups.
Credit is the change in the chance of a correct answer between two scored positions.
"""
import numpy as np
import pandas as pd
import pytest

from credit_studies.own_ending.own_ending_mechanism import (
    cross_fit, designs, group_folds, mechanism_report, outcome_features, own_reference_similarity,
)


def test_cross_fit_never_uses_the_held_group_labels_or_scaling():
    groups = np.repeat(['copy_a', 'copy_b', 'c', 'd', 'e'], 6)
    folds = group_folds(groups)
    x = np.arange(30, dtype=float)[:, None]
    y = np.sin(x[:, 0])
    held = groups == 'copy_a'
    original = cross_fit(x, y, folds)
    changed = y.copy()
    changed[held] = 1e8
    np.testing.assert_array_equal(cross_fit(x, changed, folds)[held], original[held])
    # Changing one held-out row must leave the scaling used for its fold unchanged.
    changed_x = x.copy()
    changed_x[np.flatnonzero(held)[-1]] = 1e6
    first = np.flatnonzero(held)[0]
    np.testing.assert_allclose(cross_fit(changed_x, y, folds)[first], original[first], atol=1e-12)
    assert np.isfinite(original).all()


def test_duplicate_groups_share_a_fold_and_missing_groups_fail():
    groups = np.array(['a', 'b', 'a', 'c', 'b', 'd'])
    folds = group_folds(groups)
    assert folds[0] == folds[2]
    assert folds[1] == folds[4]
    np.testing.assert_array_equal(group_folds(groups[::-1]), folds[::-1])
    with pytest.raises(AssertionError, match='group is missing'):
        group_folds(np.array(['a', None], dtype=object))


def test_outcome_features_keep_own_slot_peer_counts_and_mixed_grades():
    meta = pd.DataFrame(dict(prompt_id='p', g=[0, 1, 2], cat=[4, 4, 9], y1=[0., 1., 1.]))
    states = dict(akeys_p=['p'] * 3, akeys_g=[0, 1, 2])
    features = outcome_features(meta, meta, states)
    # After the response and peer mean grades, each pair gives own-answer indicators, peer counts or peer grade sums.
    np.testing.assert_allclose(features[0], [0., 1., 1., 0., 1., 1., 1., 1.])
    np.testing.assert_allclose(features[2], [1., .5, 0., 1., 2., 0., 1., 0.])


def test_own_reference_uses_the_correct_try_in_a_shuffled_bank():
    meta = pd.DataFrame(dict(prompt_id='p', g=[0, 1, 2], cat=[0, 1, 1], y1=[1., 0., 0.]))
    points = meta.assign(trace_id=['a', 'b', 'c'], t=50)
    states = dict(keys=['a', 'b', 'c'], ts=[50] * 3, on=np.array([[2., 0.], [0., 0.], [0., 0.]]),
                  akeys_p=['p'] * 3, akeys_g=[1, 2, 0], aon=np.array([[2., 10.], [2., 0.], [5., 5.]]))
    scales = dict(xmu=0., xsd=1., amu=0., asd=1.)
    similarity = own_reference_similarity(points, meta, states, 'on', scales)
    # After centering, query directions are +x, -x and -x. Subtract (3, 5) from each answer reference.
    np.testing.assert_allclose(similarity, [1., 1 / np.sqrt(26), 1 / np.sqrt(26)], atol=1e-6)


def test_nested_features_use_actual_length_and_both_endpoint_distances():
    points = pd.DataFrame(dict(t=[100, 300], first=[900, 900], T1=[950, 950], n_resp=[1200, 1200]))
    reader = dict(ordinary=np.array([.1, .4]), outcome=np.array([[1., .5], [1., .5]]),
                  similarity=np.array([-.2, .6]))
    matrices = designs(points, reader, np.array([0]), np.array([1]))
    one, two, three = matrices.values()
    np.testing.assert_allclose(one, [[.3, 1., .5]])
    np.testing.assert_allclose(two[0, 3:10], [200, 1200, 1 / 6, 800, 600, 850, 650])
    np.testing.assert_allclose(two[0, -1], 1 / 9)
    np.testing.assert_array_equal(two[:, :one.shape[1]], one)
    np.testing.assert_array_equal(three[:, :two.shape[1]], two)
    np.testing.assert_allclose(three[0, -2:], [-.2, .6])


def test_all_models_and_frozen_contrast_share_historical_span_support():
    points = pd.DataFrame([(p, t) for p in ('p', 'q', 'r') for t in range(12)], columns=['prompt_id', 't'])
    points = points.assign(g=0, trace_id=points.prompt_id, first=15, T1=16, n_resp=20,
                           v=np.sin(points.t))
    meta = pd.DataFrame(dict(prompt_id=['p', 'q', 'r'], g=0, cat=0, y1=1.))
    reader = dict(ordinary=points.v.to_numpy(), own=points.v.to_numpy(),
                  outcome=np.ones((len(points), 2)), similarity=np.cos(points.t.to_numpy()))
    support = np.ones(len(points), bool)
    support[0] = False
    report = mechanism_report(points, meta, {'trained': reader, 'off': reader},
                              points.prompt_id.to_numpy(), 'off', support)
    for kind in ('all tries', 'unique'):
        rows = report['populations'][kind]['trained']['all']
        assert rows['coverage'] == dict(spans=23, tries=3, problems=3)
        assert rows['within-try rank']['3 minus 2, trained minus off']['difference'] == 0.
        assert rows['without fitted predictions'] == 0
