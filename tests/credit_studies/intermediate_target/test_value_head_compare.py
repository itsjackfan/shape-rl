"""Test predictions of value, the chance that a response ends with a correct answer, on held-out groups.
The fixtures check training, calibration and matching saved states to scored positions.
"""
import numpy as np
import pandas as pd
import pytest

from credit_studies.intermediate_target import value_head_compare as vh


def planted(n=600, d=8, seed=0):
    rng = np.random.default_rng(seed)
    states = rng.normal(size=(n, d)).astype(np.float32)
    # Rounding the logistic probability to eighths mimics a success fraction from eight continuations.
    share = np.round(8 / (1 + np.exp(-2 * states[:, 0]))) / 8
    return states, share, np.arange(n) % vh.FOLDS


def test_head_recovers_a_planted_value_on_held_out_rows():
    states, share, folds = planted()
    predicted, chosen = vh.cross_fit(states, share, folds)
    assert np.corrcoef(predicted, share)[0, 1] > 0.9
    assert vh.log_losses(share, predicted).mean() < vh.log_losses(share, np.full(len(share), share.mean())).mean()
    assert len(chosen) == vh.FOLDS and set(chosen) <= set(vh.INVERSE_PENALTIES)


def test_a_fold_is_predicted_and_tuned_without_its_own_labels():
    states, share, folds = planted()
    changed = share.copy()
    changed[folds == 2] = 1 - changed[folds == 2]
    before, chosen_before = vh.cross_fit(states, share, folds)
    after, chosen_after = vh.cross_fit(states, changed, folds)
    assert chosen_before[2] == chosen_after[2]
    assert np.array_equal(before[folds == 2], after[folds == 2])
    assert not np.allclose(before[folds == 0], after[folds == 0])


def test_soft_labels_fit_shares_not_rounded_classes():
    states = np.random.default_rng(1).normal(size=(400, 3)).astype(np.float32)
    predict = vh.soft_fit(states, np.full(400, 0.25), 1e-2)
    assert abs(predict(states).mean() - 0.25) < 0.02


def test_saved_states_follow_the_points_and_repeats_are_refused():
    points = pd.DataFrame({'trace_id': ['a', 'a', 'b'], 't': [5, 9, 5]})
    saved = np.array([[1.], [2.], [3.]], dtype=np.float32)
    ordered = vh.in_point_order(['b', 'a', 'a'], [5, 5, 7], saved, points)
    assert ordered[0, 0] == 2 and np.isnan(ordered[1, 0]) and ordered[2, 0] == 1
    with pytest.raises(AssertionError):
        vh.in_point_order(['a', 'a'], [5, 5], saved[:2], points)


def test_calibration_gap_and_problem_bootstrap():
    share = np.repeat([0., 1.], 50)
    assert vh.calibration_gap(share, share) == 0
    assert vh.calibration_gap(share, np.clip(share + np.where(share == 0, 0.2, -0.2), 0, 1)) == pytest.approx(0.2)
    # Problem p contributes two rows at 1 and q contributes one at 3. Drawing both gives (1 + 1 + 3) / 3.
    mean, draws = vh.problem_mean(np.array([1., 1., 3.]), np.array(['p', 'p', 'q']), np.array(['p', 'q']),
                                  np.array([[0, 0], [1, 1], [0, 1]]))
    assert mean == pytest.approx(5 / 3) and draws.tolist() == pytest.approx([1., 3., 5 / 3])
