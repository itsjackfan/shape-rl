import numpy as np
import pytest

from credit_studies.paragraph_origin import prepare, predict, train


@pytest.mark.parametrize('arm', ['origin', 'regression'])
def test_two_paragraph_objectives_recover_a_signed_difference(arm):
    rng = np.random.default_rng(27)
    x = rng.normal(size=(10, 4, 2))
    rates = .5 + .15 * x[:, :, 0]
    future = x[:, :, None, :] + rng.normal(0, .01, size=(10, 4, 4, 2))
    train_rows = np.arange(10) < 8
    arrays, anchor, _ = prepare(x, rates, np.full((10, 2), .5), future, train_rows)
    encoder, decoder, health = train(arrays, train_rows, arm, rank=2, ridge=.01, weight=.1)
    fitted = predict(x[~train_rows], dict(**anchor, encoder=encoder, decoder=decoder))
    measured = np.diff(rates[~train_rows, :2])[:, 0] - np.diff(rates[~train_rows, 2:])[:, 0]
    np.testing.assert_equal(np.sign(fitted), np.sign(measured))
    assert health['finite']


def test_heldout_features_and_grades_cannot_change_training_basis():
    rng = np.random.default_rng(11)
    x = rng.normal(size=(5, 4, 3))
    rates = rng.uniform(size=(5, 4))
    future = rng.normal(size=(5, 4, 4, 3))
    mask = np.array([True, False, True, True, False])
    widths = np.full((5, 2), .5)
    original, anchor, basis = prepare(x, rates, widths, future, mask)
    for values in (x, rates, future):
        values[~mask] += 100
    changed, new_anchor, new_basis = prepare(x, rates, widths, future, mask)
    for key in original:
        np.testing.assert_array_equal(original[key][mask], changed[key][mask])
    for old, new in ((anchor, new_anchor), (basis, new_basis)):
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])
