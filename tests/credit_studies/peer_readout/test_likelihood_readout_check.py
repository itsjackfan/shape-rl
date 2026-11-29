"""Test readouts that map answer similarities or log likelihoods to logits for known and unseen answers.

N points, A other responses, C categories, K answer slots, Q coefficients, D hidden features, F folds.
"""
import numpy as np

from credit_studies.peer_readout import likelihood_readout_check as check
from credit_studies.peer_readout.coverage_credit import forecast
from credit import evaluate

READOUT0 = np.array([1.7454, -0.2908, 2.4132, -0.2101, 2.202])
UNSEEN_GRADE = 0.037


def value(table, features, theta_Q):
    X_NKQ, mask_NK = check.design(table, features)
    return check.value(check.log_forecast(X_NKQ, mask_NK, theta_Q), table['grade'], UNSEEN_GRADE)


def test_similarity_only_with_original_coefficients_is_the_ordinary_reader():
    """Compare the batched logits with per-point forecasts of success, own-answer loss and unseen-answer probability."""
    rng, records, expected = np.random.default_rng(0), [], []
    for row in range(20):
        tries = int(rng.integers(3, 8))
        categories_A, grades_A = rng.integers(0, 3, size=tries), rng.integers(0, 2, size=tries).astype(float)
        x_D, centred_AD = rng.normal(size=6).astype(np.float32), rng.normal(size=(tries, 6)).astype(np.float32)
        t, own = int(rng.integers(0, 4000)), int(rng.integers(-1, 4))
        records.append(check.record(row, t, x_D, centred_AD, categories_A, grades_A, rng.normal(size=tries), own))
        reader = forecast(centred_AD, x_D, categories_A, grades_A, t, READOUT0, UNSEEN_GRADE, own)
        expected.append((evaluate._value(centred_AD, x_D, categories_A, grades_A, t, READOUT0, UNSEEN_GRADE),
                         reader[3], reader[2]))
    table = check.pad(records)
    X_NKQ, mask_NK = check.design(table, ('similarity',))
    logp_NK = check.log_forecast(X_NKQ, mask_NK, np.r_[READOUT0, 0.])
    target_N = table['target']
    loss_N = np.where(target_N >= 0, -logp_NK[np.arange(len(target_N)), target_N], np.nan)
    observed = np.c_[check.value(logp_NK, table['grade'], UNSEEN_GRADE), loss_N, np.exp(logp_NK[:, -1])]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-12)


def test_likelihood_readout_at_unit_coefficients_without_unseen_class_is_v_belief():
    # Two renderings of answer 9 carry eight of twelve units of mass.
    # In the second row, the only correct rendering carries one of eight.
    examples = [([9, 3, 9, 3, 3], [1, 0, 1, 0, 0], [1, 2, 7, 1, 1]),
                ([2, 5, 7], [0, 1, 0], [2, 1, 5])]
    records = []
    for row, (categories, grades, weights) in enumerate(examples):
        records.append(check.record(row, 500, np.ones(2), np.ones((len(weights), 2)),
                                    np.array(categories), np.array(grades), np.log(weights), categories[0]))
    table = check.pad(records)
    belief = [2 / 3, 1 / 8]
    np.testing.assert_allclose(value(table, ('likelihood',), np.array([1., 0., 1., 0., -1e9, 0.])), belief, atol=1e-12)
    np.testing.assert_allclose(table['belief'], belief, atol=1e-12)


def planted(rng, problems, per_problem=10, slope=2.):
    """Sample targets with logits slope * likelihood + log(count) and an unseen logit of -1 + 0.3 * u.
    Similarity is independent noise and u is log(1 + token position / 256).
    """
    records = []
    for row in range(problems * per_problem):
        width = int(rng.integers(2, 6))
        count_C = rng.integers(1, 4, size=width).astype(float)
        likelihood_C, similarity_C = rng.normal(scale=1.5, size=width), rng.normal(scale=.3, size=width)
        u = np.log1p(rng.integers(0, 4000) / 256)
        logits_K = np.r_[slope * likelihood_C + np.log(count_C), -1 + .3 * u]
        p_K = np.exp(logits_K - logits_K.max())
        target = int(rng.choice(width + 1, p=p_K / p_K.sum()))
        records.append((row, u, similarity_C, likelihood_C, count_C, rng.random(width), target, 0.))
    return check.pad(records), np.arange(len(records)) // per_problem


def held_out_loss(table, features, fold_N):
    X_NKQ, mask_NK = check.design(table, features)
    logp_NK, folds = check.cross_fit(X_NKQ, mask_NK, table['target'], np.ones(len(fold_N), bool), fold_N)
    return -logp_NK[np.arange(len(fold_N)), table['target']].mean(), np.array([theta_Q for theta_Q, _ in folds])


def test_planted_likelihood_coefficients_are_recovered_and_beat_similarity():
    table, problem_N = planted(np.random.default_rng(2), problems=2000)
    fold_N = check.group_folds(problem_N)
    likelihood, theta_FQ = held_out_loss(table, check.VARIANTS['likelihood_only'], fold_N)
    similarity, _ = held_out_loss(table, check.VARIANTS['similarity_only'], fold_N)
    np.testing.assert_allclose(theta_FQ.mean(0), [2., 0., 1., 0., -1., .3], atol=.25)
    assert likelihood < similarity - .1


def test_forecast_ignores_its_own_group_and_points_outside_the_fit():
    table, problem_N = planted(np.random.default_rng(3), problems=100)
    group_N = problem_N // 2
    fold_N = check.group_folds(group_N)
    assert all(len(set(fold_N[group_N == g])) == 1 for g in np.unique(group_N))
    X_NKQ, mask_NK = check.design(table, ('likelihood',))
    unseen, fit_N = table['named'].shape[1], problem_N % 3 > 0

    def forecast(target_N):
        return check.cross_fit(X_NKQ, mask_NK, target_N, fit_N, fold_N)[0]

    base_NK, held_N = forecast(table['target']), fold_N == 0
    moved_NK = forecast(np.where(held_N, unseen, table['target']))
    np.testing.assert_array_equal(moved_NK[held_N], base_NK[held_N])
    assert np.abs(np.exp(moved_NK[~held_N]) - np.exp(base_NK[~held_N])).max() > .1
    np.testing.assert_array_equal(forecast(np.where(fit_N, table['target'], unseen)), base_NK)
