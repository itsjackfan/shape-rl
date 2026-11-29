"""Test sampled credit, the change in estimated success probability between two positions in a response.
n counts tries (sampled responses), T tokens, P groups, and G tries per group."""
import pytest
import torch

from shape_rl.advantage import StepCredit, group_relative
from shape_rl.sampled_credit import sampled_metrics, split_half, td_coefficients


def test_td_assigns_full_increment_to_each_token_and_own_reward_at_end():
    mask_nT = torch.tensor([[1, 1, 1, 1, 1, 1, 0, 0]] * 4)
    values = [{2: .75, 4: .5, 5: .9}] * 3 + [{}]
    boxes = [(5, 6, "1")] * 4
    adv_nT, _, support_nT = td_coefficients(
        torch.tensor([1., -1., 0., -1.]), torch.tensor([.4999, .4999, 0., .4999]), mask_nT,
        boxes, values, torch.tensor([1., 0., 1., 0.]), torch.tensor([.5, .5, 1., .5]), 1.,
    )
    # The first value goes from .5 to .75 to .5, ending at reward 1. Dividing by .5 doubles each change.
    expected_nT = torch.tensor([
        [.5, .5, -.5, -.5, 1., 1., 0., 0.],
        [.5, .5, -.5, -.5, -1., -1., 0., 0.],
        [0.] * 8,
        [-1., -1., -1., -1., -1., -1., 0., 0.],
    ])
    torch.testing.assert_close(adv_nT, expected_nT)
    assert support_nT[0].tolist() == [False, False, True, True, False, False, False, False]


def test_sampled_conserved_matches_hand_computed_512_token_grid():
    grid = 512
    mask_nT = torch.ones(1, 4 * grid, dtype=torch.bool)
    estimator = StepCredit(weight=.25)
    adv_nT, _, _ = estimator._coefficients(
        torch.tensor([.5]), torch.tensor([.4999]), mask_nT,
        [(4 * grid - 4, 4 * grid, "1")], [{grid: .25, 2 * grid: .75}], [[(grid, 2 * grid)]],
    )
    # The scored quarter rises by .5. Centering distributes a correction of +.75 there and -.25 elsewhere.
    expected_nT = torch.full((1, 4 * grid), .25)
    expected_nT[:, grid:2 * grid] = 1.25
    torch.testing.assert_close(adv_nT, expected_nT)
    torch.testing.assert_close(adv_nT.mean(1), torch.tensor([.5]))


def test_td_weight_zero_is_exact_plain():
    rewards = torch.tensor([0., 0., 1., 0., 1., 0., 1., 1.])
    plain_n = group_relative(rewards, 4)[2:6]
    mask_nT = torch.arange(8)[None] < torch.tensor([6, 2, 8, 3])[:, None]
    boxes = [(2, 3, "1")] * 4
    values = [{1: .25}] * 4
    std_n = torch.full((4,), .5)
    adv_nT, _, _ = td_coefficients(
        plain_n, std_n, mask_nT, boxes, values, rewards[2:6], torch.full((4,), .5), 0.,
    )
    assert torch.equal(adv_nT.view(torch.int32), (plain_n[:, None] * mask_nT).view(torch.int32))


def test_sampled_metrics_measure_actual_coefficients_and_importance_weight_survival():
    adv_nT = torch.tensor([[1., 3., 0., 0.], [-2., -2., 0., 0.]])
    mask_nT = torch.tensor([[1, 1, 0, 0]] * 2)
    support_nT = torch.tensor([[0, 1, 0, 0]] * 2, dtype=torch.bool)
    metrics = sampled_metrics(
        adv_nT, torch.tensor([2., -2.]), mask_nT, support_nT, [(1, 2, "1")] * 2, torch.tensor([1., 0.]),
    )
    # The four real coefficients are (1, 3, -2, -2). Weighting by try and dividing by length gives (.5, 1.5, 0, 0).
    assert metrics["coefficient_variance"] == 4.5
    assert metrics["loss_coefficient_variance"] == .375
    assert metrics["credit_loss_token_share"] == 1.
    assert metrics["credit_supported_share"] == 5 / 8
    assert metrics["credit_box_share"] == 5 / 8
    assert metrics["credit_surviving_try_share"] == .5
    assert metrics["importance_weighted_credit_ratio"] == .5
    assert metrics["try_weight_effective_samples"] == 1.


def test_applied_supported_mass_uses_each_try_weight_and_loss_length():
    adv = torch.tensor([[-4., 0., 0., 0.], [1., 1., 1., 1.], [100., 0., 0., 0.]])
    lengths = torch.tensor([2, 4, 1])
    mask = torch.arange(4)[None] < lengths[:, None]
    support = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0]], dtype=torch.bool)
    metrics = sampled_metrics(adv, torch.ones(3), mask, support, [(n, n, None) for n in lengths.tolist()],
                              torch.tensor([.5, 2., 0.]))
    # After weighting and dividing by length, absolute masses are (1, 2, 0). Supported tokens carry (1, 0.5, 0).
    assert metrics["applied_supported_credit_mass"] == 1.5
    assert metrics["applied_supported_credit_share"] == .5


def test_split_halves_keep_early_and_late_sampled_increments_apart():
    a = dict(zip(range(256, 2560, 256), [.5, .75, .5, .5, .75, .5, .75, .5, .5]))
    b = dict(zip(range(256, 2560, 256), [.5, .75, .5, .5, .75, 1., .75, 1., 1.]))
    metrics = split_half(([a], [b]), [(2560, 2564, "1")], torch.ones(1, dtype=torch.bool))
    assert metrics["early_stretches"] == 4.
    assert metrics["late_stretches"] == 4.
    assert metrics["early_defined_tries"] == 1.
    assert metrics["early_within_try_spearman"] == pytest.approx(1.)
    assert metrics["late_within_try_spearman"] == pytest.approx(-1.)


def test_512_grid_late_agreement_counts_two_increments_and_undefined_tries():
    a = [{512: .5, 1024: .5, 1536: 1.}, {512: .5, 1024: .5, 1536: .5}]
    b = [{512: .5, 1024: 1., 1536: 1.}] * 2
    metrics = split_half((a, b), [(2048, 2052, "1")] * 2, torch.ones(2, dtype=torch.bool))
    assert metrics["late_stretches"] == 4.
    assert metrics["late_eligible_tries"] == 2.
    assert metrics["late_defined_tries"] == 1.
    assert metrics["late_within_try_spearman"] == pytest.approx(-1.)
    assert metrics["late_zero_increment_share_a"] == .75
    assert metrics["late_zero_increment_share_b"] == .5


def test_split_half_reads_kept_tries_and_projects_to_all_draws():
    # The early changes (.25, -.25, 0, 0) and (.25, 0, -.25, 0) have correlation r = 1/2.
    a = {256: .5, 512: .75, 768: .5, 1024: .5, 1280: .5}
    b = {256: .5, 512: .75, 768: .75, 1024: .5, 1280: .5}
    dropped = dict(zip(range(256, 1536, 256), [0., 1., 0., 1., 0.]))
    metrics = split_half(([a, dropped], [b, dropped]), [(2600, 2604, "1")] * 2, torch.tensor([True, False]))
    assert metrics["early_stretches"] == 4.
    assert metrics["early_pearson"] == pytest.approx(.5)
    # Combining both halves gives a reliability estimate of 2r / (1 + r) = 2/3.
    assert metrics["early_pearson_full_n"] == pytest.approx(2 / 3)


def test_irregular_credit_uses_full_td_increments_and_conserved_per_token_slopes():
    mask = torch.tensor([[1] * 12 + [0, 0]], dtype=torch.bool)
    plain, std = torch.tensor([.5]), torch.tensor([.4999])
    boxes, values = [(10, 12, "1")], [{7: .75, 2: .25, 10: 0., 9: .5}]
    td, _, support = td_coefficients(plain, std, mask, boxes, values, torch.ones(1), torch.tensor([.5]), 1.)
    expected = torch.tensor([[-.5] * 2 + [1.] * 5 + [-.5] * 2 + [1.] * 3 + [0., 0.]])
    torch.testing.assert_close(td, expected)
    assert support.tolist() == [[False] * 2 + [True] * 7 + [False] * 5]

    conserved, delta, support = StepCredit(weight=.25)._coefficients(
        plain, std, mask, boxes, values, [[(2, 7), (7, 9)]],
    )
    # Slopes are .5 / 5 and -.25 / 2. Their masked mean is .25 / 12.
    expected = torch.tensor([[.375] * 2 + [.975] * 5 + [-.375] * 2 + [.375] * 3 + [0., 0.]])
    torch.testing.assert_close(conserved, expected)
    torch.testing.assert_close(delta.sum(), torch.tensor(0.), atol=1e-6, rtol=0)
    assert support.tolist() == [[False] * 2 + [True] * 7 + [False] * 5]


def test_split_half_counts_consecutive_irregular_points_and_excludes_box():
    a = {1800: .25, 100: .5, 400: .75, 2000: 1., 1300: .5}
    b = {100: .25, 400: .5, 1300: .25, 1800: .5, 2000: 0.}
    metrics = split_half(([a], [b]), [(2000, 2004, "1")], torch.tensor([True]))
    assert metrics["early_stretches"] == 1.
    assert metrics["late_stretches"] == 2.
    assert metrics["early_eligible_tries"] == 0.
    assert metrics["late_eligible_tries"] == 1.
    assert metrics["late_zero_increment_share_a"] == 0.
    assert metrics["late_within_try_spearman"] != metrics["late_within_try_spearman"]


def test_wide_text_stretches_rank_across_the_early_and_late_cells():
    a = {1024: .25, 2100: 1., 3200: .5}
    b = {1024: .75, 2100: 0., 3200: .25}
    metrics = split_half(([a], [b]), [(4000, 4001, "1")], torch.tensor([True]))
    assert metrics["early_stretches"] == metrics["late_stretches"] == 1
    assert metrics["early_eligible_tries"] == metrics["late_eligible_tries"] == 0
    assert metrics["all_eligible_tries"] == metrics["all_defined_tries"] == 1
    assert metrics["all_within_try_spearman"] == pytest.approx(-1.)
