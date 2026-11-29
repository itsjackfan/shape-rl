"""Test how credit estimated from sampled continuations affects policy-gradient weights, signal and variance.
Credit is the change in the chance of a correct answer between two scored positions.

P problems, D gradient sketch buckets, J intervals, K stored segments.
"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from credit_studies.policy_replay.replay_credit import Rule, Segments
from credit_studies.policy_replay.residual_estimator_sim import two_futures
from credit_studies.policy_replay.replay_sampled_credit import (
    aggregate_slopes, analyze, conserved, noisy_statistics, sampled_rows, slope_numerators,
)


def test_residual_two_futures_is_exactly_centered():
    assert two_futures() == {"eventual_box_mean": -.5, "fixed_512_mean": 0., "fixed_512_tries": 32.}


def test_conserved_replay_preserves_try_mean_and_exact_grid_support():
    spans = Segments(np.array([0, 256, 512, 640]), 600, 640,
                     np.array([0, 1, 2]), np.array([256, 256, 128]),
                     np.array([256, 256, 128]), np.ones(3, dtype=bool))
    coefficients, support = conserved(np.array([.25, .75]), spans, .5, .4999, .25)
    # Only [256, 512) has two measured endpoints. The weight changes sum to 256 * 0.375 - 384 * 0.25 = 0.
    np.testing.assert_allclose(coefficients, [.25, .875, .25])
    assert support == 256
    assert coefficients @ spans.loss_J / spans.end == pytest.approx(.5)


def test_sampling_noise_stays_in_variance():
    row = SimpleNamespace(first_PD=torch.tensor([[1.], [-1.]]),
                          second_PD=torch.tensor([[-1.], [1.]]))
    first, second, mean = noisy_statistics(row, np.ones((1, 2)))
    np.testing.assert_array_equal(first, [2.])
    np.testing.assert_array_equal(second, [2.])
    np.testing.assert_array_equal(mean, [2.])


def test_historical_grid_uses_real_span_width_and_reports_support():
    edges = np.r_[0, np.arange(100, 3200, 200), 3300]
    widths = np.diff(edges)
    spans = Segments(edges, 3200, 3300, np.arange(17), widths, widths, np.zeros(17, bool))
    outcomes = np.ones((16, 8))
    outcomes[0] = 0
    trace = SimpleNamespace(g=SimpleNamespace(iloc=[0]), v_out=outcomes)
    rows = {row.name: row for row in sampled_rows(trace, spans, np.array([0., 1.]))}
    literal = rows["sampled_n4_conserved_w0.1"]
    transferred = rows["sampled_n4_conserved_historical_grid_w0.1"]
    scale = 1 / (np.sqrt(.5) + 1e-4)
    expected = np.full(17, -.1)
    expected[1] = 1.55
    np.testing.assert_allclose((transferred.first_K - literal.first_K) * 3300 / scale, expected)
    assert literal.support == 0 and transferred.support == 3000
    assert rows["sampled_n4_td"].support == 3000


def test_both_slope_conventions_weight_each_try_before_prompt_sum():
    rows = [Rule("legacy_measured_full", "historical_token_sum",
                 np.array([0., 11., 13.]), np.array([0., 17., 19.])),
            Rule("plain", "rules", np.array([0., 1., 1.])),
            Rule("sampled_n4_td", "alternative_rules",
                 np.array([0., 2., 3.]), np.array([0., 5., 7.]))]
    by_trace = {"short": slope_numerators(rows, 2), "long": slope_numerators(rows, 5)}
    audit = [{"tries": [{"trace_id": "short", "stratum_weight": 3},
                         {"trace_id": "long", "stratum_weight": 2}]}]
    totals = {name: SimpleNamespace() for name in ("plain", "sampled_n4_td")}
    aggregate_slopes(totals, audit, by_trace)
    expected = {
        "plain": [180., 120., 576., 384.],
        "sampled_n4_td": [455., 730., 1456., 2336.],
    }
    keys = ["loss_weighted_first_four", "loss_weighted_second_four",
            "historical_first_four", "historical_second_four"]
    for name, values in expected.items():
        np.testing.assert_array_equal([totals[name].slopes[key][0] for key in keys], values)


def test_report_has_distinct_conventions_and_paired_differences():
    gradient = torch.tensor([[-1.], [0.], [1.]])
    plain_slopes = {f"{convention}_{half}": np.ones(3)
                    for convention in ("historical", "loss_weighted")
                    for half in ("first_four", "second_four")}
    slopes = {"historical_first_four": np.array([1., 2., 3.]),
              "historical_second_four": np.array([2., 4., 6.]),
              "loss_weighted_first_four": np.array([1., 1., 1.]),
              "loss_weighted_second_four": np.array([3., 3., 3.])}
    totals = {"plain": SimpleNamespace(first_PD=gradient, slopes=plain_slopes),
              "sampled_n4_td": SimpleNamespace(first_PD=gradient, second_PD=gradient, slopes=slopes)}
    draws = np.array([[1, 1, 1], [2, 1, 0], [0, 1, 2]])
    rows, differences = analyze(totals, np.ones(3), draws)
    rule = rows["sampled_n4_td"]
    for convention, expected in (("historical", [2., 4., 3.]),
                                 ("loss_weighted", [1., 3., 2.])):
        for half, value in zip(("first_four", "second_four", "mean_of_n4_realizations"), expected):
            assert rule[convention][half]["signed_slope"]["value"] == value
            assert rule[convention][half]["efficiency"]["value"] == value ** 2
    paired = differences["plain_minus_sampled_n4_td"]["metrics"]
    first = paired["historical"]["first_four"]["efficiency"]
    assert first["value"] == -3.
    np.testing.assert_allclose(first["ci95"], [-269 / 45, -41 / 45])
    assert paired["loss_weighted"]["first_four"]["efficiency"]["ci95"] == [0., 0.]
