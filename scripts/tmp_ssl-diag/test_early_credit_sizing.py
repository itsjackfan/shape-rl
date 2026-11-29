"""Test how many sampled responses have rankable spans and how many continuation tokens their endpoints cost.
The fixtures also check how the number of draws per endpoint affects rank agreement and precision.
"""
import json
import sys

import numpy as np
import pandas as pd
import pytest

import early_credit_sizing as sizing
from credit_studies.yardstick import per_problem


def test_width_and_distance_change_which_chains_can_be_ranked():
    t = [256, 300, 768, 1280, 1792, 2304]
    frame = pd.DataFrame(dict(t=t, first=3328, T1=2200, trace_id="a", prompt_id="p"))
    finite = np.ones(len(t), bool)
    group, widths = sizing.geometry(frame, finite, 512, 0, sizing.FAR)
    assert group["p"][0].tolist() == [0, 2, 3, 4]
    assert widths == [512]*3
    frame["T1"] = 4000
    frame["first"] = 2816  # The last required endpoint lies exactly 1,024 tokens before the answer.
    assert sizing.geometry(frame, finite, 512, 0, sizing.FAR)[0] == {}


def test_rank_matches_yardstick_for_unequal_tries_ties_and_constant_reader():
    chains = [np.arange(4), np.arange(4, 10), np.arange(10, 15), np.arange(15, 19)]
    groups = list(zip([0, 0, 1, 1], chains))
    y = np.array([0, 1, 0, 0, 1, 2, 2, 4, 5, 2, 0, 8, 7, 7, 4, 1, 1, 1, 1.])
    readers = np.stack([np.arange(len(y))**2, y, y*0])
    a, b = (np.concatenate([g[sl] for g in chains]) for sl in (slice(None, -1), slice(1, None)))
    owners = np.repeat([0, 0, 1, 1], [3, 5, 4, 3])
    tries = np.repeat(np.arange(4), [3, 5, 4, 3])
    terms = sizing.rank_terms(groups, readers, y, 2)
    for i, reader in enumerate(readers):
        per = per_problem(reader[b]-reader[a], y[b]-y[a], owners, tries)
        ranks, counts = np.array(list(per.values())).T
        np.testing.assert_allclose(terms[:, i], ranks*counts)
        np.testing.assert_array_equal(terms[:, -1], counts)


def test_disjoint_fours_with_four_successes_at_every_point_are_opposite():
    rng = np.random.default_rng(741)
    y = np.tile([0, 1]*4, (50, 1))
    splits = [sizing.permuted_outcomes(y, rng) for _ in range(8)]
    groups = [[np.arange(i, i+10)] for i in range(0, 50, 10)]
    result = sizing.reliability(groups, splits, 50, 12)
    assert result["observed"][4]["rank"] == pytest.approx(-1)
    np.testing.assert_allclose(result["observed"][4]["ci95"], [-1, -1])
    assert np.isnan(result["spearman_brown"][32])
    assert sizing.spearman_brown(.5, 2) == pytest.approx(1/3)
    assert sizing.spearman_brown(.5, 16) == pytest.approx(.8)


def test_paired_precision_cancels_shared_reader_noise_and_reports_attenuation():
    rng = np.random.default_rng(3)
    probs = np.tile([0, .5, 1, .5, 0, .5], 12)
    y = rng.random((len(probs), 8)) < probs[:, None]
    splits = [sizing.permuted_outcomes(y, rng) for _ in range(4)]
    reader = y.mean(1)
    groups = [[np.arange(i, i+6)] for i in range(0, len(probs), 6)]
    readers = np.stack([reader, reader, -reader, reader*0, rng.normal(size=len(reader))])
    out = sizing.precision(groups, splits, readers, 64, 7)
    paired = [r for r in out["grid"] if r["metric"] == "ext_spr_s1 minus data_half_s1_u900_pinned"]
    assert {r["P"] for r in paired} == {3, 6, 9, 12}
    assert all(r["half_width"] == 0 for r in paired)
    assert any(r["half_width"] > 0 for r in out["grid"] if r["metric"] == "ext_spr_s1 minus ext_spr_s1:off")
    expected = {r["n"]: r for r in out["expected"] if r["reader"] == "ext_spr_s1"}
    assert expected[2]["same_tries_minus_n8"] < 0
    assert expected[8]["rank"] == pytest.approx(1)


def test_width_fit_and_resolution_use_the_measured_and_latent_scales():
    rows = [dict(P=p, n=n, half_width=.5*np.exp(1/n)/np.sqrt(p))
            for p in (8, 16, 32) for n in (2, 4, 8)]
    fit = sizing.fit_width(rows)
    assert fit["rmse"] < 1e-10
    result = sizing.project([("proxy", dict(problems=32, precision={"fits": {"delta": fit}},
                                            reliability={"observed": {4: {"rank": .5}}}))], 64, 16, "delta")
    assert result["observed_scale_half_width"] == pytest.approx(0.06653090)
    # With 64 problems and 16 draws the planted half-width is 0.5 * exp(1/16) / 8.
    assert result["latent_scale_mde80"] == pytest.approx(0.106324, rel=.001)


def test_sparse_design_report_names_the_proxy_and_its_answered_support(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(19)
    p = np.repeat(np.arange(9), 6)
    t = np.tile(256+np.arange(6)*11, 9)
    y = rng.integers(2, size=(len(t), 8))
    points = pd.DataFrame(dict(prompt_id=p, trace_id=p, g=0, t=t, first=4000, T1=3900, v_out=list(y)))
    tries = pd.DataFrame(dict(prompt_id=np.arange(9), g=0, cat=[0]*8+[-1], length=4300, T1=3900, t_written=4000))
    curve = sizing.binned_cost([2048], [100], [8])
    monkeypatch.setattr(sizing, "score_points", lambda which: (points, tries))
    monkeypatch.setattr(sizing, "saved_values", lambda *args: rng.normal(size=len(t)))
    monkeypatch.setattr(sizing, "cost_curve", lambda points: curve)
    monkeypatch.setattr(sizing, "training_tries", lambda: (tries, 9))
    output = tmp_path / "design.json"
    monkeypatch.setattr(sys, "argv", ["size", str(output), "--splits", "3", "--draws", "3",
                                      "--bootstrap", "32", "--design", "16", "1", "3", "8"])
    sizing.main()
    designs = json.loads(output.read_text())["designs"]
    estimate = next(r for r in designs if r["width"] == 512 and r["contrast"] == "ext_spr_s1 minus ext_spr_s1:off")
    assert estimate["calibration"] == "adjacent; 1 tries x 3 stretches"
    assert estimate["calibration_problems"] == 8
    assert np.isfinite(estimate["observed_scale_half_width"])
    assert estimate["total_tokens"] > estimate["continuation_tokens"]
    assert "latent_scale_mde80" in capsys.readouterr().out


def test_availability_counts_unanswered_and_short_tries_in_the_denominator():
    tries = pd.DataFrame(dict(prompt_id=["a", "a", "b", "c"], length=[4000, 4000, 4000, 900],
                              cat=[1, 1, -1, 1], T1=[3500, 3500, 4000, 800],
                              t_written=[2817, 2304, np.nan, -1]))
    rules = sizing.capacities(tries, 512)
    assert rules[sizing.FAR].tolist() == [3, 1, 0, 0]
    assert rules["first half of stored response, before any recorded answer"].tolist() == [3, 3, 3, 0]
    overall = next(row for row in sizing.availability(tries, rules[sizing.FAR]) if row["response_length"] == "all")
    assert overall["try_share_ge2"] == .25
    assert overall["problem_share_ge3"] == pytest.approx(1/3)


def test_token_cost_pays_for_recruitment_and_shared_endpoints_by_remaining_distance():
    curve = sizing.binned_cost([1500, 1800, 3000], [50, 100, 450], [3, 7, 10])
    tries = pd.DataFrame(dict(prompt_id=["a", "a", "b"], g=[0, 1, 0], length=[3000, 2500, 4000]))
    # Only the first response to a supplies three spans. Their four endpoints leave 2744, 2232, 1720 and 1208 tokens.
    cost = sizing.design_cost(tries, pd.Series([3, 2, 0]), curve, 10, 1, 3, 8, 512)
    assert cost["rollout_tokens"] == 95000
    assert cost["continuation_tokens"] == 9600
    assert cost["total_tokens"] == 104600
