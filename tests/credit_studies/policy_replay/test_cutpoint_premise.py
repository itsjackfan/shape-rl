"""Test whether low-probability emitted tokens mark changes in the chance of a correct answer.
The fixtures use two sets of continuation outcomes to estimate squared changes between scored positions.
"""
import json

import numpy as np
import pandas as pd
import pytest

from credit_studies.policy_replay import cutpoint_premise as cp


def test_three_action_covariance_keeps_negative_noise_and_cap():
    first = [1]*4 + [-1]*4
    second = [-1]*4 + [1]*4
    q = np.array([[first, second, second]])
    v = np.array([second])
    terms = cp.choice_terms(v, q, np.log([[.7, .15, .05]]))
    # The halves give opposite action outcomes, so covariance is -p(1-p). The first action has p = 1/3 or 0.7/0.9.
    assert terms["covered_mass"][0] == pytest.approx(.9)
    assert terms["three_action_variance"][0] == pytest.approx(-2/9)
    assert terms["covered_policy_variance"][0] == pytest.approx(-14/81)
    assert terms["emitted_step_squared"][0] == -1


def synthetic():
    groups, archive = [], {}
    for i, length in enumerate([20, 12300, 13200]):
        name = f"try{i}"
        lp = np.log(np.where(np.arange(length) % 5 == 2, .5, .95))
        t = np.linspace(1, length-2, 16).astype(int)
        v = [np.roll(np.arange(8), j) < j%9 for j in range(16)]
        q = [np.tile(np.roll(x, 1), 3) for x in v]
        probs = [np.log([np.exp(lp[u]), .03, .01]) for u in t]
        frame = pd.DataFrame(dict(trace_id=name, prompt_id=f"p{i}", t=t,
                                  kind=["entropy"]*8 + ["random"]*8, trace_len=length,
                                  prompt_len=20, T1=length-4, first=length-2, cat=0,
                                  entropy=np.linspace(.01, 1, 16), v_out=v, q_out=q,
                                  action_logprobs=probs, logprob_prev=lp[t-1]))
        groups.append(frame)
        archive[name] = lp
    return pd.concat(groups, ignore_index=True), archive


def test_two_stage_sampling_recovers_remaining_population():
    raw, _ = synthetic()
    points = cp.measured_points(raw)
    long = points[points.trace_id.eq("try1")]
    assert long[long.kind == "entropy"].weight.sum() == 8
    assert long[long.kind == "random"].weight.sum() == 12300-2-8
    incomplete = cp.measured_points(raw.iloc[:-1])
    assert incomplete[incomplete.trace_id.eq("try2")].weight.isna().all()


def test_stretch_counts_use_emitted_tokens_in_half_open_span():
    raw, archive = synthetic()
    points = cp.measured_points(raw)
    g = points[points.trace_id == "try0"].iloc[[0, 4]].copy()
    g["va"], g["vb"] = [0., .5], [.75, .5]
    # Tokens 1 through 4 lie in the span [1, 5). Only token 2 has low probability, so neither edge detects the cut.
    spans, counts = cp.trace_geometry(g, archive["try0"])
    s = spans.iloc[0]
    assert (s.length, s.cuts, s.proxy) == (4, 1, 0)
    assert (s.squared, s.abs_lower, s.abs_upper) == (-.125, -.375, .125)
    assert (counts["flipped"], counts["previous_flipped"]) == (0, 0)
    adjacent = points[points.trace_id == "try0"].iloc[:3]
    spans, _ = cp.trace_geometry(adjacent, archive["try0"])
    assert spans.cuts.tolist() == [0, 1]


def test_conditional_length_slope_removes_cut_count_effect_and_try_intercept():
    spans = pd.DataFrame(dict(trace_id=np.repeat(["a", "b"], 4), prompt_id=np.repeat(["x", "y"], 4),
                              length=[100, 200, 300, 400]*2, cuts=[0, 10, 0, 20]*2))
    spans["squared"] = spans.cuts/10 + np.repeat([2., 5.], 4)
    boot = cp.ProblemBootstrap(spans.prompt_id, 12, 4)
    fits = cp.slopes(spans, ["length", "cuts"], boot)
    np.testing.assert_allclose(fits["length"]["ci95"], [0, 0], atol=1e-12)
    np.testing.assert_allclose(fits["cuts"]["ci95"], [1, 1])


def test_ranks_compare_changes_within_arm_and_keep_blind_cutpoints():
    rows = [(i, True, True, i, i) for i in range(3)]
    assert cp.paired_ranks(rows, np.random.default_rng(0)) == pytest.approx((1, 1))
    rows = [(i, True, True, i, 1.) for i in range(3)]
    assert np.isnan(cp.paired_ranks(rows, np.random.default_rng(0))).all()


def test_partition_shares_endpoints_and_keeps_nonempty_tail():
    tries = pd.DataFrame(dict(prompt_id=["x", "y"], early_tokens=[45, 55], early_cuts=[5, 5],
                              last_early_token_cut=[True, False]))
    boot = cp.ProblemBootstrap(tries.prompt_id, 8, 1)
    plan = cp.partition_cost(tries, boot)
    assert plan["suffix_draws_if_measuring_all_endpoints_at_8"]["every_5_cuts"] == 8*(2+3)


def test_report_serializes_empty_rank_cells_and_replays_the_development_census():
    raw, archive = synthetic()
    result = cp.analyze(raw, archive, 20, 4)
    json.dumps(result, allow_nan=False)
    assert result["tries"] == 3
    assert result["adjacent_spans"] == 45
    assert result["matched_rank_planning"]["exact_1024"]["rank"]["difference"]["estimate"] is None
    # Every fifth token has low probability, giving 4 of 18, 2,460 of 12,298 and 2,640 of 13,198 interior tokens.
    assert result["replay"]["eligible_token_share"]["estimate"] == pytest.approx(5104/25514)
    by_selection = result["points_by_selection"]
    assert by_selection["entropy"]["rows"] == by_selection["random"]["rows"] == 24
    assert len(by_selection["entropy_bins"]) == len(by_selection["emitted_p_bins"]) == 4
