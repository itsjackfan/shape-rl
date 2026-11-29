"""Test token advantage corrections from credit, the change in success probability between scored positions.
Synthetic responses have known value slopes and continuation grades at both ends of each span.

N points, S spans, J sampled responses (tries), T active tokens, P problems, R bootstrap draws."""
import sys
from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

from credit_studies.span_change import step_correction_error as analysis
from credit import evaluate
from credit_studies.span_change.step_correction_error import COUNTS, corrections, endpoint_values, mixed_tries, score, summarize
from test_carried_geometry_split import extraction


def development(count=5, noise=False):
    """Each problem has a correct and an incorrect response. Without noise both have values 1/2, 3/4 and 1/2."""
    rows, tries = [], []
    for p in range(count):
        for g in range(2):
            length = 10 + 2*g if noise else 10 + 2*(g+p)
            tries.append((p, g, g, 8, length, np.std([0, 1], ddof=1)))
            for t, correct in zip([1, 3, 5], [2, 3, 2]):
                a = b = correct
                if noise and t == 3:
                    a += (-1, 1)[p % 2]
                    b += (-1, 1)[(p // 2) % 2]
                outcomes = [1]*a + [-1]*(4-a) + [1]*b + [0]*(4-b)
                rows.append((p, g, f"{p}-{g}", t, 8, 7, (a+b)/8, outcomes))
    points = pd.DataFrame(rows, columns=["prompt_id", "g", "trace_id", "t", "T1", "first", "v", "v_out"])
    return points, pd.DataFrame(tries, columns=["prompt_id", "g", "y1", "T1", "E", "spread"])


def analyze(points, tries, read=None):
    a_S, b_S = spans = evaluate.spans(points, step=1)
    v_N = points.v.to_numpy()
    exact_S = v_N[b_S] - v_N[a_S]
    x_S = exact_S if read is None else read(points.iloc[a_S], exact_S)
    flat_S = np.zeros_like(exact_S)
    changes = {"frozen": (exact_S, exact_S), "read": (x_S, x_S), COUNTS: (flat_S, flat_S)}
    data = summarize(points, tries, spans, changes)
    data["primary"], data["primary_rule"] = analysis.primary_tries(data, 1)
    return data, score(data, "frozen")


def result(table, metric, reader="read", baseline="", cell="all active", grade="all", population=analysis.POPULATIONS[0]):
    rows = table[(table.reader == reader) & (table.metric == metric) & (table.cell == cell)
                 & (table.baseline == baseline) & (table.grade == grade) & (table.population == population)]
    if reader != "target":
        rows = rows[(rows["values"] == "real") & (rows.rule == "pilot")]
    return rows.iloc[0]


def planted_y(length):
    slope_T = np.zeros(length)
    slope_T[1:3], slope_T[3:5] = .125, -.125
    return .1 * length * slope_T / (np.std([0., 1.], ddof=1) + 1e-4)


def test_exact_reader_removes_all_zero_baseline_error_with_equal_try_weight():
    points, tries = development()
    data, table = analyze(points, tries)
    mse_J = np.array([np.mean(planted_y(length)**2) for length in tries.E])
    gain = result(table, "MSE reduction", baseline="zero")
    assert gain.estimate == pytest.approx(mse_J.mean())
    assert result(table, "signed cosine").estimate == pytest.approx(1)
    assert result(table, "corrected cosine").estimate == pytest.approx(1)
    assert result(table, "MSE reduction", baseline="unscaled frozen").estimate == 0
    boot_RP = evaluate._bootstrap(np.unique(data["problem"]))
    means_R = mse_J.reshape(-1, 2).mean(1)[boot_RP].mean(1)
    np.testing.assert_allclose([gain.low95, gain.high95], np.percentile(means_R, [2.5, 97.5]))


def test_common_downward_drift_preserves_rank_but_transfers_credit_to_the_box():
    points, tries = development()
    # A drop of 0.4 across each two-token span subtracts 0.2 from both slopes, preserving their order.
    data, table = analyze(points, tries, lambda starts, dy: dy - .4)
    changes = np.array([[.25, -.25], [.25-.4, -.25-.4]])
    exact, drift = corrections(changes, np.array([2, 2]), 10, data["spread"][0], False)
    np.testing.assert_array_equal(exact[:2].argsort(), drift[:2].argsort())
    assert result(table, "MSE reduction", baseline="zero").estimate < 0
    for grade in ("0", "1"):
        box = result(table, "signed transfer", cell="box", grade=grade)
        assert box.estimate == pytest.approx(.08 / (data["spread"][0] + 1e-4))
        assert result(table, "signed transfer", "target", cell="box", grade=grade).estimate == 0


def test_support_only_conserves_credit_including_flat_stretches():
    widths = np.array([2, 3])
    coef = corrections(np.array([[.5, 0.]]), widths, 12, .5, True)[0]
    # The five supported tokens share a total change of 0.5, so subtract 0.1 even on the flat span.
    expected = .1 * 12 / .5001 * np.array([.25 - .1, -.1, 0, 0])
    np.testing.assert_allclose(coef, expected)
    np.testing.assert_array_equal(coef[-2:], 0)
    assert coef[:2] @ widths == pytest.approx(0)


def test_missing_middle_point_and_box_start_break_stretches():
    points, tries = development()
    points.loc[(points.prompt_id == 0) & (points.g == 0) & (points.t == 3), "v"] = np.nan
    points.loc[(points.prompt_id == 0) & (points.g == 1) & (points.t == 5), "t"] = 8
    points = points[~((points.prompt_id == 1) & (points.g == 0))].reset_index(drop=True)
    data, _ = analyze(points, tries)
    np.testing.assert_array_equal(data["tokens"][:3, :4], [[10, 0, 8, 2], [12, 2, 6, 4], [12, 0, 8, 4]])


def test_every_primary_cell_excludes_tries_without_a_shared_stretch():
    points, tries = development()
    def partial_reader(starts, change):
        return np.where(starts.trace_id.isin(["0-0", "0-1", "1-0"]), np.nan, change)

    data, table = analyze(points, tries, partial_reader)
    supported = np.arange(len(tries)) >= 3
    gains = [np.mean(planted_y(length)**2) for length in tries.E[supported]]
    for population, keep in zip(analysis.POPULATIONS, (supported, np.ones(len(tries), bool))):
        rows = table.loc[table.population == population]
        for (cell, grade), block in rows.groupby(["cell", "grade"]):
            eligible = keep if grade == "all" else keep & (tries.y1 == int(grade))
            tokens = data["tokens"][:, analysis.CELLS.index(cell)]
            present = eligible & (tokens > 0)
            expected = [tries.prompt_id[present].nunique(), present.sum(), tokens[eligible].sum()]
            assert block[["problems", "tries", "tokens"]].drop_duplicates().values.tolist() == [expected]
        gain = result(table, "MSE reduction", baseline="zero", population=population)
        assert gain.estimate == pytest.approx(sum(gains) / keep.sum())


def test_cross_fitting_both_readers_cancels_a_difference_in_scale_in_every_draw():
    _, table = analyze(*development(), lambda starts, dy: 2 * dy)
    metric = "cross-fit MSE reduction"
    for baseline in ("cross-fit reader real pilot", "cross-fit frozen"):
        row = result(table, metric, baseline=baseline)
        np.testing.assert_array_equal(row[analysis.INTERVAL].to_numpy(float), [0, 0, 0])
    assert result(table, metric, baseline="unscaled reader real pilot").estimate > 0


def test_mixed_groups_use_corrected_box_ends_and_full_unboxed_responses(monkeypatch):
    meta = pd.DataFrame({"prompt_id": ["p", "p", "q", "q"], "g": [0, 1, 0, 1], "y1": [True, False, True, True]})
    bounds = meta.drop(columns="y1").assign(T1=4, E=6, n_resp=10, has_box=[True, False, True, True])
    flags = pd.DataFrame([dict(where="bench", prompt_id="p", g=0, T1_new=5, E_new=8)])
    tables = {"bench_meta.parquet": bounds, "flags.parquet": flags}
    monkeypatch.setattr(pd, "read_parquet", lambda path, **kwargs: tables[path.name])
    tries = mixed_tries(meta)
    assert tries.prompt_id.tolist() == ["p", "p"]
    np.testing.assert_array_equal(tries[["T1", "E"]], [[5, 8], [10, 10]])
    np.testing.assert_allclose(tries.spread, 1 / np.sqrt(2))


@pytest.mark.parametrize("position_weight", [0., .2])
def test_held_position_keeps_the_end_query_and_peers(position_weight):
    t_N = np.array([3, 5, 9])
    def reader(peer):
        return lambda query, t: query**2 + 3*peer + position_weight*t
    a_S, b_S = np.array([0, 1]), np.array([1, 2])
    own, end = endpoint_values(((i, reader(i)) for i in range(3)), t_N, a_S, b_S)
    np.testing.assert_allclose(end - own[a_S], [4, 6])
    np.testing.assert_allclose(own[b_S] - end, position_weight * (t_N[b_S] - t_N[a_S]))


def test_half_cross_product_recovers_planted_signal_energy():
    points, tries = development(count=8, noise=True)
    _, table = analyze(points, tries)
    energy = result(table, "signal energy", "target")
    truth = np.mean([np.mean(planted_y(length)**2) for length in tries.E])
    assert energy.estimate == pytest.approx(truth)
    assert 0 < result(table, "half cosine", "target").estimate < 1
    assert energy.low95 == 0
    assert np.isnan(result(table, "corrected cosine").estimate)
    assert result(table, analysis.SHARE)[analysis.INTERVAL].isna().all()


def test_signal_share_uses_the_paired_cross_fitted_gain_and_half_split_energy():
    points, tries = development()
    # At the middle point six of eight continuations succeed. In the second half, two of four succeed at every point.
    noisy = (points.prompt_id == 0) & (points.t == 3)
    for row in points.index[noisy]:
        points.at[row, "v_out"] = [1, 1, 1, 1, 1, 1, 0, 0]
    data, table = analyze(points, tries, lambda starts, dy: 2 * dy)
    power = np.array([np.mean(planted_y(length)**2) for length in tries.E]).reshape(-1, 2).mean(1)
    signal = power.copy()
    signal[0] = 0
    draws = evaluate._bootstrap(np.unique(data["problem"]))
    denom = signal[draws].sum(1)
    gains = power[draws].sum(1)
    # When every draw selects the same problem, holding it out leaves no observations for fitting.
    gains[np.ptp(draws, axis=1) == 0] = 0
    expected = np.percentile(gains[denom > 0] / denom[denom > 0], [2.5, 97.5])
    share = result(table, analysis.SHARE)
    assert share.estimate == pytest.approx(power.sum() / signal.sum())
    np.testing.assert_allclose([share.low95, share.high95], expected)


def test_calibration_uses_only_other_problems_and_applies_one_scale_to_the_whole_try():
    points, tries = development()
    factor_J = 1 + tries.prompt_id.to_numpy()
    data, table = analyze(points, tries, lambda starts, dy: (1 + starts.prompt_id.to_numpy()) * dy)
    yy_J = np.array([np.mean(planted_y(length)**2) for length in tries.E])
    gain_J = np.empty(len(tries))
    for i, fold in enumerate(data["primary_fold"]):
        train = data["primary_fold"] != fold
        alpha = np.sum((factor_J*yy_J)[train]) / np.sum((factor_J**2*yy_J)[train])
        gain_J[i] = yy_J[i] * (1 - (alpha*factor_J[i] - 1)**2)
    gain = result(table, "cross-fit MSE reduction", baseline="zero")
    assert gain.estimate == pytest.approx(gain_J.mean())


@pytest.fixture
def archived_reader(tmp_path):
    points, meta, states, readout = extraction(problems=2)
    readout["params"][[1, 3, 5]] = 0
    points["v_out"] = [([1]*(i % 5) + [-1]*(4 - i % 5))*2 for i in range(len(points))]
    points["v"] = [np.mean(np.asarray(out) == 1) for out in points.v_out]
    points["T1"], points["first"] = 2048, 1024

    (tmp_path / "v2").mkdir()
    torch.save(readout, tmp_path / "v2/readout0.pt")
    np.savez(tmp_path / "states_old_0.npz", **states)
    checkpoint = {"readout": torch.from_numpy(readout["params"])}
    real_N = evaluate._values(points, meta, states, readout, checkpoint, "old")["off"]
    coords = dict(keys=points.trace_id, t=points.t)
    archived_N = real_N.astype(float) + np.where(points.t % 512 == 0, 8e-7, -8e-7)
    np.savez(tmp_path / "score_old.values.npz", **coords, off=archived_N)

    counts_path = tmp_path / analysis.SAVED[COUNTS].relative_to(analysis.ADAPTER)
    counts_path.parent.mkdir(parents=True)
    np.savez(counts_path, **coords, off=np.zeros(len(points)))
    return points, meta, real_N, archived_N


def test_real_changes_use_the_archive_and_held_changes_use_the_reconstructed_start(tmp_path, archived_reader):
    points, meta, real_N, archived_N = archived_reader
    spans = analysis.chain_spans(points, 1)
    a, b = spans
    real, held = analysis.read_changes(points, meta, spans, [("frozen", ".", "off")], tmp_path)["frozen"]
    np.testing.assert_array_equal(real, archived_N[b] - archived_N[a])
    np.testing.assert_allclose(held, real_N[b] - real_N[a], rtol=0, atol=1e-7)


def test_command_writes_paired_scores_only_after_archive_agreement(tmp_path, monkeypatch, capsys, archived_reader):
    points, meta, real_N, _ = archived_reader
    tries = meta.assign(T1=2048, E=2050, spread=meta.y1.std())
    monkeypatch.setattr(analysis, "score_points", lambda which: (points, meta))
    monkeypatch.setattr(analysis, "mixed_tries", lambda grades: tries)
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["step_correction_error.py", "--adapter", str(tmp_path),
                                     "--output-dir", str(output), "--reader", "frozen", ".", "off", "--step", "2"])
    analysis.main()
    table = pd.read_csv(output / "step_correction_error.tsv", sep="\t")
    with np.load(output / "step_correction_error.npz") as data:
        assert data["tokens"][:, 0].sum() == tries.E.sum()
        shares = table[table.metric == analysis.SHARE].set_index(["population", "cell", "reader", "values", "rule"])
        keys = [(p, c, *v) for p, c, v in product(data["population"], data["cell"], data["variant"])]
        np.testing.assert_allclose(data["signal_share"].reshape(-1, 3), shares.loc[keys, data["statistic"]])
    assert set(table.reader) == {"frozen", COUNTS, "zero", "target"}
    header = capsys.readouterr().out
    assert "8 tries (at least 1 shared stretch(es)) from 2 problems" in header
    assert "mean shared stretch width 512 tokens" in header
    assert "cross-fit signal share [95% interval]" in header

    np.savez(tmp_path / "score_old.values.npz", keys=points.trace_id, t=points.t, off=real_N + .01)
    with pytest.raises(AssertionError, match="endpoint values differ"):
        analysis.main()


def test_longer_stretches_are_disjoint_chains_of_every_step_th_point():
    points = pd.DataFrame({"trace_id": ["a"]*5 + ["b"]*2, "t": [40, 10, 20, 30, 50, 7, 3]})
    a_S, b_S = analysis.chain_spans(points.set_index("t", drop=False).rename_axis("token"), 2)
    assert list(zip(points.t[a_S], points.t[b_S])) == [(10, 30), (30, 50)]
    a_S, b_S = analysis.chain_spans(points, 2, offset=1)
    assert list(zip(points.t[a_S], points.t[b_S])) == [(20, 40)]
    adjacent = analysis.chain_spans(points, 1)
    assert [tuple(map(list, adjacent))] == [tuple(map(list, evaluate.spans(points, step=1)))]


def test_primary_tries_need_enough_stretches_here_and_membership_in_the_earlier_run(tmp_path):
    data = dict(problem=np.array(["p", "p", "q", "q"]), g=np.array([0, 1, 0, 1]), shared_stretches=np.array([3, 1, 2, 0]))
    keep_J, _ = analysis.primary_tries(data, 2)
    assert keep_J.tolist() == [True, False, True, False]
    np.savez(tmp_path / "earlier.npz", problem=data["problem"], g=data["g"], primary=np.array([False, True, True, True]))
    keep_J, rule = analysis.primary_tries(data, 1, tmp_path / "earlier.npz")
    assert keep_J.tolist() == [False, True, True, False] and tmp_path.name in rule
