"""Hand-built probability changes and coverage examples for the scorer."""
import gzip
import json
import sys

import pytest

from early_credit_score import identity, load_dataset, main, score


def record(name, probabilities, first=100):
    points = []
    for t, successes in enumerate(probabilities):
        half = [1] * successes + [0] * (4 - successes)
        points.append(dict(t=t, kind="paragraph", draws=[dict(index=i, half=int(i >= 4), seed=i, outcome=x, length=1, finish_reason="stop")
                                                       for i, x in enumerate(half + half)]))
    return dict(prompt_id=name, try_index=0, token_hash=name, complete=True,
                first_box_start=first, first_written_start=first, answer_paragraph_start=first,
                config=dict(draws=8, rule="paragraph", include_empty=True),
                prefixes=points, stretches=[dict(start=t, end=t+1, line_end=t+1, kind="paragraph")
                                           for t in range(len(points)-1)])


def values(records, sign=1):
    return {identity(r, p["t"]): sign * sum(d["outcome"] for d in p["draws"]) / len(p["draws"])
            for r in records for p in r["prefixes"]}


def primary(result):
    return result["cells"]["primary_single_stretches"]


def test_known_rank_and_paired_bootstrap_use_same_problems():
    records = [record("a", [0, 1, 4, 2]), record("b", [2, 4, 0, 1])]
    result = primary(score(records, {"correct": values(records), "opposite": values(records, -1)},
                           dict(bootstrap=32)))
    assert result["rows"]["correct"]["rank"]["value"] == pytest.approx(1)
    assert result["rows"]["opposite"]["rank"]["value"] == pytest.approx(-1)
    assert result["rows"]["length"]["rank"]["value"] == 0
    assert result["rows"]["reference_halves"]["rank"]["value"] == pytest.approx(1)
    difference = result["paired_differences"]["correct minus opposite"]["rank"]
    assert difference["value"] == pytest.approx(2)
    assert difference["ci95"] == pytest.approx([2, 2])


def test_opposite_orderings_are_aggregated_after_ranking_inside_each_try():
    records = [record("a", [0, 1, 4, 2]), record("b", [2, 4, 3, 0, 1])]
    levels = ([0, .2, .6, .4], [.5, .2, .3, .5, .4])
    reader = {identity(r, t): v for r, series in zip(records, levels) for t, v in enumerate(series)}
    # The three stretches in A agree perfectly. The four in B reverse the order.
    for weights, expected in [("stretches", -1 / 7), ("problems", 0)]:
        cell = primary(score(records, {"reader": reader}, dict(weighting=weights, bootstrap=32)))
        assert cell["rows"]["reader"]["rank"]["value"] == pytest.approx(expected, abs=1e-12)


def test_zero_one_two_stretches_keep_coverage_and_auxiliary_scores():
    records = [record("zero", [0]), record("one", [0, 2]), record("two", [0, 1, 4])]
    result = primary(score(records, {"correct": values(records)}, dict(bootstrap=16)))
    row = result["rows"]["correct"]
    assert result["geometry_coverage"] == {"0": 1, "1": 1, "2": 1}
    assert row["rank"]["value"] is None
    assert row["single_mse"]["value"] == 0
    assert row["pair_accuracy"]["value"] == 1
    assert row["coverage"]["zero"] == 1
    assert result["rows"]["length"]["pair_accuracy"]["value"] == .5


def test_measured_ties_are_reported_and_do_not_create_rank():
    records = [record("three", [1, 1, 1, 1]), record("two", [0, 1, 2])]
    result = primary(score(records, config=dict(bootstrap=8)))
    row = result["rows"]["length"]
    assert row["rank"]["value"] is None
    assert row["pair_accuracy"]["value"] is None
    assert row["coverage"]["measured_constant"] == 1
    assert row["coverage"]["measured_pair_ties"] == 1


def test_early_boundary_no_answer_and_disjoint_pairs():
    records = [record("a", [0, 1, 4, 2, 3, 0, 4], first=8), record("no_box", [0, 1, 2], first=None)]
    result = score(records, config=dict(bootstrap=8))
    assert primary(result)["geometry_coverage"] == {"0": 1, "4": 1}
    pairs = result["cells"]["primary_adjacent_pairs"]
    assert pairs["geometry_coverage"] == {"0": 1, "2": 1}
    records[0]["answer_paragraph_start"] = 2
    assert primary(score(records, config=dict(bootstrap=8)))["geometry_coverage"] == {"0": 1, "2": 1}


def test_missing_reader_endpoint_drops_whole_try_on_common_support():
    records = [record("a", [0, 1, 4, 2]), record("b", [2, 4, 0, 1])]
    full = values(records)
    partial = full.copy()
    partial.pop(identity(records[0], 3))
    cell = primary(score(records, {"full": full, "partial": partial}, dict(bootstrap=8)))
    assert cell["missing_reader_problems"] == 1
    assert cell["rows"]["full"]["rank"]["problems"] == 1
    assert cell["rows"]["partial"]["coverage"]["two"] == 0
    assert cell["rows"]["reference_halves"]["rank"]["problems"] == 2


def test_control_uses_common_starts_with_width_and_early_limits():
    r = record("a", [0, 1, 4, 2], first=6)
    r["stretches"][1]["line_end"] = 3
    result = score([r], config=dict(bootstrap=8, control_tolerance=.25))
    assert result["cells"]["matched_paragraph_single_stretches"]["geometry_coverage"] == {"2": 1}
    assert result["cells"]["matched_line_single_stretches"]["geometry_coverage"] == {"2": 1}


def test_identity_and_partial_draw_errors_are_explicit():
    r = record("a", [0, 1])
    wrong = values([r])
    wrong[("other", 0, "a", 1)] = 0
    with pytest.raises(ValueError, match="outside"):
        score([r], {"reader": wrong})
    r["prefixes"][0]["draws"].pop()
    with pytest.raises(ValueError, match="draw indices"):
        score([r])


def test_loader_requires_every_manifest_problem_and_completed_record(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(selected_ids=["a", "b"])))
    (tmp_path / "records" / "a").mkdir(parents=True, exist_ok=True)
    with gzip.open(tmp_path / "records" / "a" / "a.json.gz", "wt") as handle:
        json.dump(dict(record("a", [0]), prompt_ids=[1], token_ids=[2], sibling_token_ids={"1": [3]}), handle)
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path, restart_checks_only=True)
    (tmp_path / "manifest.json").write_text(json.dumps(dict(selected_ids=["a"])))
    compact = load_dataset(tmp_path, restart_checks_only=True)[0]
    assert compact["prompt_id"] == "a"
    assert not {"prompt_ids", "token_ids", "sibling_token_ids"} & compact.keys()
    (tmp_path / "records" / "a").mkdir(parents=True, exist_ok=True)
    with gzip.open(tmp_path / "records" / "a" / "a.json.gz", "wt") as handle:
        json.dump(dict(record("a", [0]), complete=False), handle)
    with pytest.raises(ValueError, match="Incomplete"):
        load_dataset(tmp_path, restart_checks_only=True)


@pytest.mark.parametrize("fields", [
    dict(engine_smoke=False, role_file_used=True, permitted_scoring="restart_checks_only"),
    dict(engine_smoke=False, role_file_used=False, permitted_scoring="evaluation"),
    {},
    dict(engine_smoke=True, role_file_used=True, permitted_scoring="evaluation"),
], ids=["restart-only", "no-role-file", "legacy", "engine-smoke"])
def test_restricted_dataset_only_reports_restart_checks(tmp_path, monkeypatch, fields):
    (tmp_path / "manifest.json").write_text(json.dumps(dict(selected_ids=["a"], **fields)))
    directory = tmp_path / "records" / "a"
    directory.mkdir(parents=True)
    row = record("a", [1, 2])
    row["saved_try_outcomes"] = [0] * 8
    with gzip.open(directory / "a.json.gz", "wt") as handle:
        json.dump(row, handle)

    output = tmp_path / "report.json"
    args = ["score", "--dataset", str(tmp_path), "--output", str(output), "--bootstrap", "8"]
    for flags in ([], ["--coverage-only"], ["--values", "reader=unused.csv"]):
        monkeypatch.setattr(sys, "argv", args + flags)
        with pytest.raises(ValueError, match="--restart-checks-only"):
            main()
        assert not output.exists()

    monkeypatch.setattr(sys, "argv", args + ["--restart-checks-only"])
    main()
    result = json.loads(output.read_text())
    assert result["acceptance"]["empty_draws_minus_saved_tries"]["value"] == .25
    assert not {"cells", "coverage_by_rule", "descriptive", "paragraph_minus_line"} & result.keys()


def test_unsampled_empty_prefix_preserves_geometry_and_pair_origin():
    r = record("a", [0, 1, 4, 2, 3])
    r["config"]["include_empty"] = False
    r["prefixes"] = r["prefixes"][1:]
    result = score([r], config=dict(bootstrap=8))
    assert primary(result)["geometry_coverage"] == {"4": 1}
    assert primary(result)["unmeasured_stretches"] == 1
    assert primary(result)["rows"]["length"]["coverage"]["three_or_more"] == 1
    pairs = result["cells"]["primary_adjacent_pairs"]
    assert pairs["geometry_coverage"] == {"2": 1}
    assert pairs["rows"]["length"]["coverage"]["one"] == 1


def test_draw_indices_define_halves_independent_of_storage_order():
    r = record("a", [0, 1, 4, 2])
    for p in r["prefixes"]:
        p["draws"].reverse()
    assert primary(score([r], config=dict(bootstrap=8)))["rows"]["reference_halves"]["rank"]["value"] == pytest.approx(1)
    r["prefixes"][0]["draws"][0]["half"] = 0
    with pytest.raises(ValueError, match="fixed index"):
        score([r])


def test_constant_half_has_no_reference_rank_and_line_design_has_no_paragraph_control():
    r = record("a", [0, 1, 4, 2])
    for p in r["prefixes"]:
        for draw in p["draws"][:4]:
            draw["outcome"] = 0
    result = score([r], config=dict(bootstrap=8))
    reference = primary(result)["rows"]["reference_halves"]
    assert reference["rank"]["value"] is None
    assert reference["coverage"]["prediction_constant"] == 1
    r["config"]["rule"] = "line"
    result = score([r], config=dict(bootstrap=8))
    assert not result["paragraph_control_available"]
    assert "matched_paragraph_single_stretches" not in result["cells"]


def test_six_draws_preserve_equal_count_changes_without_roundoff_order():
    r = record("a", [0, 1, 2, 3])
    r["config"]["draws"] = 6
    for point, successes in zip(r["prefixes"], [0, 1, 2, 3]):
        half = [1] * successes + [0] * (3 - successes)
        point["draws"] = [dict(index=i, half=int(i >= 3), seed=i, outcome=x, length=1, finish_reason="stop")
                          for i, x in enumerate(half + half)]
    result = primary(score([r], config=dict(bootstrap=8)))
    assert result["rows"]["length"]["rank"]["value"] is None
    assert result["rows"]["reference_halves"]["rank"]["value"] is None
    assert result["rows"]["length"]["coverage"]["measured_constant"] == 1
    r["stretches"] = r["stretches"][:2]
    result = primary(score([r], config=dict(bootstrap=8)))
    assert result["rows"]["length"]["pair_accuracy"]["value"] is None
    assert result["rows"]["length"]["coverage"]["measured_pair_ties"] == 1
    r["stretches"] = r["stretches"][:1]
    zero = {identity(r, p["t"]): 0. for p in r["prefixes"]}
    result = primary(score([r], {"zero": zero}, dict(bootstrap=8)))
    assert result["rows"]["zero"]["single_mse"]["value"] == pytest.approx(1/9)


def test_open_sample_summary_and_optional_pre_box_cutoff():
    r = record("a", [0, 1, 4, 2], first=6)
    r["first_written_start"] = 2
    r["answer_paragraph_start"] = 1
    result = score([r], config=dict(bootstrap=8, early_rule="pre_box", paragraph_guard=False))
    report = result["descriptive"]
    assert report["widths"]["main"]["median"] == 1
    assert report["widths"]["early"]["count"] == 3
    assert report["widths"]["early_adjacent_pairs"]["median"] == 2
    assert report["control"]["identical_ends"] == 3
    assert report["control"]["extra_endpoints"] == 0
    assert report["boundary_kinds"] == {"paragraph": 3}
    assert report["suffixes"]["stop"]["tokens"] == 32
    assert report["tokens_per_problem"] == 32


@pytest.mark.parametrize("levels,metric,expected", [
    ([.2, .5, .8], "pair_accuracy", .5),
    ([.2, .5, .8, 1.1], "rank", 0),
])
def test_reader_changes_equal_to_roundoff_receive_tie_credit(levels, metric, expected):
    r = record("tie", [0, 1, 4, 2][:len(levels)])
    reader = {identity(r, t): level for t, level in enumerate(levels)}
    row = primary(score([r], {"reader": reader}, dict(bootstrap=8)))["rows"]["reader"]
    assert row[metric]["value"] == expected
    tie_count = "prediction_pair_ties" if len(levels) == 3 else "prediction_constant"
    assert row["coverage"][tie_count] == 1


def test_reader_ties_near_zero_receive_average_ranks():
    r = record("noise", [0, 1, 4, 2])
    reader = {identity(r, t): v for t, v in enumerate([.1, .1, .1 + .2, .3])}
    for cfg, expected in [({}, 3 ** .5 / 2), (dict(reader_tie_atol=0), 1)]:
        rows = primary(score([r], {"reader": reader}, dict(bootstrap=8, **cfg)))["rows"]
        assert rows["reader"]["rank"]["value"] == pytest.approx(expected)


def test_guarded_rules_stop_at_their_own_paragraph():
    r = record("separate_paragraphs", [0, 1, 4, 2], first=4)
    r.update(own_first_box="234", first_written_start=1, answer_paragraph_start=1, box_paragraph_start=2)
    tables = score([r], config=dict(bootstrap=8), coverage_only=True)["coverage_by_rule"]
    assert tables["pre_answer"]["groups"]["all"]["1"] == 1
    assert tables["pre_box"]["groups"]["all"]["2"] == 1
    assert tables["pre_box_no_guard"]["groups"]["all"]["3_or_more"] == 1


def test_short_answer_fallback_uses_box_paragraph_and_all_rules_keep_coverage():
    r = record("digit", [0, 1, 4, 2], first=8)
    r.update(own_first_box="1", own_outcome=0, first_written_start=1,
             answer_paragraph_start=1, box_paragraph_start=7)
    default = score([r], config=dict(bootstrap=8), coverage_only=True)
    assert "cells" not in default
    tables = default["coverage_by_rule"]
    assert tables["fraction"]["groups"]["one_digit_integer"]["0"] == 1
    assert tables["pre_answer"]["groups"]["own_wrong"]["1"] == 1
    assert tables["pre_box_no_guard"]["groups"]["all"]["3_or_more"] == 1
    assert tables["fraction_short_answer_box"]["groups"]["all"]["3_or_more"] == 1
    fallback = score([r], config=dict(bootstrap=8, written_min_chars=1))
    assert primary(fallback)["geometry_coverage"] == {"3": 1}
    r["own_first_box"] = "123"
    assert primary(score([r], config=dict(bootstrap=8, written_min_chars=1)))["geometry_coverage"] == {"0": 1}


def test_acceptance_uses_paired_problems_with_intervals_and_irregular_depths():
    a, b = record("a", [1, 2]), record("b", [3, 1])
    a.update(own_outcome=1, saved_try_outcomes=[1] * 6 + [0] * 2)
    b.update(own_outcome=0, saved_try_outcomes=[1] * 2 + [0] * 6)
    b["prefixes"][1]["t"] = 7
    b["stretches"][0].update(end=7, line_end=7)
    report = score([a, b], config=dict(bootstrap=2000), coverage_only=True)["acceptance"]
    empty = report["empty_draws_minus_saved_tries"]
    assert empty["left_mean"] == empty["right_mean"] == .5
    assert empty["value"] == 0
    assert empty["standard_error"] == pytest.approx(.5)
    assert empty["ci95"] == [-.5, .5]
    depth = report["own_minus_draws_by_main_depth"]["1"]
    assert depth["value"] == .125
    assert depth["standard_error"] == pytest.approx(.375)
    assert depth["ci95"] == [-.25, .5]
    assert depth["problems"] == 2
    assert depth["token_depth"]["min"] == 1
    assert depth["token_depth"]["max"] == 7


def test_older_records_report_unavailable_checks_without_changing_default_scores():
    r = record("old", [0, 1, 4, 2])
    r.update(own_first_box="1", own_outcome=1)
    result = score([r], config=dict(bootstrap=8))
    assert result["coverage_by_rule"]["fraction_short_answer_box"]["unavailable_reason"]
    assert result["acceptance"]["empty_draws_minus_saved_tries"]["problems"] == 0
    assert primary(result)["rows"]["reference_halves"]["rank"]["value"] == pytest.approx(1)
    with pytest.raises(ValueError, match="box_paragraph_start"):
        score([r], config=dict(bootstrap=8, written_min_chars=2))


def test_acceptance_exact_depth_includes_control_only_prefix_and_counts_shared_once():
    a, b = record("a", [1, 2, 3, 0]), record("b", [3])
    a["stretches"] = a["stretches"][:2]
    a["stretches"][1]["line_end"] = 3
    a["prefixes"][3]["kind"] = "line_control"
    a["own_outcome"] = 1
    b["own_outcome"] = 0
    report = score([a, b], config=dict(bootstrap=32), coverage_only=True)["acceptance"]
    exact = report["own_minus_draws_by_token_depth"]
    assert exact["0"]["problems"] == 2
    assert exact["1"]["problems"] == 1
    assert exact["1"]["value"] == .5
    assert exact["3"]["value"] == 1
    assert exact["3"]["missing_problems"] == 1
    assert exact["3"]["ci95"] is None
    assert exact["3"]["standard_error"] is None
    assert "3" not in report["own_minus_draws_by_main_depth"]


def test_token_bins_weight_problems_equally_across_irregular_and_control_depths():
    a, b = record("a", [4, 0, 2, 4]), record("b", [0, 1])
    a["own_outcome"], b["own_outcome"] = 1, 0
    for row, offsets in [(a, [0, 511, 512, 513]), (b, [0, 512])]:
        for point, t in zip(row["prefixes"], offsets):
            point["t"] = t
        row["stretches"] = [dict(start=0, end=512, kind="paragraph", line_end=offsets[1])]
    bins = score([a, b], restart_checks_only=True)["acceptance"]["own_minus_draws_by_512_tokens"]
    first = bins["1-512"]
    assert first["problems"] == 2
    assert first["value"] == pytest.approx(.25)
    assert first["ci95"] == [-.25, .75]
    assert bins["513-1024"]["problems"] == 1
    assert bins["513-1024"]["value"] == 0
    assert bins["513-1024"]["ci95"] is None
