"""Test how token and paragraph boundaries determine which spans precede a written answer and how much sampling costs.
Each span connects two positions in the same sampled response.
"""
import random
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from stretch_boundaries import stretch_boundaries
from stretch_boundaries_report import (AnswerLimits, answer_limits, compare, match_report, measure_rule, paired_agreement, rule_report,
                                      rule_stats, sampled_tries, survey)


# Each token in the answer-location fixtures is its own decoded text.
pieces = SimpleNamespace(decode=lambda ids, **kwargs: "".join(ids))


def test_early_cutoff_uses_actual_paragraph_and_standalone_occurrence():
    # The digits in 420 do not form a standalone answer. The paragraph containing 42 starts inside the fourth token,
    # so only three complete tokens precede it.
    ids = ["420 ", "a", "b", "c\n\nstart ", "d", "e", "f", "g", "h ", "42", "!", r"\boxed{42}"]
    assert answer_limits(pieces, ids)[:4] == (3, 10-1025, "written", "short_numeric")


def test_intervening_distance_counts_full_paragraphs_across_a_merged_break_token():
    ids = ["a", "\n\n", "b", "\n\n\n", "c", "\n\nx ", "7", " ", r"\boxed{7}"]
    limits = answer_limits(pieces, ids)
    assert [limits.intervening(i) for i in (1, 2, 3, 4, 5, 6)] == [2, 2, 1, 1, 0, 0]


def test_early_counts_through_half_of_pre_answer_tokens_and_old_uses_written_completion():
    ids = ["a"] * 8 + ["\n", "\n", "long", " answer", " ", r"\boxed{long answer}"]
    assert answer_limits(pieces, ids)[:4] == (5, 12-1025, "written", "long")
    ids[10] = "wrong"
    assert answer_limits(pieces, ids)[:4] == (6, 13-1025, "first_box", "long")
    assert answer_limits(pieces, ids[:-1]) is None


def test_report_distinguishes_no_box_and_counts_the_start_only_once():
    tok = pieces
    ids = ["x"] * 4100
    stats = rule_stats()
    for limits in (AnswerLimits(1536, 1535, "written", "short_numeric", lambda end: 0), None):
        # Both tokenizers assign one token to each x, so their boundary positions coincide.
        backend = Tokenizer(models.BPE({"x": 0}, []))
        backend.decoder = decoders.ByteLevel()
        boundary_tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend)
        bounds = stretch_boundaries([0] * len(ids), boundary_tokenizer, "fixed", 512)
        measure_rule(stats, bounds, limits, random.Random(1), tok, ids, "p", 0)
    report = rule_report(stats, 2)
    assert report["complete_per_try"]["no_box"]["mean"] == 8
    assert report["early"]["share_of_sampled"] == .5
    assert report["old"]["three_plus_problems"] == 0
    assert report["early"]["by_answer_size"]["short_numeric"]["three_plus"] == 1
    assert report["early"]["early_ends_per_measured_problem"]["mean"] == 3
    sampling = report["early"]["sampling"]
    assert sampling["distinct_endpoints_total"] == 4
    # Eight draws at each of four positions cost 8 * (4 * 16384 - 0 - 512 - 1024 - 1536) tokens.
    assert sampling["generated_tokens_per_problem"][8] == 499712
    assert len(report["examples"]) == 10
    assert all(len(row["before"]) <= 80 and len(row["after"]) <= 80 for row in report["examples"])


def test_matching_enforces_pairwise_balance_and_prices_nonadjacent_starts():
    p = ("paragraph", 100, 25)
    arms = {p: [(0, 105), (105, 210), (210, 334), (334, 440), (500, 600)],
            ("line", 100, 0): [(0, 100), (100, 206), (206, 309), (500, 600)],
            ("fixed", 100, 0): [(a, a+100) for a in range(0, 600, 100)]}
    rows = dict(counts=[], costs=[], separate_prefixes=0, ranges=[[], [], []], plan=[])
    compare(rows, p, arms, "p", 7, True)
    report = match_report(rows, 1, True)
    assert report["matched_stretches"][0]["arms"]["fixed"] == ((0, 100), (100, 200), (500, 600))
    assert report["sampling"]["distinct_endpoints_total"] == 8
    assert report["sampling"]["generated_tokens_total"][64] == 8265664


def test_try_choice_survives_shard_reordering_and_open_filter():
    def shard(pid):
        sink = pa.BufferOutputStream()
        table = pa.table({"prompt_id": [pid], "sample_ids": [[[10+i] for i in range(8)]]})
        pq.write_table(table, sink)
        return sink.getvalue()
    a, b = shard("a"), shard("b")
    first = sorted(sampled_tries([a, b], 17, None))
    assert [pid for pid, _, _ in first] == ["a", "b"]
    assert first == sorted(sampled_tries([b, a], 17, None))
    assert [row for row in first if row[0] == "b"] == list(sampled_tries([a, b], 17, {"b"}))
    assert all(ids == [10 + index] for _, index, ids in first)


def test_agreement_ranks_changes_in_independent_halves_on_common_problems():
    plan, draws = [], {}
    spans = {arm: [(0, i), (i, i+1), (i+1, i+2)] for i, arm in [(1, "paragraph"), (4, "line"), (7, "fixed")]}
    for pid in ("a", "b", "c"):
        plan.append(dict(prompt_id=pid, try_index=2, arms=spans))
        counts = [(2, 2), (4, 4), (1, 1), (2, 2), (4, 0), (1, 3), (2, 2), (4, 4), (1, 1), (2, 2)]
        if pid == "c":
            counts[-3:] = [(2, 4), (2, 1), (2, 2)]
        for t, halves in enumerate(counts):
            draws[pid, 2, t] = [int(i < n) for n in halves for i in range(4)]

    result = paired_agreement(plan, draws, 0)
    assert result["rankable_problems"] == dict(paragraph=3, line=3, fixed=2)
    assert result["constant_half_counts"]["fixed"] == [1, 0]
    assert result["common_rankable_problems"] == 2
    assert result["paired"]["paragraph_minus_fixed"]["mean"] == 0
    assert result["paired"]["paragraph_minus_line"]["ci95"] == pytest.approx([2, 2])


def test_finished_shard_report_uses_content_tokens_and_prices_the_open_plan():
    vocab = {"x": 0, "ĊĊ": 1, r"\boxed{2}": 2, "<stop>": 3}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    ids = ([0]*1023 + [1])*6 + [2, 3]
    sink = pa.BufferOutputStream()
    pq.write_table(pa.table({"prompt_id": ["p"], "sample_ids": [[ids]]}), sink)
    report = survey([sink.getvalue()], tok, {3}, 0, {"p"})

    row = report["rules"]["paragraph-1024-256"]
    assert row["final_fragment_tokens"]["max"] == 1
    assert row["early"]["early_ends_per_measured_problem"]["mean"] == 3
    matched = report["three_way"]["paragraph-1024-256"]
    assert matched["sampling"]["distinct_endpoints_total"] == 4
    assert matched["endpoints_saved_by_sharing"] == 8
    assert matched["matched_stretches"][0]["arms"]["paragraph"][-1] == (2048, 3072)
