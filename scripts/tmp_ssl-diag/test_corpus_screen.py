"""Behavior of the text-only screen using small ranked, protected, and Arrow fixtures."""
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import corpus_screen as screen


def test_score_uses_frozen_texts_and_preserves_overlapping_protections(tmp_path, monkeypatch):
    pd.DataFrame({"prompt_id": ["a"], "group": [17]}).to_parquet(tmp_path / "ranks.parquet")
    pd.DataFrame({"prompt_id": ["a", "common", "point", "anchor", "held", "reviewed"],
                  "text": ["x+y=12"] * 6}).to_parquet(tmp_path / "pool.parquet")
    rules = {s: {"common"} for labels in screen.PROTECTED.values() for s in labels}
    rules["bench/bench_points"].add("point")
    rules["anchors/anchors_comp"].add("anchor")
    rules["reader held out"].add("held")
    rules["reviewed pairs"].add("reviewed")
    monkeypatch.setattr(screen, "protected_ids", lambda root: rules)
    monkeypatch.setattr(screen, "external_texts", lambda frozen: {
        "MATH-500": ["x + y = 12"], "AIME 2024": ["x + y = 16"],
    })
    pairs = tmp_path / "pairs.parquet"
    screen.score(tmp_path, tmp_path, tmp_path, pairs)
    rows = pq.read_table(pairs).to_pylist()
    assert all(row["left_id"] == "a" for row in rows)
    by_id = {row["right_id"]: row for row in rows}
    assert len(rows) == len(by_id) == 7
    assert set(by_id["common"]["right_sets"]) == {
        "reader cache train", "reader cache val", "reader record", "development",
        "competition", "pilot train", "pilot val",
    }
    for pid, label in [("point", "development"), ("anchor", "competition"),
                       ("held", "reader record"), ("reviewed", "reader record")]:
        assert by_id[pid]["right_sets"] == [label]
    assert by_id["MATH-500#0"]["written"] == by_id["AIME 2024#0"]["masked"] == 1.
    rules["reader record"].add("missing")
    with pytest.raises(KeyError):
        screen.score(tmp_path, tmp_path, tmp_path, tmp_path / "other.parquet")


def test_frozen_arrow_columns_row_ids_and_count(tmp_path, monkeypatch):
    schema = pa.schema([("Problem", pa.string()), ("answer", pa.int32())])
    with pa.OSFile(str(tmp_path / "fixture.arrow"), "wb") as file:
        with pa.ipc.new_stream(file, schema) as writer:
            for text in ["first", "second"]:
                writer.write_batch(pa.record_batch([[text], [1]], schema=schema))
    monkeypatch.setattr(screen, "EXTERNAL", {"AIME 2024": ("fixture.arrow", "Problem", 2)})
    assert screen.external_texts(tmp_path) == {"AIME 2024": ["first", "second"]}
    monkeypatch.setattr(screen, "EXTERNAL", {"AIME 2024": ("fixture.arrow", "Problem", 3)})
    with pytest.raises(ValueError, match="expected 3"):
        screen.external_texts(tmp_path)


def test_cross_group_and_protected_pairs_score_full_text_in_both_modes():
    ranked, protected = ("ranked",), ("reader cache val", "pilot val")
    docs = [
        screen.Document("a", "x + y = 12" + " " * 300 + " apples", ranked, 8),
        screen.Document("b", "x+y=12 apples", ranked, 3),
        screen.Document("c", "x+y=12 apples", ranked, 8),
        screen.Document("p", "x+y=43 apples", protected),
        screen.Document("q", "other words", ("development",)),
    ]
    pairs = {(p[0], p[1]): p[2:] for p in screen.scored_pairs(docs)}
    assert set(pairs) == {("a", "b"), ("b", "c"), ("a", "p"), ("b", "p"), ("c", "p")}
    assert pairs["a", "p"] == ("ranked", protected, 0., 1., docs[0].text[:300], docs[3].text)
    assert pairs["a", "b"][2:4] == (1., 1.)


def test_rarity_counts_documents_and_jaccard_keeps_common_grams(monkeypatch):
    monkeypatch.setattr(screen, "MAX_DOCUMENTS", 2)
    docs = [screen.Document(str(i), text, ("ranked",), i) for i, text in enumerate(
        ["a b c d e", "a b c d f", "a b c z"])]
    pairs = list(screen.scored_pairs(docs))
    assert len(pairs) == 1
    assert pairs[0][0:2] == ("0", "1")
    assert pairs[0][4:6] == (.5, .5)


@pytest.fixture
def candidates(tmp_path):
    ranks = pd.DataFrame({"prompt_id": list("abcde"), "group": [30, 11, 8, 19, 30]})
    ranks.to_parquet(tmp_path / "ranks.parquet", index=False)
    # a and e share group 30. Both edges to that group participate in the unit.
    links = [
        ("a", "b", ["ranked"], .6, .2),
        ("c", "e", ["ranked"], .2, .5001),
        ("a", "d", ["ranked"], .599, .5),
        ("b", "p", ["development", "reader record"], .9, .5),
    ]
    pairs = ((p, q, "ranked", sets, w, m, "first " + p, "second " + q) for p, q, sets, w, m in links)
    path = tmp_path / "pairs.parquet"
    _, digest = screen.ranked_inputs(tmp_path)
    screen.write_pairs(path, digest, pairs)
    return path


def test_decision_uses_union_of_explicit_cuts_and_closes_over_group_membership(tmp_path, candidates):
    out = tmp_path / "decision.json"
    screen.decide(tmp_path, candidates, out, "widest")
    decision = json.loads(out.read_bytes())
    assert decision["units"] == [[8, 11, 30]]
    assert decision["excluded"] == ["a", "b", "c", "e"]
    assert decision["excluded_by_set"] == {s: decision["excluded"] for s in ["development", "reader record"]}
    with pytest.raises(FileExistsError):
        screen.decide(tmp_path, candidates, out, "widest")


def test_refined_decision_uses_only_accepted_labels_and_requires_complete_nominations(tmp_path, candidates):
    labels = pd.DataFrame([("c", "e", "template only (content < 0.2)"),
                           ("a", "b", "read: copy, rewording or numeric variant"),
                           ("b", "p", "content >= 0.5 (not read one by one)")],
                          columns=["left_id", "right_id", "label"])
    path = tmp_path / "labels.parquet"
    out = tmp_path / "decision.json"
    labels.to_parquet(path)
    screen.decide(tmp_path, candidates, out, "refined", path)
    decision = json.loads(out.read_bytes())
    assert decision["excluded"] == ["a", "b", "e"]
    labels.iloc[:-1].to_parquet(path)
    with pytest.raises(ValueError, match="cover exactly"):
        screen.decide(tmp_path, candidates, out, "refined", path)


def test_pairs_are_bound_to_the_rank_file(tmp_path, candidates):
    pd.DataFrame({"prompt_id": ["new"], "group": [8]}).to_parquet(tmp_path / "ranks.parquet")
    with pytest.raises(ValueError, match="different rank manifest"):
        screen.decide(tmp_path, candidates, tmp_path / "new.json", "widest")


def test_keyed_protected_bands_use_frozen_keys_and_include_boundaries(tmp_path, monkeypatch):
    frozen = tmp_path / "code"
    frozen.mkdir()
    # One partner tests each boundary; every ranked ID starts in its own group.
    answers = {"a": r"\dfrac{1}{2}", "b": r" \frac{1}{2}.", "c": r"\frac{1}{2}",
               "d": "9", "e": "9", "f": "9", "g": None, "h": None, "i": "9"}
    answers.update((f"background-{i}", None) for i in range(1000))
    ranks = pd.DataFrame({"prompt_id": list(answers), "group": range(len(answers))})
    ranks.to_parquet(tmp_path / "ranks.parquet")
    template = "Give the answer as a common fraction."
    problem = "Find the inradius of this triangle. " + template
    texts = [problem if p in list("abcdefgh") else template for p in answers]
    ranks.assign(answer=list(answers.values()), text=texts).to_parquet(frozen / "pool.parquet")
    arrow = pa.table({"answer": ["11", "12"], "problem": [problem, problem]})
    with pa.OSFile(str(frozen / "test.arrow"), "wb") as sink:
        with pa.ipc.new_stream(sink, arrow.schema) as writer:
            writer.write_table(arrow)
    monkeypatch.setattr(screen, "EXTERNAL", {"MATH-500": ("test.arrow", "problem", 2)})
    links = [
        ("a", "b", ["ranked"], .1, .3), ("a", "c", ["ranked"], .299, .29),
        ("a", "d", ["ranked"], .45, .41), ("a", "e", ["ranked"], .1, .5),
        ("a", "f", ["ranked"], .6, .2), ("g", "h", ["ranked"], .4, .3),
        ("a", "i", ["ranked"], .9, .9),
        ("c", "MATH-500#0", ["MATH-500"], .4, .1),
        ("d", "MATH-500#1", ["MATH-500"], .2, .399),
    ]
    _, digest = screen.ranked_inputs(tmp_path)
    path = tmp_path / "pairs.parquet"
    screen.write_pairs(path, digest, ((a, b, "ranked", sets, w, m, "", "") for a, b, sets, w, m in links))
    out = tmp_path / "decision.json"
    screen.decide(tmp_path, path, out, "answer_content")
    result = json.loads(out.read_bytes())
    assert result["units"] == [[0, 1, 4, 5]]
    assert result["excluded"] == ["c"]


def test_weak_content_needs_a_matching_key(tmp_path, monkeypatch):
    # One shared trigram among five or six in the union, respectively.
    texts = {"a": "red blue green", "boundary": "red blue green one two three four",
             "weak": "red blue green one two three four five", "other": "yellow black white"}
    texts["background"] = "find the answer"
    pd.DataFrame(texts.items(), columns=["prompt_id", "text"]).to_parquet(tmp_path / "pool.parquet")
    monkeypatch.setattr(screen, "EXTERNAL", {})
    candidates = [({"left_id": "a", "right_id": pid, "tag": tag}, same)
                  for pid, tag, same in [("boundary", "inclusive", False), ("weak", "weak", False),
                                         ("weak", "corroborated", True), ("other", "disjoint", True)]]
    selected = screen.content_pairs(candidates, tmp_path, ["background"])
    assert [row["tag"] for row in selected] == ["inclusive", "corroborated"]


def test_content_nominates_below_old_bands_with_inclusive_boundaries():
    # All three-word scores in the equal-key band can be below 0.30.
    # Each partner shares exactly three informative shingles with the query.
    cases = [
        ("eq", "41", ["ranked"], .02, .06, 20),
        ("eq_below_content", "41", ["ranked"], .29, .29, 21),
        ("empty_key", "", ["ranked"], .28, .28, 10),
        ("protected", "17", ["development"], .21, .30, 10),
        ("below_score", "17", ["development"], .299, .29, 10),
        ("below_content", "17", ["development"], .30, .29, 11),
        ("ranked", "17", ["ranked"], .31, .30, 10),
    ]
    rows = []
    keys, grams = {"query": "41"}, {"query": set(range(3))}
    for pid, key, sets, written, masked, union_size in cases:
        keys[pid], grams[pid] = key, set(range(union_size))
        rows.append({"left_id": "query", "right_id": pid, "right_sets": sets,
                     "written": written, "masked": masked})
    dataset = screen.ds.dataset(pa.Table.from_pylist(rows))
    result = list(screen.new_content_pairs(dataset, keys, grams.__getitem__))
    assert [(r["right_id"], r["content"]) for r in result] == [("eq", .15), ("protected", .30)]


def test_report_counts_memberships_once_per_set_and_prints_the_ten_lowest_text_pairs(tmp_path, capsys):
    path = tmp_path / "report.parquet"
    scores = [.99 - i * .005 for i in range(11)]
    rows = ((str(i), "p", "ranked", ["pilot val", "development"], score, .5,
             f"text on left {i}", f"text on right {i}") for i, score in enumerate(scores))
    screen.write_pairs(path, "digest", rows)
    screen.report(path)
    report = capsys.readouterr().out
    for label in ["pilot val", "development", "unique protected", "all pairs"]:
        assert f"| {label} | 11 | 11 | 11 | 11 | 0 |" in report
    heading = report.split("### Ten lowest at written >= 0.9")[1].split("###")[0]
    records = [line.strip() for line in heading.splitlines() if line.startswith("    ")]
    assert records == [f"text on {side} {i}" for i in range(10, 0, -1) for side in ("left", "right")]


def test_residual_samples_evaluation_and_searches_all_surviving_training_and_protections(tmp_path, monkeypatch):
    import random
    import re

    evaluation = [f"e{i:03}" for i in range(151)]
    ranked = evaluation + ["train", "reserve", "excluded"]
    ranks = pd.DataFrame({"prompt_id": ranked, "group": range(len(ranked))})
    ranks.to_parquet(tmp_path / "ranks.parquet", index=False)
    digest = screen.file_sha256(tmp_path / "ranks.parquet")
    uses = ["early_credit_eval"] * 151 + ["reader_train", "measured_reserve", None]
    table = pa.table({"prompt_id": ranked, "use": uses}).replace_schema_metadata({
        b"ranks_sha256": digest.encode(), b"screen_cut": b"content_nomination",
        b"rank_thresholds": b"[0.5, 0.85, 1.0]",
    })
    assignment = tmp_path / "assignment.parquet"
    pq.write_table(table, assignment)
    frozen = tmp_path / "code"
    frozen.mkdir()
    texts = ["ordinary common exercise"] * 151 + ["training zero overlap", "reserve words", "excluded words"]
    texts[0] = "secret apple basket"
    pd.DataFrame({"prompt_id": ranked + ["protected", "partial"],
                  "text": texts + [texts[0], texts[0] + " extra"]}).to_parquet(frozen / "pool.parquet")
    rules = {source: set() for sources in screen.PROTECTED.values() for source in sources}
    rules["reader cache val"] = {"protected", "partial"}
    rules["pilot val"] = {"protected"}
    monkeypatch.setattr(screen, "protected_ids", lambda root: rules)
    monkeypatch.setattr(screen, "external_texts", lambda frozen: {"MATH-500": ["outside unrelated text"]})
    keys = dict.fromkeys(ranked + ["partial", "MATH-500#0"], "1")
    keys["protected"] = "different"
    monkeypatch.setattr(screen, "answer_keys", lambda frozen: keys)
    output = tmp_path / "residual.md"

    screen.residual(tmp_path, assignment, output)
    report = output.read_text()
    sampled = re.findall(r"^## Sample \d+ — (\w+)$", report, re.M)
    assert len(sampled) == len(set(sampled)) == 150
    assert sampled == random.Random(20261127).sample(evaluation, 150)
    assert report.count("### Content neighbor") == 450
    assert report.count("### Written neighbor") == 150
    target = next(block for block in report.split("## Sample ")[1:] if block.splitlines()[0].endswith("e000"))
    assert "### Content neighbor 1 — protected" in target
    assert "### Content neighbor 2 — partial" in target
    assert "### Content neighbor 3 — MATH-500#0" in target
    assert "### Written neighbor — protected" in target
    assert 'Key `"different"`' in target
    assert "reader cache val, pilot val" in target
    assert "Content 1.000000, written 1.000000" in target
    assert "3 protected documents" in report
    assert "1 surviving reader-training problems" in report
    assert "— reserve" not in report and "— excluded" not in report
