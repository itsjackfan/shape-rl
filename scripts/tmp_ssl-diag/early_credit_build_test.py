"""Test building and scoring a temporary dataset of continuations from partial responses.
The fixtures check request counts, restart behavior and storage limits across writers.
"""
import gzip
import json
import sys

import pandas as pd
import pytest

import early_credit_build as builder
import early_credit_score as scorer
from early_credit_measure_test import CharacterTokenizer, FakeEngine
from early_credit_storage import DatasetBudget


@pytest.mark.parametrize("shards", [1, 2])
def test_open_list_to_scorable_dataset(tmp_path, monkeypatch, capsys, shards):
    from transformers import AutoTokenizer

    pid, other = "000000000000000a", "000000000000000b"
    (tmp_path / "code").mkdir()
    (tmp_path / "code/generation.yaml").write_text(
        "seed: 0\nmodel: {max_new_tokens: 64}\nrollout: {temperature: 1, samples: 8}\n")
    ids = tmp_path / "open.txt"
    ids.write_text(f"{pid}\n{other}\n")
    pd.DataFrame({"prompt_id": [pid, other]}).to_parquet(tmp_path / "ranks.parquet")

    source = tmp_path / "rollout"
    source.mkdir()
    text = list(map(ord, "aa\n\nbb\n\ncc\n\ndd\n\n" + r"\boxed{2}"))
    for shard, prompt_id in enumerate([pid, other]):
        pd.DataFrame([
            dict(prompt_id=prompt_id, prompt_ids=[11, 12], sample_ids=[text] * 8, answer="2")
        ]).to_parquet(source / f"s{shard:03d}.prompts.parquet")
    sizing = tmp_path / "sizing.json"
    sizing.write_text(json.dumps({"distance_cost_bins": [dict(lower_inclusive=0, tokens_per_continuation=8)]}))

    out = tmp_path / "open-build-test"
    args = ["build", "--corpus", str(tmp_path), "--ids", str(ids), "--shards", str(shards),
            "--rollout", str(source), "--output", str(out), "--target", "4", "--window", "0",
            "--draws", "4", "--sizing", str(sizing)]
    (tmp_path / "EXPERIMENT_LOG.md").write_text("## ssl-diag\n- 2026-11-27 — open-build-test: fixture\n")
    monkeypatch.setattr(builder.paths, "ROOT", tmp_path)
    monkeypatch.setattr(builder, "MODEL", tmp_path)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", lambda *a, **kw: CharacterTokenizer())
    monkeypatch.setattr(builder.rewards, "stop_ids", lambda *a: {0})

    monkeypatch.setattr(sys, "argv", args + ["--plan-only"])
    builder.run(builder._args())
    output = capsys.readouterr().out
    plan = json.loads(output.splitlines()[-1])["totals"]
    # Two problems with five positions and four draws each give 40 requests at eight expected tokens apiece.
    assert plan["prefixes"] == 10 // shards and plan["expected_tokens"] == 320 // shards
    assert "fraction own_right 2 0 0 2 0" in output
    plan_path = tmp_path / "open-build-test-plan-coverage.json"
    saved_plan = json.loads(plan_path.read_text())
    assert saved_plan["requests_by_problem"] == {pid: 20, other: 20}
    assert "acceptance" not in saved_plan
    assert not out.exists()

    smoke = []
    if shards == 1:
        smoke = ["--verify-smoke-plan", str(plan_path), "--engine-smoke-without-roles"]
    else:
        (tmp_path / "uses.parquet").write_bytes(b"role fixture")
        monkeypatch.setattr(builder, "assert_use", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", args + smoke)
    monkeypatch.setattr(builder, "ContinuationEngine", lambda *a: FakeEngine())
    builder.run(builder._args())

    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["engine_smoke"] == (shards == 1)
    assert manifest["role_file_used"] == (shards == 2)
    assert manifest["permitted_scoring"] == ("restart_checks_only" if shards == 1 else "evaluation")
    assert (manifest["uses_sha256"] is None) == (shards == 1)
    with gzip.open(out / "records" / pid[:2] / f"{pid}.json.gz", "rt") as handle:
        record = json.load(handle)
    assert record["prompt_id"] == pid and record["prompt_ids"] == [11, 12]
    assert record["token_ids"] == text

    if shards == 2:
        monkeypatch.setattr(sys, "argv", args + ["--shard", "1", "--problems-in-flight", "1"])
        builder.run(builder._args())
    else:
        summary = json.loads(capsys.readouterr().out.splitlines()[-1])
        assert summary["plan_check"] == dict(complete_records=2, planned_requests=40)
        with pytest.raises(ValueError, match="request counts differ"):
            # A restart reads completed records, so it issues no new requests for the smoke check.
            builder.run(builder._args())

    records = scorer.load_dataset(out, restart_checks_only=(shards == 1))
    assert [row["prompt_id"] for row in records] == [pid, other]
    report = tmp_path / "coverage.json"
    if shards == 2:
        scored = scorer.score(records, config=dict(bootstrap=8))
        assert scored["cells"]["primary_single_stretches"]["geometry_coverage"] == {"2": 2}
        monkeypatch.setattr(sys, "argv", [
            "score", "--dataset", str(out), "--coverage-only", "--output", str(report), "--bootstrap", "8",
        ])
        scorer.main()
        assert json.loads(report.read_text())["coverage_by_rule"] == saved_plan["coverage_by_rule"]

    monkeypatch.setattr(sys, "argv", [
        "score", "--dataset", str(out), "--restart-checks-only", "--output", str(report), "--bootstrap", "8",
    ])
    scorer.main()
    restart = json.loads(report.read_text())
    assert restart["acceptance"]["empty_draws_minus_saved_tries"]["value"] == 0
    assert "cells" not in restart and "coverage_by_rule" not in restart

    monkeypatch.setattr(sys, "argv", args + smoke + ["--try-seed", "99"])
    with pytest.raises(ValueError, match="manifest changed"):
        builder.run(builder._args())


@pytest.mark.parametrize("problems,draws,shards", [(5, 32, 1), (4, 33, 1), (4, 0, 1), (4, 32, 2)])
def test_engine_smoke_size_is_bounded_before_manifest_or_engine(tmp_path, monkeypatch, problems, draws, shards):
    monkeypatch.setattr(sys, "argv", [
        "build", "--ids", str(tmp_path / "ids"), "--corpus", str(tmp_path),
        "--rollout", str(tmp_path / "rollout"), "--output", str(tmp_path / "output"),
        "--engine-smoke-without-roles", "--verify-smoke-plan", str(tmp_path / "plan.json"),
        "--draws", str(draws), "--shards", str(shards),
    ])
    with pytest.raises(ValueError, match="engine smoke requires"):
        builder.dataset_manifest(builder._args(), [f"{i:016x}" for i in range(problems)], None)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("defect", [
    "missing_file", "missing_id", "duplicate_id", "seven_tries", "absent_try", "unranked_id",
])
def test_whole_list_rejected_before_owned_rows_are_available(tmp_path, defect):
    first, second = "000000000000000a", "000000000000000b"
    ranks = pd.DataFrame({"prompt_id": [first, second]})
    row = dict(prompt_id=first, prompt_ids=[1], sample_ids=[[2]] * 8, answer="2")
    pd.DataFrame([row]).to_parquet(tmp_path / "s000.prompts.parquet")
    other = dict(row, prompt_id=second)
    rows = {
        "missing_id": [row],
        "duplicate_id": [other, other],
        "seven_tries": [dict(other, sample_ids=[[2]] * 7)],
        "absent_try": [dict(other, sample_ids=[[2]] * 7 + [None])],
    }.get(defect, [other])
    if defect != "missing_file":
        pd.DataFrame(rows).to_parquet(tmp_path / "s001.prompts.parquet")
    if defect == "unranked_id":
        ranks = ranks.iloc[:1]

    with pytest.raises((ValueError, FileNotFoundError)):
        builder.source_rows(tmp_path, ranks, [first, second], 8, owned=[first])


def test_size_budget_accounts_for_replacement_across_writers(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    ids = ["a", "b"]
    budget = DatasetBudget(tmp_path, ids, 36)

    def publish(owner, name, data):
        temp = tmp_path / "write.part"
        temp.write_bytes(data)
        owner.publish(temp, tmp_path / f"{name}.json.gz")

    publish(budget, "a", b"1" * 12)
    publish(DatasetBudget(tmp_path, ids, 36), "b", b"2" * 5)
    with pytest.raises(ValueError, match="storage budget"):
        publish(budget, "b", b"3" * 6)
    assert (tmp_path / "b.json.gz").read_bytes() == b"2" * 5
    publish(budget, "a", b"1")
    publish(budget, "b", b"3" * 15)
