import hashlib
import json
import shutil
from io import BytesIO
from pathlib import Path
import sys

import pandas as pd
import pyarrow.parquet as pq
import pytest

import corpus_split
from corpus_split import USES, assert_use, assign, rank_pool, shard_ids


def pool():
    return pd.DataFrame([
        ("eval", "math", 7, "value-test problem"),
        ("eval twin", "dapo", 7, "no stored tries"),
        ("used", "gsm8k", 8, ""),
        ("used twin", "dapo", 8, "no stored tries"),
        ("pilot", "dapo", 9, "no stored tries"),
        ("filtered", "dapo", 10, "competition keys"),
        ("a", "math", 12, "no stored tries"),
        ("b", "dapo", 12, "no stored tries"),
        ("c", "dapo", 13, "no stored tries"),
    ], columns=["prompt_id", "source", "group", "out"])


def test_inventory_counts_each_candidate_once_by_its_source_and_first_protection():
    rules = {"evaluation": {"eval", "pilot"}, "used": {"used", "pilot"}}
    rows, counts = rank_pool(pool(), rules)
    assert set(rows.prompt_id) == {"a", "b", "c"}
    assert counts.T.to_dict() == {
        "math": {"candidates": 1, "evaluation": 0, "used": 0, "ranked": 1},
        "dapo": {"candidates": 5, "evaluation": 2, "used": 1, "ranked": 2},
        "gsm8k": {"candidates": 0, "evaluation": 0, "used": 0, "ranked": 0},
    }


def test_group_rank_survives_reordering_filtering_and_observed_answers():
    original = pool().set_index("prompt_id")

    def ranks(frame, seed=0):
        rows, _ = rank_pool(frame.reset_index(), {}, seed)
        return rows.set_index("prompt_id")["rank"]

    expected = ranks(original)
    changed = original.loc[["c", "b", "a"]].assign(grade=[1, 0, 1])
    assert ranks(changed).to_dict() == expected[changed.index].to_dict()
    assert expected["a"] == expected["b"]
    assert not ranks(changed, 1).equals(ranks(changed))


def test_generation_shards_cover_every_rank_in_order_without_a_use_decision():
    rows, _ = rank_pool(pool(), {})
    expected = list(rows.sort_values(["rank", "prompt_id"]).prompt_id)
    assert [pid for i in range(48) for pid in shard_ids(rows, i)] == expected
    assert "use" not in rows


def test_unmapped_protected_id_stops_split():
    with pytest.raises(KeyError):
        rank_pool(pool(), {"evaluation": {"no group for this evaluation ID"}})


def test_loader_reads_parquet_and_rejects_wrong_unknown_or_unassigned_ids():
    buf = BytesIO()
    pd.DataFrame({"prompt_id": ["a", "b", "c"], "use": [USES[0], USES[1], None]}).to_parquet(buf)
    assert_use(buf, ["a"], USES[0])
    for forbidden in ["b", "c", "missing"]:
        with pytest.raises(ValueError):
            assert_use(buf, ["a", forbidden], USES[0])


def test_pilot_exclusions_verify_the_ids_not_just_the_declared_digest(monkeypatch):
    import hashlib
    import json

    training, checking = ["pilot train"], ["pilot val"]
    record = {"held_out_prompt_ids": ["held out"], "prompt_ids": ["reader train"],
              "reviewed_pairs": [{"prompt_id": "copy", "reader_prompt_id": "original"}]}
    audit = {"pilot train": {"ordered_prompt_ids": training}, "pilot val": {"ordered_prompt_ids": checking}}
    raw = json.dumps(record).encode()
    digest = lambda data: hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(corpus_split, "RECORD_SHA", digest(raw))
    pins = {s: digest(json.dumps(ids, separators=(",", ":")).encode())
            for s, ids in [("train", training), ("val", checking)]}
    monkeypatch.setattr(corpus_split, "PILOT_SHA", pins)
    files = {"reader_1000.json": raw, "overlap_1000.json": json.dumps(audit).encode()}
    monkeypatch.setattr(Path, "read_bytes", lambda path: files[path.name])
    assert set.union(*corpus_split.pilot_ids(Path(".")).values()) == {"held out", "reader train", "copy", "original", *training, *checking}
    audit["pilot val"]["ordered_prompt_ids"] = ["substitute"]
    files["overlap_1000.json"] = json.dumps(audit).encode()
    with pytest.raises(ValueError, match="pilot val"):
        corpus_split.pilot_ids(Path("."))


@pytest.fixture
def neutral_archive(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus_split, "SHARDS", 2)
    ranks = pd.DataFrame({
        "prompt_id": list("abcdef"), "source": ["math"] * 6,
        "group": [1, 2, 2, 3, 4, 5], "rank": [0., .2, .2, .5, .6, .8],
    })
    rollout = tmp_path / "raw/all/rollout"
    rollout.mkdir(parents=True)
    for shard, (sampled, omitted) in enumerate([("ac", "b"), ("df", "e")]):
        prompts = pd.DataFrame({
            "prompt_id": list(sampled), "sample_rewards": [[0, 1] * 4] * 2,
            "sample_ids": [[[ord(pid), j] for j in range(8)] for pid in sampled],
        })
        prompts.to_parquet(rollout / f"s{shard:03d}.prompts.parquet", index=False)
        pd.DataFrame({"prompt_id": [omitted], "prompt_tokens": [1234]}).to_parquet(
            rollout / f"s{shard:03d}.omitted.parquet", index=False)
    ranks.to_parquet(tmp_path / "ranks.parquet", index=False)
    write_decisions(tmp_path)
    yield ranks, rollout
    for directory in [tmp_path, *tmp_path.rglob("*")]:
        if directory.is_dir():
            directory.chmod(0o700)


def write_decisions(work, **changes):
    decision = {"excluded": [], "units": [], "cuts": {"name": "widest"},
                "ranks_sha256": hashlib.sha256((work / "ranks.parquet").read_bytes()).hexdigest()}
    decision.update(changes)
    path = work / "decisions.json"
    path.write_text(json.dumps(decision))
    return path


def assign_from_proposal(work, until, decisions, source):
    proposal = work.with_name(work.name + "-proposal.parquet")
    if not proposal.exists():
        assign(work, until, decisions, source, dry_run=proposal)
    assign(work, until, decisions, source, compare_dry_run=proposal)


def generator_namespace(name="test_generator"):
    runbook = Path(__file__).with_name("corpus_runbook.md").read_text()
    driver = runbook.split("# file: generate.py\n", 1)[1].split("\n```", 1)[0]
    namespace = {"__name__": name}
    exec(compile(driver, "generate.py", "exec"), namespace)
    return namespace


def test_generator_resumes_committed_neutral_shard_before_thresholds(tmp_path, neutral_archive, monkeypatch):
    ranks, rollout = neutral_archive
    monkeypatch.delenv("W", raising=False)
    monkeypatch.delenv("F", raising=False)
    generator_namespace("__mp_main__")
    monkeypatch.setenv("W", str(tmp_path))
    monkeypatch.setenv("F", str(tmp_path / "code"))
    monkeypatch.setattr(sys, "argv", ["generate.py", "0"])
    original = {p: p.stat().st_mtime_ns for p in rollout.iterdir()}
    generator_namespace("__main__")
    assert {p: p.stat().st_mtime_ns for p in rollout.iterdir()} == original
    (rollout / "s000.omitted.parquet").unlink()
    with pytest.raises(FileNotFoundError):
        generator_namespace("__main__")


def test_assign_filters_both_tables_by_rank_and_preserves_the_neutral_archive(tmp_path, neutral_archive):
    ranks, rollout = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    paths = [rollout.parent, rollout, *rollout.iterdir()]
    assert all(path.stat().st_mode & 0o222 == 0 for path in paths)
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in rollout.iterdir()}
    assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert all(path.stat().st_mode & 0o222 == 0 for path in paths)
    uses = pd.read_parquet(tmp_path / "uses.parquet")
    assert uses.prompt_id.tolist() == list("abcdef")
    assert uses.use.fillna("unassigned").tolist() == [USES[0], USES[1], USES[1], USES[2], USES[2], "unassigned"]
    for use, allowed in zip(USES, ["a", "bc", "de"]):
        published = tmp_path / "raw" / use
        assert all(path.stat().st_mode & 0o222 == 0 for path in [published, *published.rglob("*")])
        for path in before:
            original = pq.read_table(path)
            filtered = pq.read_table(tmp_path / "raw" / use / "rollout" / path.name)
            assert filtered.schema == original.schema
            assert filtered.to_pylist() == [row for row in original.to_pylist() if row["prompt_id"] in allowed]
    assert {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in rollout.iterdir()} == before


def test_assign_resumes_same_thresholds_and_rejects_different_thresholds_with_identical_labels(tmp_path, neutral_archive):
    ranks, _ = neutral_archive
    cuts = (.15, .4, .7)
    corpus_split.check_and_seal(tmp_path, ranks)
    assign_from_proposal(tmp_path, cuts, tmp_path / "decisions.json", "raw/all")
    manifest = tmp_path / "uses.parquet"
    original = manifest.read_bytes()
    # Resume a publication interrupted after the manifest and the first two roles.
    (tmp_path / "raw" / USES[2]).chmod(0o755)
    (tmp_path / "raw" / USES[2]).rename(tmp_path / "unpublished")
    assign_from_proposal(tmp_path, cuts, tmp_path / "decisions.json", "raw/all")
    restored = tmp_path / "raw" / USES[2] / "rollout/s001.prompts.parquet"
    assert pd.read_parquet(restored).prompt_id.tolist() == ["d"]
    with pytest.raises(ValueError, match="different thresholds"):
        assign_from_proposal(tmp_path, (.16, .4, .7), tmp_path / "decisions.json", "raw/all")
    assert manifest.read_bytes() == original
    restored.parent.chmod(0o755)
    restored.unlink()
    restored.parent.chmod(0o555)
    with pytest.raises(ValueError, match="complete set of prompt shards"):
        assign_from_proposal(tmp_path, cuts, tmp_path / "decisions.json", "raw/all")


def test_assignment_requires_dry_run_comparison_before_publication(tmp_path, neutral_archive):
    ranks, _ = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    with pytest.raises(ValueError, match="requires --compare-dry-run"):
        assign(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert not (tmp_path / "uses.parquet").exists()
    assert not (tmp_path / "raw/reader_train").exists()


def test_assignment_resumes_after_rename_before_sealing(tmp_path, neutral_archive, monkeypatch):
    ranks, _ = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    published = tmp_path / "raw/reader_train"
    chmod = corpus_split.subprocess.run

    def interrupted(command, **kwargs):
        if command[-1] == published:
            raise OSError("interrupted before sealing")
        return chmod(command, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(corpus_split.subprocess, "run", interrupted)
        with pytest.raises(OSError, match="interrupted before sealing"):
            assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert published.is_dir()
    assert published.stat().st_mode & 0o222
    original = (published / "rollout/s000.prompts.parquet").read_bytes()
    assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert (published / "rollout/s000.prompts.parquet").read_bytes() == original
    assert all(path.stat().st_mode & 0o222 == 0 for path in [published, *published.rglob("*")])
    assert all((tmp_path / "raw" / use).is_dir() for use in USES)


@pytest.mark.parametrize("kind", ["prompts", "omitted"])
def test_assignment_rejects_modified_view_before_resealing(kind, tmp_path, neutral_archive):
    ranks, _ = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    published = tmp_path / "raw/reader_train"
    changed = published / "rollout" / f"s000.{kind}.parquet"
    changed.chmod(0o644)
    changed.write_bytes(changed.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="hashes differ"):
        assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert changed.stat().st_mode & 0o222


@pytest.mark.parametrize("error", ["missing file", "missing ID", "duplicate", "overlap", "wrong shard", "out of order", "seven tries", "seven grades"])
def test_incomplete_neutral_shards_stop_assignment(error, tmp_path, neutral_archive):
    ranks, rollout = neutral_archive
    path = rollout / "s000.prompts.parquet"
    rows = pd.read_parquet(path)
    if error == "missing file":
        path.unlink()
    elif error in ("seven tries", "seven grades"):
        col = "sample_ids" if error == "seven tries" else "sample_rewards"
        rows[col] = rows[col].map(lambda a: a[:7])
        rows.to_parquet(path)
    else:
        indices = {"missing ID": [0], "duplicate": [0, 0, 1], "out of order": [1, 0]}
        rows = rows.iloc[indices.get(error, [0, 1])].copy()
        if error in ("overlap", "wrong shard"):
            rows.iloc[0, rows.columns.get_loc("prompt_id")] = "b" if error == "overlap" else "d"
        rows.to_parquet(path, index=False)
    for path in (rollout.parent, rollout, *rollout.iterdir()):
        path.chmod(0o555 if path.is_dir() else 0o444)
    with pytest.raises(ValueError):
        assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert not (tmp_path / "uses.parquet").exists()
    assert not (tmp_path / "raw/reader_train").exists()


def test_clean_assignment_pins_tokens_and_loader_rejects_cross_source_substitution(tmp_path, neutral_archive):
    ranks, saved = neutral_archive
    clean = tmp_path / "clean_regen/rollout"
    clean.mkdir(parents=True)
    for path in saved.glob("*.prompts.parquet"):
        shutil.copyfile(path, clean / path.name)
    name = "s000.prompts.parquet"
    changed = pd.read_parquet(clean / name)
    changed["sample_ids"] = [[[42]] * 8 for _ in range(len(changed))]
    changed.to_parquet(clean / name, index=False)

    corpus_split.check_and_seal(tmp_path, ranks)
    decisions = tmp_path / "decisions.json"
    for path in [clean.parent, clean, *clean.iterdir()]:
        path.chmod(0o555 if path.is_dir() else 0o444)
    assign_from_proposal(tmp_path, (1, 1, 1), decisions, "clean_regen")
    manifest = tmp_path / "uses.parquet"
    view = tmp_path / "raw/reader_train/rollout"
    published = pq.read_table(view / name)["sample_ids"].to_pylist()
    assert published == changed.sample_ids.tolist()
    assert corpus_split.assert_try_source(manifest, clean) == sorted(clean.iterdir())
    assert len(corpus_split.assert_try_source(manifest, view, use="reader_train")) == 2
    with pytest.raises(ValueError, match="requires the loader"):
        assert_use(manifest, ["a"], "reader_train")
    assert_use(manifest, ["a"], "reader_train", rollout=view)
    with pytest.raises(ValueError, match="expects clean_regen"):
        assert_use(manifest, ["a"], "reader_train", rollout=saved)
    with pytest.raises(ValueError, match="try source"):
        assign_from_proposal(tmp_path, (1, 1, 1), decisions, "raw/all")
    for path, use in [(clean, None), (view, "reader_train")]:
        (path / name).chmod(0o644)
        shutil.copyfile(saved / name, path / name)
        with pytest.raises(ValueError, match="hashes differ"):
            corpus_split.assert_try_source(manifest, path, use=use)


def test_assignment_checks_sealed_source_against_named_dry_run(tmp_path, neutral_archive, monkeypatch):
    ranks, saved = neutral_archive
    clean = tmp_path / "clean_regen/rollout"
    clean.mkdir(parents=True)
    for path in saved.glob("*.prompts.parquet"):
        shutil.copyfile(path, clean / path.name)
    corpus_split.check_and_seal(tmp_path, ranks)
    decision = tmp_path / "decisions.json"
    dry = tmp_path.with_name(tmp_path.name + "-dry.parquet")
    until = (1., 1., 1.)
    assign(tmp_path, until, decision, "clean_regen", dry_run=dry)
    with pytest.raises(ValueError, match="entire tree must be sealed"):
        assign(tmp_path, until, decision, "clean_regen", compare_dry_run=dry)

    original = (clean / "s000.prompts.parquet").read_bytes()
    changed = pd.read_parquet(clean / "s000.prompts.parquet")
    changed["sample_ids"] = [[[42]] * 8 for _ in range(len(changed))]
    changed.to_parquet(clean / "s000.prompts.parquet", index=False)
    for path in [clean.parent, clean, *clean.iterdir()]:
        path.chmod(0o555 if path.is_dir() else 0o444)
    with pytest.raises(ValueError, match="try source"):
        assign(tmp_path, until, decision, "clean_regen", compare_dry_run=dry)
    assert not (tmp_path / "uses.parquet").exists()

    changed_path = clean / "s000.prompts.parquet"
    changed_path.chmod(0o644)
    changed_path.write_bytes(original)
    changed_path.chmod(0o444)
    monkeypatch.setattr(sys, "argv", ["corpus_split.py", "assign", str(tmp_path),
                                     "--try-source", "clean_regen", "--until", "1", "1", "1",
                                     "--decisions", str(decision), "--compare-dry-run", str(dry)])
    corpus_split.main()
    assert (tmp_path / "uses.parquet").exists()


@pytest.mark.parametrize("flags", [[], ["--engine-smoke-without-roles"], ["--verify-smoke-plan", "plan.json"]])
def test_early_credit_real_build_requires_a_role_file(tmp_path, monkeypatch, flags):
    import early_credit_build

    monkeypatch.setattr(sys, "argv", ["early_credit_build.py", "--ids", str(tmp_path / "ids"),
                                     "--corpus", str(tmp_path), "--rollout", str(tmp_path / "rollout"),
                                     "--output", str(tmp_path / "output"), *flags])
    args = early_credit_build._args()
    with pytest.raises(ValueError, match="real build requires an assignment"):
        early_credit_build.dataset_manifest(args, ["a"], None)


def test_generation_publish_refuses_to_replace_a_committed_shard(tmp_path):
    publish = generator_namespace()["publish_prompts"]
    path = tmp_path / "s000.prompts.parquet"
    publish(pd.DataFrame({"prompt_id": ["first"]}), path)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        publish(pd.DataFrame({"prompt_id": ["second"]}), path)
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]


def test_family_spanning_thresholds_takes_the_smallest_archived_groups_rank(tmp_path, neutral_archive, monkeypatch):
    ranks, _ = neutral_archive
    ranks.loc[ranks.prompt_id.eq("a"), "group"] = 10
    ranks.to_parquet(tmp_path / "ranks.parquet", index=False)
    decision = write_decisions(tmp_path, excluded=["b", "c", "f"], units=[[10, 3], [2, 5]])
    corpus_split.check_and_seal(tmp_path, ranks)
    dry = tmp_path.with_name(tmp_path.name + "-dry.parquet")
    assign(tmp_path, (.2, .5, .8), decision, "raw/all", dry_run=dry)
    monkeypatch.setattr(sys, "argv", ["corpus_split.py", "assign", str(tmp_path),
                                     "--try-source", "raw/all", "--until", ".2", ".5", ".8",
                                     "--decisions", str(decision), "--compare-dry-run", str(dry)])
    corpus_split.main()

    rows = pd.read_parquet(tmp_path / "uses.parquet").set_index("prompt_id")
    assert rows["rank"].tolist() == ranks["rank"].tolist()
    assert rows.unit_rank.tolist() == [.5, .2, .2, .5, .6, .2]
    assert rows.unit_group.tolist() == [3, 2, 2, 3, 4, 2]
    assert rows.excluded.tolist() == [False, True, True, False, False, True]
    assert rows.use.fillna("excluded").tolist() == [USES[2], "excluded", "excluded", USES[2], USES[2], "excluded"]
    metadata = pq.read_schema(tmp_path / "uses.parquet").metadata
    assert metadata[b"decisions_sha256"].decode() == hashlib.sha256(decision.read_bytes()).hexdigest()
    ranks_digest = hashlib.sha256((tmp_path / "ranks.parquet").read_bytes()).hexdigest()
    assert metadata[b"ranks_sha256"].decode() == ranks_digest
    for path in (tmp_path / "raw").glob("*/rollout/*.parquet"):
        if path.parent.parent.name != "all":
            assert "b" not in pq.read_table(path)["prompt_id"].to_pylist()


@pytest.mark.parametrize("change", ["cuts", "units", "excluded"])
def test_changed_review_decision_is_refused(change, tmp_path, neutral_archive):
    ranks, _ = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    path = tmp_path / "decisions.json"
    assign_from_proposal(tmp_path, (1, 1, 1), path, "raw/all")
    before = (tmp_path / "uses.parquet").read_bytes()
    value = {"cuts": {"name": "refined"}, "units": [[1, 2]], "excluded": ["a"]}[change]
    write_decisions(tmp_path, **{change: value})
    with pytest.raises(ValueError, match="decision identity"):
        assign_from_proposal(tmp_path, (1, 1, 1), path, "raw/all")
    assert (tmp_path / "uses.parquet").read_bytes() == before


def test_decision_rejects_changed_rank_file_bytes(tmp_path, neutral_archive):
    ranks, _ = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    ranks.to_parquet(tmp_path / "ranks.parquet", index=False, compression=None)
    with pytest.raises(ValueError, match="ranks_sha256"):
        assign_from_proposal(tmp_path, (.2, .5, .8), tmp_path / "decisions.json", "raw/all")
    assert not (tmp_path / "uses.parquet").exists()


@pytest.mark.parametrize("resume", [False, True])
@pytest.mark.parametrize("writable", ["root", "directory", "file", "extra"])
def test_assignment_requires_entire_sealed_tree_on_every_call(writable, resume, tmp_path, neutral_archive):
    ranks, rollout = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    decision = tmp_path / "decisions.json"
    if resume:
        assign_from_proposal(tmp_path, (.2, .5, .8), decision, "raw/all")
    target = {"root": rollout.parent, "directory": rollout, "file": rollout / "s000.prompts.parquet"}
    if writable == "extra":
        rollout.parent.chmod(0o755)
        (rollout.parent / "extra").write_text("unsealed")
        rollout.parent.chmod(0o555)
    else:
        target[writable].chmod(0o755)
    with pytest.raises(ValueError, match="entire tree must be sealed"):
        assign_from_proposal(tmp_path, (.2, .5, .8), decision, "raw/all")


@pytest.mark.parametrize("change", ["missing", "extra", "renamed"])
def test_protected_shards_require_exact_expected_identities(change, tmp_path):
    for i in range(2):
        (tmp_path / f"meta_{i}.parquet").touch()
    if change == "missing":
        (tmp_path / "meta_1.parquet").unlink()
    elif change == "extra":
        (tmp_path / "meta_2.parquet").touch()
    else:
        (tmp_path / "meta_1.parquet").rename(tmp_path / "meta_01.parquet")
    with pytest.raises(ValueError, match="protected shard identities"):
        corpus_split.protected_shards(tmp_path, "meta", 2)


@pytest.mark.parametrize("changes", [
    {"excluded": ["b"]}, {"excluded": ["unknown"]}, {"units": [[1, 9]]},
    {"units": [[1, 2], [2, 3]]}, {"units": [[1.0, 2]]},
])
def test_review_decision_refuses_invalid_memberships(changes, tmp_path, neutral_archive):
    ranks, _ = neutral_archive
    corpus_split.check_and_seal(tmp_path, ranks)
    decision = write_decisions(tmp_path, **changes)
    with pytest.raises(ValueError):
        assign_from_proposal(tmp_path, (.2, .5, .8), decision, "raw/all")
    assert not (tmp_path / "uses.parquet").exists()


def test_protected_memberships_load_without_pool_or_external_text_sources(tmp_path, monkeypatch):
    pilot = tmp_path / corpus_split.PILOT
    pilot.mkdir(parents=True)
    record = {"held_out_prompt_ids": ["held"], "prompt_ids": ["record"],
              "reviewed_pairs": [{"prompt_id": "left", "reader_prompt_id": "right"}]}
    raw = json.dumps(record).encode()
    (pilot / "reader_1000.json").write_bytes(raw)
    monkeypatch.setattr(corpus_split, "RECORD_SHA", hashlib.sha256(raw).hexdigest())
    audit = {f"pilot {split}": {"ordered_prompt_ids": [split]} for split in ("train", "val")}
    (pilot / "overlap_1000.json").write_text(json.dumps(audit))
    monkeypatch.setattr(corpus_split, "PILOT_SHA", {
        split: hashlib.sha256(json.dumps([split], separators=(",", ":")).encode()).hexdigest()
        for split in ("train", "val")
    })
    expected = {"reader held out": {"held"}, "reader record": {"record"},
                "reviewed pairs": {"left", "right"}, "pilot train": {"train"}, "pilot val": {"val"}}
    for path in ("bench/bench_meta", "bench/bench_cats", "anchors/anchors_comp"):
        destination = tmp_path / f"{path}.parquet"
        destination.parent.mkdir(exist_ok=True)
        pd.DataFrame({"prompt_id": [path]}).to_parquet(destination)
        expected[path] = {path}
    (tmp_path / "points256r").mkdir()
    for path in ("bench/bench_points", "bench/belief", "points256r/belief_comp"):
        pd.DataFrame({"trace_id": [f"{path}-0"]}).to_parquet(tmp_path / f"{path}.parquet")
        expected[path] = {path}
    for kind in ("points", "tries"):
        for i in range(12):
            pd.DataFrame({"prompt_id": [f"{kind}{i}"]}).to_parquet(tmp_path / "points256r" / f"{kind}_{i}.parquet")
        expected[f"competition {kind}"] = {f"{kind}{i}" for i in range(12)}
    (tmp_path / "cache_cue").mkdir()
    for i in range(24):
        pd.DataFrame({"prompt_id": [f"train{i}", f"val{i}"], "split": ["train", "val"]}).to_parquet(
            tmp_path / "cache_cue" / f"meta_{i}.parquet")
    for split in ("train", "val"):
        expected[f"reader cache {split}"] = {f"{split}{i}" for i in range(24)}
    assert corpus_split.protected_ids(tmp_path) == expected
