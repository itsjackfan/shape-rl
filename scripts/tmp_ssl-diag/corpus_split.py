"""Rank unused problems by their archived near-duplicate group before sampling."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

SHARDS = 48
TRY_SOURCES = ("clean_regen", "raw/all")
SCREEN_CUTS = ("widest", "refined", "answer_content", "content_nomination")

USES = ("reader_train", "early_credit_eval", "measured_reserve")
ROOT = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
PILOT = Path("adapter/diag/pilot_overlap/half_ext_s1/pilot_20261127")
PILOT_SHA = {
    "train": "2c2aa091421ce684ac95c990f7b0325220d0de316b384723dd3996750457a8fb",
    "val": "4612fdb9437b2fb8acde1d4a861a16504cd07821128fc238d94aa7fab1229f6a",
}
RECORD_SHA = "1b844ca9d61cdb6972ca35339109fa471f0b1e0b692b2ca2fd849cb32f2172ba"


def pilot_ids(directory):
    raw = (directory / "reader_1000.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != RECORD_SHA:
        raise ValueError("reader exclusion record differs from the update-1000 record")
    reader = json.loads(raw)
    rules = {
        "reader held out": set(reader["held_out_prompt_ids"]),
        "reader record": set(reader["prompt_ids"]),
        "reviewed pairs": {pair[key] for pair in reader["reviewed_pairs"]
                           for key in ("prompt_id", "reader_prompt_id")},
    }
    audit = json.loads((directory / "overlap_1000.json").read_bytes())
    for split, digest in PILOT_SHA.items():
        ordered = audit[f"pilot {split}"]["ordered_prompt_ids"]
        encoded = json.dumps(ordered, separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != digest:
            raise ValueError(f"pilot {split} membership differs from pilot.sh")
        rules[f"pilot {split}"] = set(ordered)
    return rules


def protected_shards(directory, kind, count):
    paths = sorted(directory.glob(f"{kind}_*.parquet"))
    expected = {f"{kind}_{i}.parquet" for i in range(count)}
    actual = {path.name for path in paths}
    if actual != expected:
        raise ValueError(f"{directory}/{kind}: protected shard identities differ: "
                         f"missing {sorted(expected - actual)}, extra {sorted(actual - expected)}")
    return paths


def protected_ids(root, pool=None):
    """Load named protected memberships; optional pool adds historical text rules."""
    rules = pilot_ids(root / PILOT)
    for path in ("bench/bench_meta", "bench/bench_cats", "anchors/anchors_comp"):
        rules[path] = set(pd.read_parquet(root / f"{path}.parquet", columns=["prompt_id"]).prompt_id)
    for kind in ("points", "tries"):
        ids = set()
        for path in protected_shards(root / "points256r", kind, 12):
            ids.update(pd.read_parquet(path, columns=["prompt_id"]).prompt_id)
        rules[f"competition {kind}"] = ids
    for path in ("bench/bench_points", "bench/belief", "points256r/belief_comp"):
        traces = pd.read_parquet(root / f"{path}.parquet", columns=["trace_id"]).trace_id
        rules[path] = {trace.rsplit("-", 1)[0] for trace in traces.unique()}

    for path in protected_shards(root / "cache_cue", "meta", 24):
        meta = pd.read_parquet(path, columns=["prompt_id", "split"])
        for split in ("train", "val"):
            rules.setdefault(f"reader cache {split}", set()).update(meta.prompt_id[meta.split == split])

    if pool is None:
        return rules
    from anscat_common import test_texts
    from problem_clean import near_duplicate_groups
    from shape_rl.data import norm_problem

    tests = test_texts()
    groups = near_duplicate_groups([*pool.text, *tests])
    test_groups = set(groups[len(pool):])
    rules = {
        "external exact": set(pool.prompt_id[pool.text.map(norm_problem).isin(map(norm_problem, tests))]),
        "external group": {p for p, g in zip(pool.prompt_id, groups) if g in test_groups},
        **rules,
    }
    clean = json.loads((root.parent / "dataset_check/exclude_dapo17k_clean.json").read_bytes())
    candidates = pool[(pool.out == "no stored tries") & (pool.source == "dapo")]
    rules["DAPO exclusions"] = set(candidates.prompt_id[candidates.text.map(norm_problem).isin(clean)])
    return rules


def rank_pool(pool, protections, seed=0):
    """Count each excluded candidate under the first rule protecting its group."""
    by_id = pool.set_index("prompt_id")
    if not by_id.index.is_unique:
        raise ValueError("duplicate prompt ID in the pool")
    if by_id.group.isna().any():
        raise ValueError("pool row lacks a near-duplicate group")
    rows = by_id.loc[by_id.out == "no stored tries", ["source", "group"]]
    counts = {"candidates": rows.source.value_counts()}
    for rule, ids in protections.items():
        blocked = rows.group.isin(by_id.loc[sorted(ids), "group"])
        counts[rule] = rows.source[blocked].value_counts()
        rows = rows.loc[~blocked]
    counts["ranked"] = rows.source.value_counts()
    inventory = pd.DataFrame(counts).reindex(sorted(pool.source.unique())).fillna(0).astype(int)

    def rank(group):
        key = f"{seed}:{int(group)}".encode("ascii")
        bits = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
        return (bits >> 11) / 2**53

    ranks = {group: rank(group) for group in rows.group.unique()}
    rows = rows.assign(rank=rows.group.map(ranks).astype("float64")).reset_index()
    return rows.sort_values(["rank", "prompt_id"], ignore_index=True), inventory


def shard_ids(ranks, shard):
    """Consecutive slices concatenate to the manifest's (rank, prompt_id) order."""
    if not 0 <= shard < SHARDS:
        raise ValueError(f"invalid shard {shard}")
    width, extra = divmod(len(ranks), SHARDS)
    start = shard * width + min(shard, extra)
    return ranks.prompt_id.iloc[start:start + width + (shard < extra)].tolist()


def assign_uses(ranks, until):
    """Half-open cumulative rank intervals. Unassigned ranks have null use."""
    train, evaluation, reserve = until
    if not 0 <= train <= evaluation <= reserve <= 1:
        raise ValueError("use thresholds must increase from 0 to 1")
    uses = pd.Series(pd.NA, index=ranks.index, dtype="string")
    for lower, upper, use in zip((0, train, evaluation), until, USES):
        uses[(ranks["rank"] >= lower) & (ranks["rank"] < upper)] = use
    return ranks.assign(use=uses)


def assert_membership(manifest, prompt_ids, use):
    """Reject unknown, unassigned or differently assigned IDs before loading traces."""
    if use not in USES:
        raise ValueError(f"unknown corpus use {use!r}")
    rows = pd.read_parquet(manifest, columns=["prompt_id", "use"])
    allowed = set(rows.prompt_id[rows.use.eq(use)])
    denied = set(prompt_ids) - allowed
    if denied or not rows.prompt_id.is_unique:
        raise ValueError(f"invalid manifest or IDs outside {use}: {sorted(denied)[:5]}")


def assert_use(manifest, prompt_ids, use, *, rollout=None):
    """Loader guard. Source-pinned assignments require the actual input directory."""
    metadata = pq.read_schema(manifest).metadata or {}
    if b"try_source" in metadata:
        if rollout is None:
            raise ValueError("source-pinned assignment requires the loader's rollout directory")
        filtered_use = use if Path(rollout).parent.name == use else None
        assert_try_source(manifest, rollout, use=filtered_use)
    assert_membership(manifest, prompt_ids, use)


def checked_shard(rollout, shard, expected, *, omitted_dir=None, hashes=None):
    """Return both complete tables after checking exclusive, rank-ordered coverage."""
    prefix = f"s{shard:03d}"
    path = rollout / f"{prefix}.prompts.parquet"
    if hashes is None:
        prompts = pq.read_table(path)
    else:
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != hashes[path.name]:
            raise ValueError(f"{path}: tries changed during assignment")
        prompts = pq.read_table(pa.BufferReader(data))
    omitted = pq.read_table((omitted_dir or rollout) / f"{prefix}.omitted.parquet")
    sampled = prompts["prompt_id"].to_pylist()
    skipped = omitted["prompt_id"].to_pylist()
    kept = set(sampled)
    if (sampled != [p for p in expected if p in kept]
            or skipped != [p for p in expected if p not in kept]):
        raise ValueError(f"{prefix}: sampled and omitted rows must partition the ranked IDs in order")
    if sampled:
        for column in ("sample_ids", "sample_rewards"):
            lengths = pc.list_value_length(prompts[column])
            if lengths.null_count or pc.min(lengths).as_py() != 8 or pc.max(lengths).as_py() != 8:
                raise ValueError(f"{prefix}: expected eight entries in {column}")
    return prompts, omitted


def checked_shards(work, ranks, source, hashes=None):
    if not ranks.prompt_id.is_unique:
        raise ValueError("duplicate ranked ID")
    rollout = work / "raw/all/rollout"
    expected = {f"s{i:03d}.{kind}.parquet" for i in range(SHARDS) for kind in ("prompts", "omitted")}
    actual = {p.name for p in rollout.glob("*.parquet")}
    if actual != expected:
        raise ValueError(f"shard files differ: missing {sorted(expected-actual)}, extra {sorted(actual-expected)}")
    for shard in range(SHARDS):
        yield checked_shard(work / source / "rollout", shard, shard_ids(ranks, shard),
                            omitted_dir=rollout, hashes=hashes)


def check_and_seal(work, ranks):
    sampled = sum(len(prompts) for prompts, _ in checked_shards(work, ranks, "raw/all"))
    # Seal only after every pair passes. Interrupted generation must stay resumable.
    subprocess.run(["chmod", "-R", "a-w", work / "raw/all"], check=True)
    print(f"{SHARDS} complete shards: {len(ranks)} ranked, {sampled} sampled, {len(ranks)-sampled} omitted")


def publish_manifest(table, path):
    """Atomically claim a new manifest without replacing an existing decision."""
    with NamedTemporaryFile(dir=path.parent) as tmp:
        pq.write_table(table, tmp.name)
        os.chmod(tmp.name, 0o444)
        os.link(tmp.name, path)


def check_decision(manifest, expected):
    existing = pq.read_table(manifest)
    metadata = existing.schema.metadata or {}
    for key in (b"rank_thresholds", b"decisions_sha256", b"ranks_sha256", b"try_source", b"try_sha256"):
        if metadata.get(key) != expected.schema.metadata[key]:
            raise ValueError(f"{manifest} has different thresholds, try source or decision identity")
    if not expected.equals(existing):
        raise ValueError(f"{manifest} differs from the ranked assignment")


def reviewed_rows(ranks, decision):
    excluded, units = decision["excluded"], decision["units"]
    if not isinstance(excluded, list) or not all(isinstance(pid, str) for pid in excluded):
        raise ValueError("excluded must list ranked prompt IDs")
    if len(set(excluded)) != len(excluded) or set(excluded) - set(ranks.prompt_id):
        raise ValueError("excluded IDs must be unique ranked IDs")
    if not isinstance(decision["cuts"], dict) or not isinstance(units, list):
        raise ValueError("cuts must be an object and units must be a list")
    group_ranks = ranks.groupby("group")["rank"]
    if not group_ranks.nunique().eq(1).all():
        raise ValueError("each recorded group must have one rank")
    original = group_ranks.first().to_dict()
    representatives = {group: group for group in original}
    seen = set()
    for unit in units:
        if (not isinstance(unit, list) or len(unit) < 2
                or any(type(group) is not int for group in unit)):
            raise ValueError("each unit must list at least two integer group IDs")
        members = set(unit)
        if len(members) != len(unit) or members - original.keys() or members & seen:
            raise ValueError("units must contain distinct ranked groups without overlap")
        seen.update(members)
        representatives.update(dict.fromkeys(members, min(members)))
    rows = ranks.assign(unit_group=ranks.group.map(representatives))
    rows = rows.assign(unit_rank=rows.unit_group.map(original), excluded=rows.prompt_id.isin(excluded))
    exclusion_counts = rows.groupby("unit_group").excluded.nunique()
    if (exclusion_counts > 1).any():
        raise ValueError("a protected family must be excluded in full")
    return rows


def require_sealed(root):
    paths = [root, *root.rglob("*")]
    if not root.is_dir() or any(p.is_symlink() or p.stat().st_mode & 0o222 for p in paths):
        raise ValueError(f"{root} and its entire tree must be sealed before assignment")


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def try_hashes(rollout, kind="prompts"):
    paths = sorted(rollout.glob(f"*.{kind}.parquet"))
    if [p.name for p in paths] != [f"s{i:03d}.{kind}.parquet" for i in range(SHARDS)]:
        label = {"prompts": "prompt", "omitted": "omission"}[kind]
        raise ValueError(f"{rollout}: expected the complete set of {label} shards")
    return {p.name: file_sha256(p) for p in paths}


def assert_try_source(manifest, rollout, *, use=None):
    """Verify a whole original or per-use rollout before reading its tries."""
    rollout = Path(rollout)
    meta = pq.read_schema(manifest).metadata
    if use is None:
        role = meta[b"try_source"].decode()
        hashes = json.loads(meta[b"try_sha256"])
    else:
        if use not in USES:
            raise ValueError(f"unknown use {use!r}")
        role = "raw/" + use
        hashes = json.loads(meta[b"view_sha256"])[use]
    suffix = Path(role, "rollout").parts
    if rollout.parts[-len(suffix):] != suffix:
        raise ValueError(f"manifest expects {role}/rollout")
    if try_hashes(rollout) != hashes:
        raise ValueError(f"{rollout}: try hashes differ from assignment")
    return sorted(rollout / name for name in hashes)


def write_views(stage, members, shards):
    for use in members:
        (stage / use / "rollout").mkdir(parents=True)
    for shard, tables in enumerate(shards):
        for kind, raw in zip(("prompts", "omitted"), tables):
            ids = raw["prompt_id"].to_pylist()
            for use, allowed in members.items():
                mask = pa.array([pid in allowed for pid in ids], type=pa.bool_())
                dest = stage / use / "rollout" / f"s{shard:03d}.{kind}.parquet"
                pq.write_table(raw.filter(mask), dest)


def assignment_table(work, until, decisions, source, hashes):
    rank_bytes = (work / "ranks.parquet").read_bytes()
    ranks_sha = hashlib.sha256(rank_bytes).hexdigest()
    decision_bytes = decisions.read_bytes()
    decision = json.loads(decision_bytes)
    if decision["cuts"].get("name") not in SCREEN_CUTS:
        raise ValueError("assignment requires a named family decision")
    if decision["ranks_sha256"] != ranks_sha:
        raise ValueError("decision ranks_sha256 differs from ranks.parquet")
    ranks = pd.read_parquet(BytesIO(rank_bytes))
    rows = reviewed_rows(ranks, decision)
    assigned = assign_uses(rows.assign(rank=rows.unit_rank), until)
    rows = rows.assign(use=assigned.use.mask(rows.excluded))
    table = pa.Table.from_pandas(rows, preserve_index=False)
    metadata = {**table.schema.metadata, b"rank_thresholds": json.dumps(list(until)).encode(),
                b"decisions_sha256": hashlib.sha256(decision_bytes).hexdigest().encode(),
                b"ranks_sha256": ranks_sha.encode(), b"screen_cut": decision["cuts"]["name"].encode(),
                b"family_rank_rule": b"rank of smallest archived group ID",
                b"try_source": source.encode(), b"try_sha256": json.dumps(hashes, sort_keys=True).encode()}
    return table.replace_schema_metadata(metadata)


def assign(work, until, decisions, source, *, dry_run=None, compare_dry_run=None):
    if dry_run is None and compare_dry_run is None:
        raise ValueError("real assignment requires --compare-dry-run")
    if source not in TRY_SOURCES:
        raise ValueError(f"unknown try source {source!r}")
    require_sealed(work / "raw/all")
    if dry_run is None:
        require_sealed(work / source)
    hashes = try_hashes(work / source / "rollout")
    table = assignment_table(work, until, decisions, source, hashes)
    if compare_dry_run is not None:
        check_decision(compare_dry_run, table)
    if dry_run is not None:
        if dry_run.resolve().is_relative_to(work.resolve()):
            raise ValueError("dry-run output must be outside the corpus")
        publish_manifest(table, dry_run)
        return

    rows = table.to_pandas()
    manifest = work / "uses.parquet"
    if manifest.exists():
        check_decision(manifest, table)
    members = {use: set(rows.prompt_id[rows.use.eq(use)]) for use in USES}
    # A role appears only when every shard is ready. Resume only the missing roles.
    missing = {use: ids for use, ids in members.items() if not (work / "raw" / use).exists()}
    if members.keys() != missing.keys() and not manifest.exists():
        raise ValueError("existing use directory lacks a decision manifest")
    existing = {}
    existing_omissions = {}
    if manifest.exists():
        metadata = pq.read_schema(manifest).metadata
        existing = json.loads(metadata[b"view_sha256"])
        existing_omissions = json.loads(metadata.get(b"view_omitted_sha256", b"{}"))
        for use in members.keys() - missing.keys():
            rollout = work / "raw" / use / "rollout"
            if any(path.is_symlink() for path in [rollout.parent, *rollout.parent.rglob("*")]):
                raise ValueError(f"{use}: published view contains a symlink")
            assert_try_source(manifest, rollout, use=use)
            omissions = try_hashes(rollout, "omitted")
            if existing_omissions and omissions != existing_omissions[use]:
                raise ValueError(f"{use}: omission hashes differ from assignment")
            subprocess.run(["chmod", "-R", "a-w", rollout.parent], check=True)
    if not missing:
        return
    with TemporaryDirectory(dir=work) as tmp:
        stage = Path(tmp)
        write_views(stage, missing, checked_shards(work, rows, source, hashes))
        views = {use: try_hashes(stage / use / "rollout") for use in missing}
        omissions = {use: try_hashes(stage / use / "rollout", "omitted") for use in missing}
        if existing and any(views[use] != existing[use] for use in missing):
            raise ValueError("regenerated view differs from the published assignment")
        if existing_omissions and any(omissions[use] != existing_omissions[use] for use in missing):
            raise ValueError("regenerated omissions differ from the published assignment")
        metadata = dict(table.schema.metadata)
        metadata[b"view_sha256"] = json.dumps(existing or views, sort_keys=True).encode()
        metadata[b"view_omitted_sha256"] = json.dumps(existing_omissions or omissions, sort_keys=True).encode()
        table = table.replace_schema_metadata(metadata)
        try:
            publish_manifest(table, manifest)
        except FileExistsError:
            check_decision(manifest, table)
        for use in missing:
            published = work / "raw" / use
            (stage / use).rename(published)
            subprocess.run(["chmod", "-R", "a-w", published], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    split = stages.add_parser("split")
    split.add_argument("--root", type=Path, default=ROOT)
    split.add_argument("--historical-code", type=Path, help="directory containing anscat_common.py")
    split.add_argument("--seed", type=int, default=0)
    assign_parser = stages.add_parser("assign")
    assign_parser.add_argument("--until", type=float, nargs=3, required=True,
                               metavar=("TRAIN_END", "EVAL_END", "RESERVE_END"))
    assign_parser.add_argument("--try-source", choices=TRY_SOURCES, required=True)
    assign_parser.add_argument("--dry-run", type=Path, metavar="MANIFEST", help="publish only the proposed manifest")
    assign_parser.add_argument("--compare-dry-run", type=Path, metavar="MANIFEST",
                               help="required for publication; compare assignment and source hashes with this dry run")
    assign_parser.add_argument("--decisions", type=Path, required=True)
    for stage in (split, stages.add_parser("check"), assign_parser):
        stage.add_argument("work", type=Path)
    args = parser.parse_args()
    rank_path = args.work / "ranks.parquet"
    if args.stage == "split":
        sys.path.insert(0, str(args.historical_code or args.root / "code/61659548"))
        pool = pd.read_parquet(args.root / "cache/pool.parquet")
        ranks, inventory = rank_pool(pool, protected_ids(args.root, pool), args.seed)
        publish_manifest(pa.Table.from_pandas(ranks, preserve_index=False), rank_path)
        print(inventory.rename_axis("source").to_string())
    elif args.stage == "check":
        check_and_seal(args.work, pd.read_parquet(rank_path))
    else:
        assign(args.work, args.until, args.decisions, args.try_source,
               dry_run=args.dry_run, compare_dry_run=args.compare_dry_run)


if __name__ == "__main__":
    main()
