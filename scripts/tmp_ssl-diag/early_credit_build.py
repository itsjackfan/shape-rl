"""Build continuation measurements from one try (a sampled response) per problem. --ids gives one unique 16-digit
lowercase hexadecimal prompt ID per line. Each must have eight saved tries in --rollout. --limit takes the first N
IDs. Shard i owns selected positions i, i + shards, ... in that order. --try-seed selects a try independently per
problem. --try-index fixes the same index for every problem.

--plan-only counts eligible spans over all selected IDs and prices this shard's distinct prefixes without sampling.
Expected tokens use the mean continuation length in the saved suffix-length bin, capped by the remaining allowance.
cap_tokens assumes every draw uses its full allowance. GPU hours divide expected tokens by the supplied tokens per
second and by 3,600. The sibling file ending in -plan-coverage.json gives coverage and request counts by problem.

Sampling binds the ordered IDs, source, configuration and role assignment in manifest.json. Workers must agree on
that manifest to share OUTPUT. Each completed problem gets one compressed record under records/<first two ID digits>/.
--problems-in-flight changes batching while preserving draw identities. --verify-smoke-plan checks completed draws
per problem and both engine request totals against the saved counts. Smoke records support restart checks only.

Usage: python scripts/tmp_ssl-diag/early_credit_build.py --ids ID_FILE --rollout SOURCE_DIR --output DATASET_DIR
       [--plan-only]
"""
import argparse
import hashlib
import json
import os
import re
import time
from bisect import bisect_right
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq
from omegaconf import OmegaConf

from corpus_split import SHARDS, assert_use, shard_ids
from early_credit_coverage import COVERAGE_DEFAULTS, EarlyCoverage, print_coverage
from early_credit_measure import ContinuationEngine, measure, plan
from early_credit_storage import DatasetBudget
from shape_rl import data, paths, rewards, rollout, stretch_boundaries
from stretch_boundaries_report import CORPUS, MODEL

HERE = Path(__file__).resolve().parent
SIZING = CORPUS.parent / "anscat/adapter/diag/task2_early_credit/sizing.json"


def selected_ids(file):
    ids = file.read_text().splitlines()
    if not ids or any(not re.fullmatch("[0-9a-f]{16}", p) for p in ids):
        raise ValueError("expected one 16-digit lowercase hex prompt ID per line")
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate prompt ID in input list")
    return ids


def source_rows(directory, ranks, ids, samples, owned):
    """Validate the whole list eagerly, then stream this worker's source rows."""
    if samples != 8:
        raise ValueError("early-credit requires eight saved tries per problem")
    groups = {}
    for i in range(SHARDS):
        group = set(shard_ids(ranks, i)).intersection(ids)
        if group:
            groups[directory / f"s{i:03d}.prompts.parquet"] = group
    if sum(map(len, groups.values())) != len(ids) or not ranks.prompt_id.is_unique:
        raise ValueError("rank manifest must locate each requested ID exactly once")

    for file, wanted in groups.items():
        rows = pq.read_table(file, columns=["prompt_id", "sample_ids"],
                             filters=[("prompt_id", "in", sorted(wanted))], use_threads=False)
        if sorted(rows["prompt_id"].to_pylist()) != sorted(wanted):
            raise ValueError(f"selected IDs missing or repeated in {file}")
        tries = rows["sample_ids"]
        counts = pc.list_value_length(tries).to_pylist()
        if any(count != samples for count in counts) or pc.list_flatten(tries).null_count:
            raise ValueError(f"{file} lacks the corpus generator's full set of tries")

    selected = set(owned)
    def read_rows():
        for file, wanted in groups.items():
            requested = sorted(wanted.intersection(selected))
            if requested:
                rows = pq.read_table(file, columns=["prompt_id", "prompt_ids", "sample_ids", "answer"],
                                     filters=[("prompt_id", "in", requested)], use_threads=False)
                for row in rows.to_pylist():
                    yield dict(row, source_file=str(file))
    return read_rows()


def _sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def bind_manifest(directory, manifest):
    """Publish one complete manifest even when several array tasks start together."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    payload = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    with NamedTemporaryFile(mode="w", dir=directory, delete=False) as tmp:
        tmp.write(payload)
    try:
        try:
            os.link(tmp.name, path)
        except FileExistsError:
            if path.read_text() != payload:
                raise ValueError(f"dataset manifest changed in {directory}")
    finally:
        Path(tmp.name).unlink()


def price(record, bins, rate):
    """Estimate generated tokens from saved suffix lengths and sum token limits over distinct prefixes."""
    config = record["config"]
    ends = [p["t"] for p in record["prefixes"]]
    remaining = [config["cap"] - end for end in ends]
    lengths = [b["lower_inclusive"] for b in bins]
    proxy = []
    for end, cap in zip(ends, remaining):
        i = bisect_right(lengths, len(record["token_ids"]) - end) - 1
        proxy.append(min(cap, bins[i]["tokens_per_continuation"]))
    tokens = config["draws"] * sum(proxy)
    return dict(prefixes=len(ends), requests=config["draws"] * len(ends),
                expected_tokens=tokens, cap_tokens=config["draws"] * sum(remaining),
                expected_gpu_hours=tokens / (3600 * rate))


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--rollout", type=Path, required=True, help="one chosen source directory")
    parser.add_argument("--output", type=Path, required=True, help="dataset folder named for the logged run")
    parser.add_argument("--uses", type=Path, help="role assignment, defaults to corpus/uses.parquet")
    parser.add_argument("--engine-smoke-without-roles", action="store_true",
                        help="allow an engine smoke with no role file")
    parser.add_argument("--try-seed", type=int, default=0)
    parser.add_argument("--try-index", type=int, help="override selection with one fixed index for all IDs")
    parser.add_argument("--seed", type=int, default=0, help="draw seed namespace")

    parser.add_argument("--rule", choices=["paragraph", "line", "fixed"], default="paragraph")
    parser.add_argument("--target", type=int, default=512)
    parser.add_argument("--window", type=int, default=128)
    parser.add_argument("--include-empty", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--control", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--draws", type=int, default=32)
    parser.add_argument("--problems-in-flight", type=int, default=4,
                        help="rolling pool size; affects batching, never draw identities or seeds")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--max-bytes", type=int, default=3_000_000_000)
    parser.add_argument("--plan-only", action="store_true",
                        help="price the shard and save early-rule coverage for all selected IDs before sampling")
    parser.add_argument("--verify-smoke-plan", type=Path,
                        help="require a fresh worker to complete all requests in this saved plan")
    parser.add_argument("--early-fraction", type=float, default=COVERAGE_DEFAULTS["early_fraction"])
    parser.add_argument("--paragraph-guard", action=argparse.BooleanOptionalAction,
                        default=COVERAGE_DEFAULTS["paragraph_guard"])
    parser.add_argument("--coverage-written-min-chars", type=int, default=COVERAGE_DEFAULTS["coverage_written_min_chars"])
    parser.add_argument("--sizing", type=Path, default=SIZING)
    parser.add_argument("--tokens-per-second", type=float, default=9500)
    return parser.parse_args()


def dataset_manifest(args, ids, generation):
    uses = args.uses or args.corpus / "uses.parquet"
    role_hash = None
    if args.uses or uses.exists():
        assert_use(uses, ids, "early_credit_eval", rollout=args.rollout)
        role_hash = _sha(uses)
    elif not (args.plan_only or (args.engine_smoke_without_roles and args.verify_smoke_plan)):
        raise ValueError(f"No role file exists at {uses}; a real build requires an assignment. "
                         "Use --engine-smoke-without-roles with --verify-smoke-plan for an engine smoke.")
    engine_smoke = args.engine_smoke_without_roles or args.verify_smoke_plan is not None
    if engine_smoke and (len(ids) > 4 or not 1 <= args.draws <= 32 or args.shards != 1):
        raise ValueError("engine smoke requires at most four problems, 1 to 32 draws, and one shard")

    options = ("try_seed", "try_index", "seed", "rule", "target", "window",
               "include_empty", "control", "draws")
    config = {key: getattr(args, key) for key in options}
    config.update(cap=generation.model.max_new_tokens, temperature=generation.rollout.temperature,
                  control=args.control and args.rule == "paragraph")
    if args.try_index is not None and not 0 <= args.try_index < generation.rollout.samples:
        raise ValueError("fixed try index outside source tries")
    source = [Path(__file__), HERE / "early_credit_coverage.py", HERE / "early_credit_measure.py", HERE / "early_credit_storage.py",
              HERE / "early_credit_open.sbatch", HERE / "corpus_split.py", HERE / "stretch_boundaries_report.py",
              HERE / "stretch_boundaries.py", Path(data.__file__), Path(paths.__file__),
              Path(rewards.__file__), Path(rollout.__file__), Path(stretch_boundaries.__file__)]
    return dict(schema_version=1, selected_ids=ids, config=config, shards=args.shards, max_bytes=args.max_bytes,
                engine_smoke=engine_smoke, role_file_used=role_hash is not None,
                permitted_scoring="restart_checks_only" if engine_smoke or role_hash is None else "evaluation",
                id_list=str(args.ids.resolve()), id_list_sha256=_sha(args.ids), limit=args.limit,
                model=generation.model.path, rollout=str(args.rollout.resolve(strict=True)),
                ranks_sha256=_sha(args.corpus / "ranks.parquet"),
                uses_sha256=role_hash,
                generation_sha256=_sha(args.corpus / "code/generation.yaml"),
                sampler=OmegaConf.to_container(generation, resolve=True),
                source_text={str(f.relative_to(HERE.parents[1])): f.read_text() for f in source},
                versions={p: version(p) for p in ("vllm", "torch", "transformers", "math-verify")})


def _planned_records(args, manifest, rows, tokenizer, stops, owned, path):
    """Yield this shard’s records and write coverage for the entire selection when iteration completes."""
    if not 0 < args.early_fraction <= 1 or args.coverage_written_min_chars < 0:
        raise ValueError("invalid fraction or short-answer threshold for coverage")
    coverage = EarlyCoverage(COVERAGE_DEFAULTS | dict(
        early_fraction=args.early_fraction, paragraph_guard=args.paragraph_guard,
        coverage_written_min_chars=args.coverage_written_min_chars))
    requests = {}
    config = manifest["config"]
    for row in rows:
        record = plan(row, tokenizer, stops, config)
        pid = record["prompt_id"]
        coverage.add(record)
        requests[pid] = config["draws"] * len(record["prefixes"])
        if pid in owned:
            yield record

    report = dict(selected_ids=manifest["selected_ids"], rollout=manifest["rollout"], config=config,
                  requests_by_problem=requests, coverage_by_rule=coverage.tables)
    print_coverage(coverage.tables)
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    Path(stream.name).replace(path)


def _check_smoke(plan_path, completed, engine):
    expected = json.loads(plan_path.read_text())["requests_by_problem"]
    count = sum(expected.values())
    if completed != expected:
        raise ValueError(f"Record request counts differ from the plan: expected {expected}, got {completed}")
    submitted, finished = engine["submitted_requests"], engine["finished_requests"]
    if (submitted, finished) != (count, count):
        raise ValueError(f"Engine request counts differ from the plan: planned {count}, "
                         f"submitted {submitted}, finished {finished}")
    return dict(complete_records=len(completed), planned_requests=count)


def run(args):
    from transformers import AutoTokenizer

    all_ids = selected_ids(args.ids)
    if args.limit is not None and not 1 <= args.limit <= len(all_ids):
        raise ValueError("limit must be positive and available in the supplied list")
    ids = all_ids[:args.limit]
    if not 0 <= args.shard < args.shards <= len(ids) or not args.tokens_per_second > 0:
        raise ValueError("invalid shard assignment or throughput")
    if args.problems_in_flight < 1:
        raise ValueError("problems in flight must be positive")
    generation = OmegaConf.load(args.corpus / "code/generation.yaml")
    generation.model.path = str(MODEL.resolve(strict=True))
    manifest = dataset_manifest(args, ids, generation)
    config = manifest["config"]
    owned = set(ids[args.shard::args.shards])
    ranks = pd.read_parquet(args.corpus / "ranks.parquet", columns=["prompt_id"])
    rows = source_rows(Path(manifest["rollout"]), ranks, all_ids,
                       generation.rollout.samples, owned=ids if args.plan_only else owned)
    if not args.plan_only:
        paths.check_logged(paths.ROOT / "EXPERIMENT_LOG.md", "ssl-diag", args.output.name)
        bind_manifest(args.output, manifest)
        budget = DatasetBudget(args.output, ids, args.max_bytes)

    tok = AutoTokenizer.from_pretrained(generation.model.path, local_files_only=True)
    stops = rewards.stop_ids(tok, generation.model.path)
    bins = json.loads(args.sizing.read_text())["distance_cost_bins"]
    if args.plan_only:
        plan_path = args.output.with_name(args.output.name + "-plan-coverage.json")
        records = _planned_records(args, manifest, rows, tok, stops, owned, plan_path)
    else:
        engine = ContinuationEngine(generation, stops)
        records = measure(rows, tokenizer=tok, stops=stops,
                          engine=engine, config=config,
                          records_dir=args.output / "records", publish=budget.publish,
                          problems_in_flight=args.problems_in_flight)
    totals = {}
    completed = {}
    started = time.monotonic()
    visit = started
    for record in records:
        pid = record["prompt_id"]
        stats = price(record, bins, args.tokens_per_second)
        if not args.plan_only:
            path = args.output / "records" / pid[:2] / f"{pid}.json.gz"
            completed[pid] = sum(len(p["draws"]) for p in record["prefixes"])
            stats.update(completed_requests=completed[pid], bytes=path.stat().st_size, generated_tokens=sum(
                d["length"] for p in record["prefixes"] for d in p["draws"]))
        for key, value in stats.items():
            totals[key] = totals.get(key, 0) + value
        now = time.monotonic()
        timing = {"seconds_this_visit": now - visit} if args.plan_only else {"seconds_since_start": now - started}
        print(json.dumps(dict(prompt_id=pid, **timing, **stats)), flush=True)
        visit = time.monotonic()
    summary = dict(shard=args.shard, problems=len(owned), totals=totals,
                   mean_per_problem={k: v/len(owned) for k, v in totals.items()})
    if args.plan_only:
        summary["plan_coverage"] = str(plan_path)
    else:
        summary["engine"] = engine.report()
        if args.verify_smoke_plan:
            summary["plan_check"] = _check_smoke(args.verify_smoke_plan, completed, summary["engine"])
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    run(_args())
