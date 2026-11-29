"""Screen ranked problem texts before the owner chooses a duplicate cut or a use."""
import argparse
import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cache
from itertools import chain, islice
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from corpus_split import ROOT, SCREEN_CUTS, file_sha256, protected_ids


MAX_DOCUMENTS = 200
REPORT_CUTS = (("written", .9), ("written", .8), ("written", .7), ("written", .6), ("masked", .5))
PROTECTED = {
    "reader cache train": ("reader cache train",),
    "reader cache val": ("reader cache val",),
    "reader record": ("reader record", "reader held out", "reviewed pairs"),
    "pilot train": ("pilot train",),
    "pilot val": ("pilot val",),
    "development": ("bench/bench_meta", "bench/bench_cats", "bench/bench_points", "bench/belief"),
    "competition": ("anchors/anchors_comp", "competition tries", "competition points",
                    "points256r/belief_comp"),
}
EXTERNAL = {
    "MATH-500": ("math-500-test.arrow", "problem", 500),
    "AIME 2024": ("aime_2024-train.arrow", "Problem", 30),
}
PAIR_SCHEMA = pa.schema([
    ("left_id", pa.string()), ("right_id", pa.string()),
    ("left_set", pa.string()), ("right_sets", pa.list_(pa.string())),
    ("written", pa.float64()), ("masked", pa.float64()),
    ("left_text", pa.string()), ("right_text", pa.string()),
])


@dataclass(frozen=True)
class Document:
    pid: str
    text: str
    sets: tuple
    group: int | None = None  # Only ranked documents have an archived group here.


def documents(ranks, texts, rules, external):
    """One document per ID, retaining every protected membership for reporting."""
    members = defaultdict(list)
    for label, sources in PROTECTED.items():
        for pid in set.union(*(rules[source] for source in sources)):
            members[pid].append(label)
    if not ranks.prompt_id.is_unique or not texts.index.is_unique:
        raise ValueError("duplicate problem ID")
    if set(ranks.prompt_id) & members.keys():
        raise ValueError("a ranked ID is protected")

    groups = ranks.set_index("prompt_id")["group"].sort_index()
    docs = [Document(pid, texts.at[pid], ("ranked",), int(group)) for pid, group in groups.items()]
    docs.extend(Document(pid, texts.at[pid], tuple(labels)) for pid, labels in sorted(members.items()))
    for label, problems in external.items():
        docs.extend(Document(f"{label}#{i}", text, (label,)) for i, text in enumerate(problems))
    return docs


def external_texts(frozen):
    tests = {}
    for label, (name, column, size) in EXTERNAL.items():
        with pa.memory_map(str(frozen / name), "r") as source:
            reader = pa.ipc.open_stream(source)
            texts = [text for batch in reader for text in batch.column(column).to_pylist()]
        if len(texts) != size:
            raise ValueError(f"{name}: expected {size} problems, found {len(texts)}")
        tests[label] = texts
    return tests


def answer_keys(frozen):
    """Frozen gold answers, using the corpus first-answer spelling convention."""
    pool = pd.read_parquet(frozen / "pool.parquet", columns=["prompt_id", "answer"])
    if not pool.prompt_id.is_unique:
        raise ValueError("duplicate problem ID in the frozen pool")
    answers = pool.set_index("prompt_id").answer.to_dict()
    for label, (name, _, size) in EXTERNAL.items():
        column = "Answer" if label == "AIME 2024" else "answer"
        with pa.memory_map(str(frozen / name), "r") as source:
            values = pa.ipc.open_stream(source).read_all()[column].to_pylist()
        if len(values) != size:
            raise ValueError(f"{name}: wrong number of answer keys")
        answers.update((f"{label}#{i}", value) for i, value in enumerate(values))

    def normalize(value):
        if pd.isna(value):
            return ""
        key = re.sub(r"\s+", "", str(value))
        return (key.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
                .replace("\\left", "").replace("\\right", "").rstrip("."))

    return {pid: normalize(value) for pid, value in answers.items()}


def postings(shingle_sets):
    index = defaultdict(list)
    for i, grams in enumerate(shingle_sets):
        for gram in grams:
            index[gram].append(i)
    return {gram: ids for gram, ids in index.items() if len(ids) <= MAX_DOCUMENTS}


def jaccard(a, b):
    shared = len(a & b)
    return shared / (len(a) + len(b) - shared)


def scored_pairs(docs):
    """Any rare gram in either mode nominates a pair. Both scores use all grams."""
    from old_set_duplicates import shingles

    modes = [[shingles(doc.text, mask) for doc in docs] for mask in (False, True)]
    indexes = [postings(mode) for mode in modes]
    for i, left in enumerate(docs):
        if left.group is None:
            continue
        candidates = set()
        for mode, index in zip(modes, indexes):
            for gram in mode[i]:
                candidates.update(index.get(gram, ()))
        for j in sorted(candidates):
            right = docs[j]
            if right.group == left.group or (right.group is not None and j < i):
                continue
            a, b = (jaccard(mode[i], mode[j]) for mode in modes)
            yield (left.pid, right.pid, "ranked", right.sets, a, b, left.text[:300], right.text[:300])


def write_pairs(path, digest, pairs):
    schema = PAIR_SCHEMA.with_metadata({b"ranks_sha256": digest.encode(),
                                        b"max_document_frequency": str(MAX_DOCUMENTS).encode()})
    with NamedTemporaryFile(dir=path.parent) as tmp:
        with pq.ParquetWriter(tmp.name, schema, compression="zstd") as writer:
            while batch := list(islice(pairs, 16384)):
                writer.write_table(pa.Table.from_arrays(list(zip(*batch)), schema=schema))
        os.link(tmp.name, path)


def ranked_inputs(work):
    raw = (work / "ranks.parquet").read_bytes()
    ranks = pq.read_table(pa.BufferReader(raw), columns=["prompt_id", "group"]).to_pandas()
    return ranks, hashlib.sha256(raw).hexdigest()


def score(work, frozen, root, path):
    ranks, digest = ranked_inputs(work)
    texts = pd.read_parquet(frozen / "pool.parquet", columns=["prompt_id", "text"]).set_index("prompt_id")
    docs = documents(ranks, texts.text, protected_ids(root), external_texts(frozen))
    write_pairs(path, digest, scored_pairs(docs))


def cut_filter(written, masked):
    for cut in (written, masked):
        if cut is not None and not 0 <= cut <= 1:
            raise ValueError("similarity cut must be in [0, 1]")
    keep = ds.scalar(False)
    if written is not None:
        keep = ds.field("written") >= written
    if masked is not None:
        keep = keep | (ds.field("masked") > masked)
    return keep


def selected_pairs(dataset, written, masked, columns):
    batches = dataset.to_batches(columns=columns, filter=cut_filter(written, masked), use_threads=False)
    for batch in batches:
        yield from batch.to_pylist()


def decision(groups, pairs):
    parent = {}

    def root(group):
        while group in parent:
            group = parent[group]
        return group

    direct = defaultdict(set)
    for row in pairs:
        left = groups[row["left_id"]]
        if row["right_sets"] != ["ranked"]:
            direct[left].update(row["right_sets"])
            continue
        a, b = sorted((root(left), root(groups[row["right_id"]])))
        if a != b:
            parent[b] = a

    units = defaultdict(list)
    for group in sorted(parent.keys() | set(parent.values())):
        units[root(group)].append(group)
    protected = defaultdict(set)
    for group, memberships in direct.items():
        protected[root(group)].update(memberships)
    by_set = defaultdict(list)
    for pid, group in sorted(groups.items()):
        for label in protected.get(root(group), ()):
            by_set[label].append(pid)
    excluded = sorted({pid for ids in by_set.values() for pid in ids})
    return {"excluded": excluded, "excluded_by_set": by_set, "units": sorted(units.values())}


REFINED_LABELS = {
    "content >= 0.5 (not read one by one)": True,
    "read: copy, rewording or numeric variant": True,
    "template only (content < 0.2)": False,
    "read: different problems": False,
}


def refined_pairs(pairs, labelled):
    keys = ["left_id", "right_id"]
    labels = pd.read_parquet(labelled, columns=[*keys, "label"])
    nominations = pd.DataFrame(pairs, columns=[*keys, "right_sets"])
    joined = nominations.merge(labels, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined._merge.eq("both").all() or not joined.label.isin(REFINED_LABELS).all():
        raise ValueError("refined labels must cover exactly the nominated pairs with known labels")
    return joined.loc[joined.label.map(REFINED_LABELS)].to_dict("records")


def keyed_protected_pairs(dataset, keys):
    floor = (ds.field("written") >= .3) | (ds.field("masked") >= .3)
    columns = ["left_id", "right_id", "right_sets", "written", "masked"]
    for batch in dataset.to_batches(columns=columns, filter=floor, use_threads=False):
        for row in batch.to_pylist():
            score = max(row["written"], row["masked"])
            left, right = keys[row["left_id"]], keys[row["right_id"]]
            equal_key = bool(left) and left == right
            if (row["written"] >= .6 or row["masked"] >= .5 or
                    (row["right_sets"] != ["ranked"] and score >= .4) or equal_key):
                yield row, equal_key


def content_lookup(frozen, ranked_ids):
    """Return the full-text masked shingles below the ranked boilerplate cutoff."""
    from old_set_duplicates import shingles

    pool = pd.read_parquet(frozen / "pool.parquet", columns=["prompt_id", "text"])
    texts = pool.set_index("prompt_id").text.to_dict()
    for label, problems in external_texts(frozen).items():
        texts.update((f"{label}#{i}", text) for i, text in enumerate(problems))
    frequency = Counter(gram for pid in ranked_ids for gram in shingles(texts[pid], True))
    boilerplate = {gram for gram, n in frequency.items() if n > .01 * len(ranked_ids)}

    @cache
    def content(pid):
        return shingles(texts[pid], True) - boilerplate

    return content


def content_pairs(candidates, frozen, ranked_ids, *, content=None):
    """Require informative overlap. A matching gold key corroborates a weaker text match."""
    if content is None:
        content = content_lookup(frozen, ranked_ids)
    for row, equal_key in candidates:
        left, right = content(row["left_id"]), content(row["right_id"])
        if left.isdisjoint(right):
            continue
        if equal_key or jaccard(left, right) >= .2:
            yield row


def new_content_pairs(dataset, keys, content):
    """Nominate scored pairs outside the previous key and protected score bands."""
    columns = ["left_id", "right_id", "right_sets", "written", "masked"]
    below_old_bands = (ds.field("written") < .4) & (ds.field("masked") < .4)
    for batch in dataset.to_batches(columns=columns, filter=below_old_bands, use_threads=False):
        rows = batch.to_pandas(use_threads=False)
        left, right = rows.left_id.map(keys), rows.right_id.map(keys)
        if left.isna().any() or right.isna().any():
            raise ValueError("missing frozen answer-key record")
        equal = left.ne("") & left.eq(right)
        below = rows.written.lt(.3) & rows.masked.lt(.3)
        # The old rule already takes equal keys above this boundary. For
        # differing keys in the intermediate band, check protected partners only.
        candidates = rows.assign(equal_key=equal).loc[(equal & below) | (~equal & ~below)]
        for row in candidates.itertuples(index=False):
            sets = list(row.right_sets)
            if not row.equal_key and sets == ["ranked"]:
                continue
            a, b = content(row.left_id), content(row.right_id)
            similarity = 0. if a.isdisjoint(b) else jaccard(a, b)
            if similarity >= (.15 if row.equal_key else .30):
                yield {**row._asdict(), "right_sets": sets, "content": similarity}


def decide(work, path, out, cut, labelled=None):
    if cut not in SCREEN_CUTS or (cut == "refined") != (labelled is not None):
        raise ValueError("choose a named cut; only refined requires labelled nominations")
    ranks, digest = ranked_inputs(work)
    dataset = ds.dataset(path, format="parquet")
    if dataset.schema.metadata.get(b"ranks_sha256") != digest.encode():
        raise ValueError("scored pairs belong to a different rank manifest")
    groups = dict(ranks[["prompt_id", "group"]].itertuples(index=False, name=None))
    pairs = selected_pairs(dataset, .6, .5, ["left_id", "right_id", "right_sets"])
    inputs = {"pairs_sha256": file_sha256(path)}
    cuts = {"name": cut, "written": .6, "masked": .5}
    if cut in ("answer_content", "content_nomination"):
        frozen = work / "code"
        files = ["pool.parquet", *(name for name, _, _ in EXTERNAL.values())]
        inputs["frozen_inputs_sha256"] = {name: file_sha256(frozen / name) for name in files}
        keys = answer_keys(frozen)
        content = content_lookup(frozen, ranks.prompt_id)
        candidates = keyed_protected_pairs(dataset, keys)
        pairs = content_pairs(candidates, frozen, ranks.prompt_id, content=content)
        cuts.update(masked_inclusive=True, equal_key_min=.3, protected_min=.4,
                    max_content_document_fraction=.01, require_shared_content=True,
                    different_key_min_content=.2)
        if cut == "content_nomination":
            pairs = chain(pairs, new_content_pairs(dataset, keys, content))
            cuts.update(equal_key_content_nomination=.15,
                        protected_different_key_min_score=.30, protected_different_key_min_content=.30)
    elif labelled is not None:
        pairs = refined_pairs(pairs, labelled)
        inputs["labels_sha256"] = file_sha256(labelled)
    result = decision(groups, pairs)
    result.update(ranks_sha256=digest, cuts=cuts, **inputs)
    with NamedTemporaryFile(mode="w", dir=out.parent) as tmp:
        json.dump(result, tmp, sort_keys=True, indent=2, allow_nan=False)
        tmp.write("\n")
        tmp.flush()
        os.link(tmp.name, out)


def report(path):
    dataset = ds.dataset(path, format="parquet")
    print("Counts are unique pairs within each row. Protected memberships can overlap.")
    headings = [f"{key} {'>' if key == 'masked' else '>='} {cut:g}" for key, cut in REPORT_CUTS]
    print("| Partner | " + " | ".join(headings) + " |")
    print("|---|" + "---:|" * len(headings))
    totals, examples = [], []
    for mode, cut in REPORT_CUTS:
        rows = list(selected_pairs(dataset, cut if mode == "written" else None,
                                   cut if mode == "masked" else None, PAIR_SCHEMA.names))
        counts = Counter(label for row in rows for label in row["right_sets"])
        counts["unique protected"] = len(rows) - counts["ranked"]
        counts["all pairs"] = len(rows)
        totals.append(counts)
        examples.append(sorted(rows, key=lambda row: (row[mode], row["left_id"], row["right_id"]))[:10])
    for label in (*PROTECTED, *EXTERNAL, "unique protected", "ranked", "all pairs"):
        print(f"| {label} | " + " | ".join(str(c[label]) for c in totals) + " |")

    for heading, rows in zip(headings, examples):
        print(f"\n### Ten lowest at {heading}\n")
        for row in rows:
            print(f"- {row['left_id']} / {row['right_id']} ({', '.join(row['right_sets'])}), "
                  f"written {row['written']:.6f}, masked {row['masked']:.6f}")
            for side in ("left_text", "right_text"):
                print("    " + row[side].replace("\n", "\n    "))


def residual_excerpt(text):
    """Keep the first 400 source characters literally inside a fenced block."""
    first = text[:400]
    fence = "```"
    while fence in first:
        fence += "`"
    return f"{fence}\n{first}\n{fence}\n"


def residual(work, assignment, output, *, seed=20261127, root=ROOT):
    """Draw 150 evaluation problems and find exact neighbors for independent review."""
    import random
    from heapq import nsmallest

    from old_set_duplicates import shingles

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)

    ranks, rank_digest = ranked_inputs(work)
    assigned = pq.read_table(assignment, use_threads=False)
    metadata = assigned.schema.metadata
    if metadata[b"ranks_sha256"].decode() != rank_digest:
        raise ValueError("assignment uses a different frozen rank table")
    rows = assigned.to_pandas()
    eligible = sorted(rows.loc[rows.use.eq("early_credit_eval"), "prompt_id"])
    sampled = random.Random(seed).sample(eligible, 150)
    training = set(rows.loc[rows.use.eq("reader_train"), "prompt_id"])
    frozen = work / "code"
    pool = pd.read_parquet(frozen / "pool.parquet", columns=["prompt_id", "text"])
    all_docs = documents(ranks, pool.set_index("prompt_id").text,
                         protected_ids(root), external_texts(frozen))
    by_id = {doc.pid: doc for doc in all_docs}
    references = sorted((doc for doc in all_docs if doc.group is None or doc.pid in training),
                        key=lambda doc: doc.pid)
    keys = answer_keys(frozen)
    masked = {doc.pid: shingles(doc.text, True) for doc in all_docs}
    content = content_lookup(frozen, ranks.prompt_id)
    needed = {doc.pid for doc in references} | set(sampled)
    written = {pid: shingles(by_id[pid].text, False) for pid in needed}

    def content_similarity(left, right):
        return 0. if left.isdisjoint(right) else jaccard(left, right)

    lines = ["# Residual sample for independent reading\n",
             f"Drawn uniformly without replacement with Python random.Random({seed}).sample "
             f"from the sorted IDs of all {len(eligible):,} early-evaluation problems in the dry assignment. "
             "The sample has 150 problems. Outcomes, keys and similarity scores did not affect selection.\n",
             f"Each sampled problem was compared exhaustively with {len(references):,} documents, "
             f"comprising {len(training):,} surviving reader-training problems and "
             f"{len(references) - len(training):,} protected documents. Protected membership includes "
             "reader training/checking caches, reader exclusion records, pilot training/checking, "
             "development, competition, MATH-500 and AIME 2024. Repeated protected memberships "
             "share one document. All answer keys were eligible.\n",
             "For each sampled problem, the first three candidates maximize content similarity. "
             "The fourth maximizes plain written three-word similarity and can repeat one of the first three. "
             "Ties use ascending document ID. The search includes zero-overlap pairs and uses no "
             "rare-shingle nomination filter. Similarities use the complete texts.\n",
             "Written similarity is Jaccard similarity of unmasked three-word shingle sets. "
             "Masked similarity masks digit tokens before making shingles. Content similarity removes "
             "masked shingles occurring in more than 1% of all frozen ranked problems, then computes "
             "Jaccard similarity. Empty content unions receive zero. "
             "\n",
             "Keys use the frozen answer normalization from corpus_screen.answer_keys. "
             "Each fenced excerpt contains the first 400 characters of its complete source text. "
             "Shorter texts appear in full. No pair in this file has been labeled by the sampler. "
             "An independent reader should consult the complete source when an excerpt is insufficient.\n",
             f"Dry assignment `{assignment}`\n",
             f"Dry-assignment SHA-256 `{file_sha256(assignment)}`\n",
             f"Rank SHA-256 `{rank_digest}`\n",
             f"Cut `{metadata[b'screen_cut'].decode()}` and rank thresholds "
             f"`{metadata[b'rank_thresholds'].decode()}`\n",
             f"Frozen texts `{frozen}`\n",
             f"Sampler SHA-256 `{file_sha256(Path(__file__))}`\n"]
    for number, pid in enumerate(sampled, 1):
        query = by_id[pid]
        scores = [(doc.pid, content_similarity(content(pid), content(doc.pid)),
                   jaccard(written[pid], written[doc.pid]),
                   jaccard(masked[pid], masked[doc.pid])) for doc in references]
        best_content = nsmallest(3, scores, key=lambda score: (-score[1], score[0]))
        best_written = min(scores, key=lambda score: (-score[2], score[0]))
        lines.extend([f"## Sample {number} — {pid}\n",
                      f"Use `early_credit_eval`. Key `{json.dumps(keys[pid], ensure_ascii=False)}`. "
                      f"Complete text has {len(query.text):,} characters.\n", residual_excerpt(query.text)])
        candidates = [(f"Content neighbor {i}", value) for i, value in enumerate(best_content, 1)]
        candidates.append(("Written neighbor", best_written))
        for kind, (other_id, content_score, written_score, masked_score) in candidates:
            other = by_id[other_id]
            memberships = "reader_train" if other_id in training else ", ".join(other.sets)
            lines.extend([f"### {kind} — {other_id}\n",
                          f"Use or protected sets `{memberships}`. "
                          f"Key `{json.dumps(keys[other_id], ensure_ascii=False)}`. "
                          f"Content {content_score:.6f}, written {written_score:.6f}, masked {masked_score:.6f}. "
                          f"Complete text has {len(other.text):,} characters.\n", residual_excerpt(other.text)])
    output.write_text("\n".join(lines))
    print(json.dumps({"sampled": len(sampled), "eligible": len(eligible),
                      "references": len(references), "training": len(training),
                      "protected": len(references) - len(training), "output": str(output)}))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="stage", required=True)
    scoring = cmd.add_parser("score")
    scoring.add_argument("--historical-code", type=Path, required=True, help="frozen arrows and pool.parquet")
    scoring.add_argument("--root", type=Path, default=ROOT)
    choosing = cmd.add_parser("decide")
    choosing.add_argument("--cut", choices=SCREEN_CUTS, required=True)
    choosing.add_argument("--labelled", type=Path, help="required for refined only")
    choosing.add_argument("--decisions", type=Path, required=True)
    for stage in (scoring, choosing):
        stage.add_argument("work", type=Path)
    for stage in (scoring, choosing, cmd.add_parser("report")):
        stage.add_argument("--pairs", type=Path, required=True)
    sampling = cmd.add_parser("residual")
    sampling.add_argument("work", type=Path)
    sampling.add_argument("--assignment", type=Path, required=True)
    sampling.add_argument("--output", type=Path, required=True)
    sampling.add_argument("--seed", type=int, default=20261127)
    sampling.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.stage == "residual":
        residual(args.work, args.assignment, args.output, seed=args.seed, root=args.root)
    elif args.stage == "score":
        score(args.work, args.historical_code, args.root, args.pairs)
    elif args.stage == "report":
        report(args.pairs)
    else:
        decide(args.work, args.pairs, args.decisions, args.cut, args.labelled)


if __name__ == "__main__":
    main()
