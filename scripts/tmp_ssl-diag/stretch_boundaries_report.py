"""Compare paragraph, line and fixed-token boundaries for early spans in sampled responses.
Select one try (a sampled response) per problem. Print JSON with span widths, early coverage and token budgets.
--open-ids lists one prompt ID per line and includes matched spans in the report. --continuations scores the
1,024-token paragraph target with a 256-token window against the line and fixed rules on these same tries.

Usage: python scripts/tmp_ssl-diag/stretch_boundaries_report.py [--rollout DIR] [--model DIR]
       [--open-ids FILE [--continuations JSONL]]
"""
import argparse
import json
import random
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from functools import cache
from itertools import product
from os.path import commonprefix
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import pyarrow.parquet as pq

from shape_rl.rewards import _first_box, first_answer, stop_ids
from stretch_boundaries import _marks, _select

ROOT = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng")
CORPUS = ROOT / "shape-rl/outputs/ssl-diag/corpus2-tries"
MODEL = ROOT / (".cache/huggingface/hub/models--Qwen--Qwen3.5-4B/snapshots/"
                "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a")
RULES = [(r, t, 0) for t in (512, 1024) for r in ("line", "fixed")]
PARAGRAPHS = [("paragraph", t, w) for t, w in product((512, 1024), (128, 256))]
DRAWS = (8, 16, 32, 64)
CAP = 16384
SEPARATOR = re.compile(r"\n(?:[ \t]*\r?\n)+")


class AnswerLimits(NamedTuple):
    early: int
    old: int
    source: str
    size: str
    intervening: Callable[[int], int]


def answer_limits(tok, ids):
    """Return inclusive half-distance and fixed-distance token cutoffs, or None if the response has no box."""
    box_token, _, answer = first_answer(tok, ids, set())
    if answer is None:
        return None
    _, text, box = _first_box(tok, ids, set())
    # Search the complete pre-box text so a partial number such as 2 in 24 cannot match the answer.
    pattern = r"(?<![0-9A-Za-z.])" + re.escape(answer) + r"(?![0-9A-Za-z])"
    written = re.compile(pattern).search(text, 0, box[0])
    onset = written.start() if written else box[0]

    def cover(nchars):
        prefix = text[:nchars]
        def contains(end):
            return tok.decode(ids[:end], clean_up_tokenization_spaces=False).startswith(prefix)
        return bisect_left(range(len(ids) + 1), True, key=contains)

    def before(char):
        end = cover(char + 1) - 1
        while end and not text[:char].startswith(tok.decode(ids[:end], clean_up_tokenization_spaces=False)):
            end -= 1
        return end

    breaks = [m.end() for m in SEPARATOR.finditer(text[:onset])]
    paragraph = breaks[-1] if breaks else 0
    half = min(before(onset) // 2, before(paragraph))
    old_anchor = min(cover(written.end()), box_token) if written else box_token
    size = "long"
    if len(answer.strip()) <= 2:
        size = "short_numeric" if re.fullmatch(r"[+-]?\d+", answer.strip()) else "other_short"

    @cache
    def intervening(end):
        # Count complete paragraphs between the token boundary and the paragraph containing the answer.
        char = len(tok.decode(ids[:end], clean_up_tokenization_spaces=False))
        return max(0, len(breaks) - 1 - bisect_left(breaks, char))

    return AnswerLimits(half, old_anchor - 1025, "written" if written else "first_box", size, intervening)


def sampled_tries(shards, seed, open_ids):
    seen = set()
    for shard in shards:
        table = pq.ParquetFile(shard)
        for batch in table.iter_batches(batch_size=16, columns=["prompt_id", "sample_ids"], use_threads=False):
            for problem, samples in zip(*batch.columns):
                pid = problem.as_py()
                if open_ids is not None and pid not in open_ids:
                    continue
                if pid in seen:
                    raise ValueError(f"duplicate problem {pid} in {shard}")
                seen.add(pid)
                # Seeding by problem ID makes selection independent of shard order.
                index = random.Random(f"{seed}/{pid}").randrange(len(samples.values))
                yield pid, index, samples.values[index].as_py()


def distribution(values):
    if not values:
        return {"count": 0}
    names = ("min", "p10", "p50", "p90", "p99", "max")
    quantiles = np.quantile(values, (0, .1, .5, .9, .99, 1)).tolist()
    return dict(count=len(values), mean=float(np.mean(values)), **dict(zip(names, quantiles)))


def price(rows):
    """Upper-bound generated suffix tokens. Each problem supplies (number of distinct prefixes, sum of cap - t).
    Shared endpoints cost once per draw. Multiply the summed remaining allowances by each draw count separately.
    """
    points = sum(p for p, _ in rows)
    tokens = sum(t for _, t in rows)
    return dict(problems=len(rows), distinct_endpoints_total=points,
                mean_distinct_endpoints=points / len(rows) if rows else None,
                mean_remaining_tokens_per_endpoint=tokens / points if points else None,
                generated_tokens_total={n: n * tokens for n in DRAWS},
                generated_tokens_per_problem={n: n * tokens / len(rows) if rows else None for n in DRAWS})


def prefix_cost(spans):
    points = {p for span in spans for p in span}
    return len(points), sum(CAP - p for p in points)


def matched(arms, target):
    """Return every (paragraph, line, fixed) span triple in fixed-grid order for one try.
    The ranges of starts, ends and widths must each be at most target/4 tokens across the three spans.
    """
    caliper = target // 4
    result = []
    for a, b in arms["fixed"]:
        candidates = []
        for arm in ("paragraph", "line"):
            # The tolerance is less than half the grid spacing, so a candidate can match only one fixed endpoint.
            candidates.append([(u, v) for u, v in arms[arm] if abs(v - b) <= caliper])
        for p, l in product(*candidates):
            triple = (p, l, (a, b))
            features = [(u, v, v-u) for u, v in triple]
            if all(max(f) - min(f) <= caliper for f in zip(*features)):
                result.append(triple)
    return result


def key(config):
    rule, target, window = config
    return f"{rule}-{target}" + (f"-{window}" if window else "")


def examples_at(reservoir, rng, offset, spans, tok, ids, pid, index):
    for count, (start, end) in enumerate(spans, offset + 1):
        slot = count - 1 if count <= 10 else rng.randrange(count)
        if slot >= 10:
            continue
        before = tok.decode(ids[:end], clean_up_tokenization_spaces=False)
        after = tok.decode(ids[end:], clean_up_tokenization_spaces=False)
        full = tok.decode(ids, clean_up_tokenization_spaces=False)
        crossing = ""
        if before + after != full:
            before = commonprefix((full, before))
            rest = full[len(before):]
            after = commonprefix((rest[::-1], after[::-1]))[::-1]
            crossing = rest[:len(rest)-len(after)]
        row = dict(prompt_id=pid, try_index=index, start=start, end=end,
                   before=before[-80:], after=after[:80], text_crossing_cut=crossing)
        if slot == len(reservoir):
            reservoir.append(row)
        else:
            reservoir[slot] = row


def measure_rule(stats, bounds, limits, rng, tok, ids, pid, index):
    spans = []
    group = "boxed" if limits else "no_box"
    start = 0
    for boundary in bounds:
        width = boundary.end - start
        if boundary.kind == "fragment":
            stats["fragments"].append(width)
        else:
            spans.append((start, boundary.end))
            stats["widths"].append(width)
            stats["paragraph_hits"] += boundary.paragraph_end
            stats["display_cuts"] += boundary.in_display
        start = boundary.end
    stats["counts"][group].append(len(spans))
    examples_at(stats["examples"], rng, len(stats["widths"]) - len(spans), spans, tok, ids, pid, index)
    if not limits:
        return []
    for name, cutoff in zip(("early", "old"), limits[:2]):
        eligible = [span for span in spans if span[1] <= cutoff]
        stats["early_counts"][name].append(len(eligible))
        stats["size_coverage"][name, limits.size].append(len(eligible))
        stats["distance"][name].extend(limits.intervening(end) for _, end in eligible)
        if len(eligible) >= 3:
            stats["costs"][name].append(prefix_cost(eligible))
            stats["eligible_ends"][name].append(len(eligible))
    return [span for span in spans if span[1] <= limits.early]


def rule_stats():
    return dict(widths=[], fragments=[], paragraph_hits=0, display_cuts=0, counts=defaultdict(list),
                early_counts=defaultdict(list), costs=defaultdict(list), eligible_ends=defaultdict(list),
                examples=[], size_coverage=defaultdict(list), distance=defaultdict(list))


def rule_report(stats, problems):
    widths = stats["widths"]
    by_group = stats["counts"]
    result = dict(complete_width_tokens=distribution(widths), final_fragment_tokens=distribution(stats["fragments"]),
                  complete_per_try={g: distribution(by_group[g]) for g in ("boxed", "no_box")},
                  complete_per_try_all=distribution(by_group["boxed"] + by_group["no_box"]),
                  paragraph_end_share=stats["paragraph_hits"] / len(widths) if widths else None,
                  complete_cuts_in_recognized_displays=stats["display_cuts"], examples=stats["examples"])
    for name in ("early", "old"):
        costs = stats["costs"][name]
        counts = stats["early_counts"][name]
        result[name] = dict(three_plus_problems=len(costs), share_of_sampled=len(costs)/problems if problems else None,
                            share_of_boxed=len(costs)/len(counts) if counts else None,
                            early_ends_per_boxed_try=distribution(counts),
                            early_ends_per_measured_problem=distribution(stats["eligible_ends"][name]),
                            intervening_paragraphs_per_early_end=distribution(stats["distance"][name]),
                            by_answer_size={}, sampling=price(costs))
        for size in ("short_numeric", "other_short", "long"):
            group = stats["size_coverage"][name, size]
            enough = sum(n >= 3 for n in group)
            result[name]["by_answer_size"][size] = dict(boxed_problems=len(group), three_plus=enough,
                                                         share=enough / len(group) if group else None)
    return result


def compare(rows, config, arms, pid, index, record):
    _, target, _ = config
    triples = matched({r: arms[c] for r, c in (("paragraph", config), ("line", ("line", target, 0)),
                                               ("fixed", ("fixed", target, 0)))}, target)
    rows["counts"].append(len(triples))
    if len(triples) < 3:
        return
    by_arm = list(zip(*triples))
    all_spans = [span for arm in by_arm for span in arm]
    rows["costs"].append(prefix_cost(all_spans))
    rows["separate_prefixes"] += sum(prefix_cost(arm)[0] for arm in by_arm)
    for triple in triples:
        for k, feature in enumerate(zip(*[(u, v, v-u) for u, v in triple])):
            rows["ranges"][k].append(max(feature) - min(feature))
    if record:
        rows["plan"].append(dict(prompt_id=pid, try_index=index,
                                 arms=dict(zip(("paragraph", "line", "fixed"), by_arm))))


def match_report(rows, problems, record):
    costs = price(rows["costs"])
    result = dict(matched_triples_per_try=distribution(rows["counts"]), measured_problems=len(rows["costs"]),
                  share_of_sampled=len(rows["costs"])/problems if problems else None,
                  max_pairwise_token_differences=dict(zip(("start", "end", "width"), map(distribution, rows["ranges"]))),
                  endpoints_saved_by_sharing=rows["separate_prefixes"] - costs["distinct_endpoints_total"],
                  sampling=costs)
    if record:
        result["matched_stretches"] = rows["plan"]
    return result


def read_draws(path):
    """Map each (prompt_id, try_index, end) in the JSONL input to binary outcomes in draw order."""
    draws = {}
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            point = row["prompt_id"], row["try_index"], row["end"]
            values = row["outcomes"]
            if point in draws or len(values) not in DRAWS or any(v not in (0, 1) for v in values):
                raise ValueError(f"duplicate endpoint or invalid first-box outcomes: {point}")
            draws[point] = values
    return draws


def paired_agreement(plan, draws, seed):
    """Split draw indices into two equal halves at each prefix, reusing both halves at shared endpoints.
    Rank each half's end-minus-start success rates within a try. Constant changes in either half give no rank.
    Average paired rank differences over problems with ranks for all three rules. With two or more such problems,
    report the 2.5th and 97.5th percentiles from 2,000 whole-problem resamples.
    """
    from scipy.stats import spearmanr

    arms = ("paragraph", "line", "fixed")
    constant = {arm: [0, 0] for arm in arms}
    rankable = Counter()
    common = []
    draw_counts = set()
    for row in plan:
        prefix = row["prompt_id"], row["try_index"]
        score = []
        for arm in arms:
            spans = row["arms"][arm]
            points = {t for span in spans for t in span}
            values = {t: draws[(*prefix, t)] for t in points}
            draw_counts.update(map(len, values.values()))
            if len(draw_counts) != 1:
                raise ValueError("each measured endpoint must use the same number of draws")
            halves = {t: np.asarray(v).reshape(2, -1).mean(axis=1) for t, v in values.items()}
            changes = np.stack([halves[b] - halves[a] for a, b in spans])
            flat = np.ptp(changes, axis=0) == 0
            for h in range(2):
                constant[arm][h] += int(flat[h])
            rho = None if flat.any() else float(spearmanr(*changes.T).statistic)
            rankable[arm] += int(rho is not None)
            score.append(rho)
        if None not in score:
            common.append(score)

    result = dict(draws_per_endpoint=next(iter(draw_counts), None), measured_problems=len(plan),
                  rankable_problems={a: rankable[a] for a in arms}, constant_half_counts=constant,
                  rankable_share={a: rankable[a]/len(plan) if plan else None for a in arms},
                  common_rankable_problems=len(common), paired={})
    if common:
        scores = np.asarray(common)
        result["common_mean_agreement"] = dict(zip(arms, scores.mean(axis=0).tolist()))
        gaps = scores[:, :1] - scores[:, 1:]
        rng = np.random.default_rng(seed)
        boot = [gaps[rng.integers(len(gaps), size=len(gaps))].mean(axis=0)
                for _ in range(2000)] if len(gaps) > 1 else []
        for j, arm in enumerate(arms[1:]):
            ci = np.quantile(np.asarray(boot)[:, j], [.025, .975]).tolist() if boot else None
            result["paired"][f"paragraph_minus_{arm}"] = dict(mean=float(gaps[:, j].mean()), ci95=ci)
    return result


DESIGN = {
    "budget": "Generated suffix tokens only. Use the original 16384-token cap minus exclusive prefix length. "
              "This upper bound does not assume an independent continuation follows the observed ending. "
              "Sample both ends, including zero, once per try and position. Each n is a separate budget.",
    "boundaries": "Strip one terminal stop ID. LF and CRLF end lines; a blank line can contain spaces/tabs. "
                  "Recognize literal dollar-pair, bracket and standard named TeX displays. Text-aligned rules "
                  "suppress cuts inside them; the literal fixed grid flags those cuts. Code, custom macros and "
                  "malformed markup may be ambiguous. Report any character spanning a sampled cut separately.",
    "selection": "One uniform seeded index per prompt ID. Keep no-box tries in the all-problem denominator. "
                 "Widths and paragraph shares use complete ends. Fragment widths are separate. "
                 "Examples are a uniform reservoir of up to ten complete ends per rule setting.",
    "early": "Exclusive end <= half the complete tokens before first written-answer onset and <= the start "
             "of its paragraph. Old: end strictly more than 1024 before completion of the first standalone "
             "written match. Both use first box onset as fallback. No-box tries have no answer-relative label.",
    "answer_detection": (
        "Use rewards.first_answer and the archived cat_written standalone pattern. Search the pre-box text "
        "once with its full right context. The old cutoff uses box onset if the match shares its token. "
        "Report short answers (up to two stripped characters), including short integers, separately."
    ),
    "matching": "Within each try require all three rules' starts, ends and widths each to span at most target/4 "
                "tokens. Keep all ordered triples if at least three qualify. Inspect residual differences. "
                "Equal counts and draws per arm. Primary sizing uses 1024/256. Other settings are sensitivities.",
    "agreement": "On open IDs draw n independent continuations per distinct unmodified prefix, with original "
                 "decoding, remaining cap and first-box grading. Reuse identical prefixes across arms and "
                 "adjoining stretches. Split draw indices in half once. In each half subtract start success "
                 "rate from end success rate. Compute midrank Spearman between halves within each try and arm. "
                 "Report constant-half counts and rankable share for each arm. Compare on problems where both "
                 "halves vary in all arms. Average paragraph-minus-line and paragraph-minus-fixed differences "
                 "equally over these problems, with paired 95% percentile intervals from 2000 problem bootstrap samples. "
                 "Agreement requires new continuation outcomes.",
}


def survey(shards, tok, stops, seed, open_ids=None):
    stats = {c: rule_stats() for c in RULES + PARAGRAPHS}
    rngs = {c: random.Random(f"{seed}/examples/{key(c)}") for c in stats}
    matches = {c: dict(counts=[], costs=[], separate_prefixes=0, ranges=[[], [], []], plan=[]) for c in PARAGRAPHS}
    groups = Counter()
    for pid, index, ids in sampled_tries(shards, seed, open_ids):
        if ids and ids[-1] in stops:
            ids = ids[:-1]
        if len(ids) > CAP:
            raise ValueError(f"{pid}: try exceeds corpus generation cap")
        limits = answer_limits(tok, ids)
        group = f"{limits.source}/{limits.size}" if limits else "no_box"
        groups[group] += 1
        marks = list(_marks(ids, tok, 512))
        arms = {c: measure_rule(stats[c], _select(marks, *c), limits, rngs[c], tok, ids, pid, index) for c in stats}
        for c in PARAGRAPHS:
            compare(matches[c], c, arms, pid, index, open_ids is not None)

    problems = sum(groups.values())
    if open_ids is not None and problems != len(open_ids):
        raise ValueError(f"found {problems} of {len(open_ids)} requested open IDs in finished shards")
    return dict(sampled_problems=problems, answer_category_counts=groups, protocol=DESIGN,
                rules={key(c): rule_report(s, problems) for c, s in stats.items()},
                three_way={key(c): match_report(s, problems, open_ids is not None) for c, s in matches.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout", type=Path, default=CORPUS / "raw/all/rollout")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--open-ids", type=Path, help="approved open prompt IDs, one per line; emit their matched design")
    parser.add_argument("--continuations", type=Path,
                        help="score the open 1024/256 comparison from first-box outcome JSONL (see read_draws)")
    args = parser.parse_args()
    if args.continuations and not args.open_ids:
        parser.error("--continuations requires the corresponding --open-ids")
    open_ids = set(args.open_ids.read_text().splitlines()) if args.open_ids else None
    shards = sorted(args.rollout.glob("s[0-9][0-9][0-9].prompts.parquet"))
    if not shards:
        parser.error(f"no finished prompts shards in {args.rollout}")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    stops = stop_ids(tok, str(args.model))
    result = survey(shards, tok, stops, args.seed, open_ids)
    result.update(seed=args.seed, model=str(args.model), rollout=str(args.rollout),
                  finished_shards=[p.name for p in shards], open_ids=str(args.open_ids) if args.open_ids else None,
                  scope="open IDs" if args.open_ids else "whole-corpus sizing")
    if args.continuations:
        plan = result["three_way"]["paragraph-1024-256"]["matched_stretches"]
        result["open_agreement_1024_256"] = paired_agreement(plan, read_draws(args.continuations), args.seed)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
