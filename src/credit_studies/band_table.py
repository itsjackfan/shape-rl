"""Compare how well readers rank changes in the chance of a correct answer between scored positions.
Each reader uses an adapter on a short answer prompt and maps state similarities to answer-category logits.

Usage: python -m credit_studies.band_table UPDATE [--arms NAME[=FOLDER] ...] [--groups LABEL=NAME+NAME ...]
On the old set (development problems), each pre-answer band needs at least ten spans with shared finite endpoints.
All includes every finite pre-answer span. Early needs ten spans ending over 1,024 tokens before the first answer.
Group rows average ranks inside each problem before weighting by spans.
Paired intervals resample problems while keeping the readers fixed. The JSON and text tables also report
variation across seeds and repeats at the requested update.

N points, S spans.
"""
import argparse
import hashlib
import json
import os
import re
import sys
from itertools import combinations
from pathlib import Path

if __name__ == "__main__":
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from credit import metrics
from credit.data import A_ROOT
from credit_studies import yardstick

SCORES = A_ROOT / "adapter/eval_iter"
TABLES = A_ROOT / "adapter/diag/task1_baseline"

LAUNCHES = {f"baseline_cur_s{s}_{launch}": s for s in (1, 2, 3) for launch in "ab"}
EARLIER = ("rate_control_s1", "rate_control_s1_repeat", "rate_control_s2",
           "data_half_s1", "data_half_s1_r2")
OFF = "adapter off"
LENGTH = "outcome and length"
HALVES = "continuation halves"
MEAN = "interim launch mean"
BASES = (OFF, LENGTH)
ARM_BASES = (*BASES, "baseline_cur_s1_a", "baseline_cur_s1_b")
SPREAD = ("sample SD", "mean same-seed gap", "mean different-seed gap",
          "repeat variance", "seed variance")
SETS = ("All", "Early")
COLUMNS = [f"{subset} {level}" for subset in SETS for level in yardstick.LEVELS]
VALUES_FILE = "score_old.values.npz"


def own_and_peer_grades(points, meta):
    """Return each try's grade and the mean grade of its answered peers. Use zero when no peer answered."""
    grade_of = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
    with_answer = meta[meta.cat >= 0]
    answered = with_answer.groupby('prompt_id').y1.agg(['sum', 'count'])
    answered_keys = set(zip(with_answer.prompt_id, with_answer.g.astype(int)))
    keys = list(zip(points.prompt_id.values, points.g.values.astype(int)))
    own_N = np.array([grade_of[key] for key in keys])
    answered_N = np.array([key in answered_keys for key in keys])
    by_point = answered.reindex(points.prompt_id.values, fill_value=0)
    total_N, count_N = by_point['sum'].values, by_point['count'].values
    return own_N, (total_N - own_N * answered_N) / np.maximum(count_N - answered_N, 1)


def length_allocation(points, own_N, peers_N, a_S, b_S):
    """Multiply the final grade minus the mean grade of other answered responses by span length / first-answer position.
    Compute the change directly to preserve ties between equal allocations.
    """
    t_N = points.t.values
    share_S = (t_N[b_S] - t_N[a_S]) / points['first'].values[a_S]
    return share_S * (own_N[a_S] - peers_N[a_S])


def select_tags(update, folder):
    selected = {}
    for name in (*LAUNCHES, *EARLIER):
        tagged = f"{name}_u{update}"
        choices = [tagged]
        if name in EARLIER:
            choices.insert(0, tagged + "_h100")
        if update == 900 and name in ("data_half_s1", "rate_control_s1"):
            choices.extend([name + "_h100", name])
        selected[name] = next((tag for tag in choices if (folder / tag / VALUES_FILE).is_file()), None)
    return selected


def load_values(points, tags):
    keys, times = points.trace_id.values.astype(str), points.t.values
    # With the adapter off, the same values apply at every update.
    off_tag = next((tag for tag in tags.values() if tag), "baseline_cur_s1_a_u500")
    off = yardstick.saved_values(str(SCORES / off_tag / VALUES_FILE) + ":off", keys, times)
    finite = np.isfinite(off)
    values = {OFF: off}
    for name, tag in tags.items():
        if tag is None:
            continue
        path = str(SCORES / tag / VALUES_FILE)
        if tag != off_tag:
            other_off = yardstick.saved_values(path + ":off", keys, times)
            if not np.array_equal(off, other_off, equal_nan=True):
                raise ValueError(f"{tag}: adapter-off array differs from {off_tag}")
        reader = yardstick.saved_values(path, keys, times)
        if not np.array_equal(np.isfinite(reader), finite):
            raise ValueError(f"{tag}: reader finite mask differs from adapter off in {off_tag}")
        values[name] = reader
    return values, off_tag


def spread(ranks):
    """Estimate variation in unrounded ranks. Absolute gaps use all available pairs in each comparison.
    For a seed with two repeats, let d be their difference and m their mean. Repeat variance is mean(d²)/2.
    With two or more complete seeds, seed variance is max(0, sample variance of m - repeat variance/2).
    """
    by_seed = {
        seed: [ranks[name] for name in ranks if LAUNCHES[name] == seed]
        for seed in sorted(set(LAUNCHES.values()))
    }
    complete = {seed: pair for seed, pair in by_seed.items() if len(pair) == 2}
    same = [abs(a - b) for a, b in complete.values()]
    different = [abs(ranks[a] - ranks[b]) for a, b in combinations(ranks, 2)
                 if LAUNCHES[a] != LAUNCHES[b]]

    repeat = float(np.mean(np.square(same)) / 2) if same else None
    seed_var = None
    if len(complete) >= 2:
        means = [np.mean(pair) for pair in complete.values()]
        seed_var = max(0.0, float(np.var(means, ddof=1) - repeat / 2))

    return {
        "sample SD": float(np.std(list(ranks.values()), ddof=1)) if len(ranks) >= 2 else None,
        "mean same-seed gap": float(np.mean(same)) if same else None,
        "mean different-seed gap": float(np.mean(different)) if different else None,
        "repeat variance": repeat, "seed variance": seed_var,
        "complete seeds": list(complete), "same-seed pairs": len(same),
        "different-seed pairs": len(different), "launches": len(ranks),
    }


def mean_reader(per_reader):
    """Average ranks within each problem, keeping its span count as the weight for resampling."""
    if not per_reader:
        return {}
    first, *others = per_reader
    if any(per.keys() != first.keys() for per in others):
        raise ValueError("Readers have different eligible problems on the shared mask.")
    result = {}
    for problem, (_, count) in first.items():
        if any(per[problem][1] != count for per in others):
            raise ValueError(f"Span counts differ for {problem}.")
        result[problem] = (float(np.mean([per[problem][0] for per in per_reader])), count)
    return result


def plain_rank(per):
    """Return the span-weighted mean rank at full precision, or None when no problem qualifies."""
    if not per:
        return None
    scores, weights = zip(*per.values())
    return float(np.average(scores, weights=weights))


def gap_of(later, earlier):
    return None if later is None or earlier is None else later - earlier


def comparison(reader, reference, panel, draws):
    return metrics.comparison(reader, reference, panel, draws,
                                empty={"mean": None, "ci95": None, "shared_problems": 0})


def score_column(per, panel, draws, tags):
    per[MEAN] = mean_reader([per[name] for name in LAUNCHES if name in per])
    rows = {name: yardstick.summary(scores, panel, draws) for name, scores in per.items()}
    for name in (*tags, MEAN):
        if name not in per:
            rows[name] = {"status": "missing"}
            continue
        rows[name]["differences"] = {
            base: comparison(per[name], per[base], panel, draws) for base in BASES
        }
    # Rounding the individual ranks would distort small differences between runs.
    ranks = {}
    for name in LAUNCHES:
        if per.get(name):
            ranks[name] = plain_rank(per[name])
    return {"rows": rows, "spread": spread(ranks)}


def span_sets(points, finite):
    groups = metrics.span_groups(points, finite, "old")
    (_, span_label, starts, ends, bins), = groups
    before = metrics.before_answer(points, finite, starts, ends)
    early = dict(bins).get(metrics.BINS[2], np.zeros(len(starts), dtype=bool))
    return span_label, {subset: (starts[mask], ends[mask])
                        for subset, mask in zip(SETS, (before, early))}


def rank_columns(points, spans, values, outcomes=None, halves=None):
    for subset, (a, b) in spans.items():
        target = points.v.values[b] - points.v.values[a]
        reads = {name: (v[b] - v[a], target) for name, v in values.items()}
        if outcomes is not None:
            allocation = length_allocation(points, *outcomes, a, b)
            if not np.isfinite(allocation).all():
                raise ValueError(f"Undefined length allocation on {subset} reader spans.")
            reads[LENGTH] = (allocation, target)
        if halves is not None:
            first, last = halves
            reads[HALVES] = (first[b] - first[a], last[b] - last[a])
        for level, tries in zip(yardstick.LEVELS, (None, points.trace_id.values[a])):
            yield f"{subset} {level}", {
                name: metrics.per_problem(change, measured, points.prompt_id.values[a], tries)
                for name, (change, measured) in reads.items()}


def arm_tag(spec, update):
    """Resolve NAME to NAME_u<update>, or use the folder supplied as NAME=FOLDER for the same update."""
    name, _, tag = spec.partition("=")
    if name in (OFF, LENGTH, HALVES, MEAN, *ARM_BASES) or " minus " in name:
        raise ValueError(f"arm name is a reference row or holds ' minus ': {name}")
    if tag and (not re.fullmatch(r"[A-Za-z0-9_-]+", tag) or re.findall(r"_u(\d+)", tag) != [str(update)]):
        raise ValueError(f"score folder {tag} does not name update {update}")
    return name, tag or f"{name}_u{update}"


def add_arms(report, specs, points, values, outcomes, panel, draws):
    off = values[OFF]
    finite = np.isfinite(off)
    keys, times = points.trace_id.values.astype(str), points.t.values
    arms = {}
    masks = {}
    coverage = report["arm coverage"] = {}
    columns = report["columns"]
    for col in columns.values():
        col["arms"], col["arm pairs"] = {}, {}
    names = report["arm tags"] = dict(arm_tag(spec, report["update"]) for spec in specs)
    if len(names) != len(specs) or len(set(names.values())) != len(names):
        raise ValueError("an arm name or a score folder is repeated")
    for name, tag in names.items():
        path = SCORES / tag / VALUES_FILE
        if not path.is_file():
            coverage[name] = None
            report["missing"].append(tag)
            for col in columns.values():
                col["arms"][name] = {"status": "missing"}
            continue
        arm_off = yardstick.saved_values(str(path) + ":off", keys, times)
        shared_off = finite & np.isfinite(arm_off)
        if not np.array_equal(off[shared_off], arm_off[shared_off]):
            raise ValueError(f"{tag}: adapter-off values differ on shared finite points")
        arms[name] = yardstick.saved_values(str(path), keys, times)
        masks[name] = shared_off & np.isfinite(arms[name])
        coverage[name] = int((finite & ~masks[name]).sum())
        _, spans = span_sets(points, masks[name])
        readers = {base: values[base] for base in ARM_BASES if base in values}
        readers[name] = arms[name]
        for key, per in rank_columns(points, spans, readers, outcomes):
            row = yardstick.summary(per[name], panel, draws)
            row["differences"] = {
                base: comparison(per[name], per[base], panel, draws) if base in per else {"status": "missing"}
                for base in ARM_BASES}
            columns[key]["arms"][name] = row

    for earlier, later in combinations(names, 2):
        label = f"{later} minus {earlier}"
        if earlier not in arms or later not in arms:
            for col in columns.values():
                col["arm pairs"][label] = {"status": "missing"}
            continue
        _, spans = span_sets(points, masks[earlier] & masks[later])
        pair = {name: arms[name] for name in (earlier, later)}
        for key, per in rank_columns(points, spans, pair):
            columns[key]["arm pairs"][label] = comparison(per[later], per[earlier], panel, draws)
    return arms, masks


def add_groups(report, groups, points, values, arms, masks, outcomes, panel, draws):
    """Average runs within each problem and compare groups on points shared by all runs in the comparison."""
    members = [name for group in groups.values() for name in group]
    if len(set(members)) != len(members):
        raise ValueError("a launch appears twice in the groups")
    columns = report["columns"]
    report["arm groups"] = groups
    for col in columns.values():
        col["arm groups"], col["arm group pairs"] = {}, {}
    loaded = {label for label, members in groups.items() if all(name in arms for name in members)}

    def group_ranks(labels):
        members = [name for label in labels for name in groups[label]]
        _, spans = span_sets(points, np.logical_and.reduce([masks[name] for name in members]))
        readers = {OFF: values[OFF], **{name: arms[name] for name in members}}
        for key, per in rank_columns(points, spans, readers, outcomes):
            yield key, per, {label: mean_reader([per[name] for name in groups[label]]) for label in labels}

    for label in groups:
        if label not in loaded:
            for col in columns.values():
                col["arm groups"][label] = {"status": "missing"}
            continue
        for key, per, means in group_ranks([label]):
            row = yardstick.summary(means[label], panel, draws)
            row["differences"] = {base: comparison(means[label], per[base], panel, draws) for base in BASES}
            columns[key]["arm groups"][label] = row
    for earlier, later in combinations(groups, 2):
        pair = f"{later} minus {earlier}"
        if not {earlier, later} <= loaded:
            for col in columns.values():
                col["arm group pairs"][pair] = {"status": "missing"}
            continue
        for key, per, means in group_ranks([earlier, later]):
            def gap(b, a):
                return {**comparison(per[b], per[a], panel, draws),
                        "unrounded": gap_of(plain_rank(per[b]), plain_rank(per[a]))}

            columns[key]["arm group pairs"][pair] = {
                **comparison(means[later], means[earlier], panel, draws),
                "unrounded": gap_of(plain_rank(means[later]), plain_rank(means[earlier])),
                "spans": int(sum(count for _, count in means[later].values())),
                "ranks": {name: plain_rank(per[name]) for name in (*groups[earlier], *groups[later])},
                "arm means": {label: plain_rank(means[label]) for label in (earlier, later)},
                "cross-arm": {f"{b} minus {a}": gap(b, a) for a in groups[earlier] for b in groups[later]},
                "same-arm": {f"{b} minus {a}": gap(b, a)
                             for label in (earlier, later) for a, b in combinations(groups[label], 2)},
            }


def build(update, arms=(), groups=None):
    tags = select_tags(update, SCORES)
    points, meta = yardstick.score_points("old")
    values, off_tag = load_values(points, tags)
    outcomes = own_and_peer_grades(points, meta)
    finite = np.isfinite(values[OFF])
    span_label, spans = span_sets(points, finite)

    grades = np.stack(points.v_out.values) == 1
    first_half, last_half = np.split(grades, 2, axis=1)
    first_half, last_half = first_half.mean(1), last_half.mean(1)
    panel = np.unique(points.prompt_id.values)
    draws = metrics.bootstrap(panel)
    report = {
        "update": update, "set": "old", "span construction": span_label,
        "yardstick": yardstick.__file__, "length rule code": sys.modules[length_allocation.__module__].__file__,
        "values directory": str(SCORES), "values file": VALUES_FILE, "tags": tags,
        "adapter off tag": off_tag, "missing": [f"{name}_u{update}" for name in tags if not tags[name]],
        "bootstrap": {"unit": "problem", "resamples": len(draws), "panel size": len(panel),
                      "seed": 0, "interval": "pointwise percentile 95%, readers held fixed"},
        "length rule": "uses the try's final grade, mean grade of other answered tries (zero if none), and span length",
        "continuation halves": ("First 4 against last 4 of the 8 continuations. Eligibility uses variation "
                                "in the last 4. This agreement is not a ceiling for reader ranks."),
        "input check": "Passed. Every loaded file has the same adapter-off array and finite mask.",
        "early": "ends > 1,024 tokens before first answer",
        "points": len(points), "common finite points": int(finite.sum()),
        "spans": {subset: len(a) for subset, (a, _) in spans.items()}, "columns": {},
    }
    for key, per in rank_columns(points, spans, values, outcomes, (first_half, last_half)):
        report["columns"][key] = score_column(per, panel, draws, tags)
    if arms:
        report["input check"] = "Baseline files share the same adapter-off array and finite mask."
        loaded, masks = add_arms(report, arms, points, values, outcomes, panel, draws)
        if groups:
            add_groups(report, groups, points, values, loaded, masks, outcomes, panel, draws)
    return report


def format_rank(row):
    if row.get("status") == "missing":
        return "missing"
    return f"{row['rank']:.4f} ({row['problems']})" if row["rank"] is not None else "n/a (0)"


def format_gap(gap):
    if gap.get("status") == "missing":
        return "missing"
    if gap["mean"] is None:
        return "n/a (0)"
    if gap["ci95"] is None:
        return f"{gap['mean']:+.4f} [interval unavailable]"
    low, high = gap["ci95"]
    return f"{gap['mean']:+.4f} [{low:+.4f},{high:+.4f}]"


def difference_lines(rows, bases):
    for base in bases:
        cells = [format_gap(row["differences"][base]) for row in rows]
        yield " | ".join([f"  minus {base}", *cells])


def arm_lines(report, columns):
    for name, missing in report["arm coverage"].items():
        rows = [col["arms"][name] for col in columns]
        tag = report.get("arm tags", {}).get(name, f"{name}_u{report['update']}")
        yield " | ".join([f"Arm {tag}", *map(format_rank, rows)])
        if missing is not None:
            yield from difference_lines(rows, ARM_BASES)
    for label in columns[0]["arm pairs"]:
        yield " | ".join([label, *(format_gap(col["arm pairs"][label]) for col in columns)])
    for label, members in report.get("arm groups", {}).items():
        rows = [col["arm groups"][label] for col in columns]
        yield " | ".join([f"Arm mean {label} ({' + '.join(members)})", *map(format_rank, rows)])
        if rows[0].get("status") != "missing":
            yield from difference_lines(rows, BASES)
    for label in columns[0].get("arm group pairs", {}):
        pairs = [col["arm group pairs"][label] for col in columns]
        yield " | ".join([f"{label}, arm means", *map(format_gap, pairs)])
        if "spans" not in pairs[0]:
            continue
        yield " | ".join(["  spans shared by all these launches", *(f"{pair['spans']:,}" for pair in pairs)])
        for name in pairs[0]["ranks"]:
            ranks = [pair["ranks"][name] for pair in pairs]
            yield " | ".join([
                f"  {name} on those spans",
                *("n/a" if rank is None else f"{rank:.4f}" for rank in ranks)
            ])
        for kind in ("cross-arm", "same-arm"):
            for name in pairs[0][kind]:
                yield " | ".join([f"  {name} on those spans", *(format_gap(pair[kind][name]) for pair in pairs)])


def table(report):
    tags = report["tags"]
    columns = [report["columns"][key] for key in COLUMNS]
    suffixed = [name for name in EARLIER if (tags.get(name) or "").endswith("_h100")]
    eligible = " / ".join(f"{col['rows'][OFF]['spans']:,}" for col in columns)
    halves = " / ".join(f"{col['rows'][HALVES]['spans']:,}" for col in columns)
    bootstrap = report["bootstrap"]
    with_arms = "arm coverage" in report
    readers = "baseline readers" if with_arms else "readers"
    lines = [
        f"Update {report['update']} | Interim reader baseline | Development set",
        "Ranks show eligible problems in parentheses. Early spans end >1,024 tokens before the first answer.",
        "Paired rows show reader minus reference [95% interval] on the same problems as the reader row."
        if not with_arms else "Paired rows show reader minus reference [95% interval] on shared eligible problems.",
        f"Spans (All {report['spans']['All']:,}, Early {report['spans']['Early']:,}). Eligible spans in column "
        f"order: {readers} and length {eligible}, continuation halves {halves}. Bootstrap panel: "
        f"{bootstrap['panel size']:,} problems.",
        f"Intervals use {bootstrap['resamples']:,} problem resamples. The mean holds the observed interim readers fixed.",
        "Gaps are absolute. Variance uses complete seed pairs and floors the seed estimate at zero.",
        f"Adapter off uses {report['adapter off tag']}. The outcome-and-length rule uses the try's final grade.",
        "Earlier runs prefer the update tag with _h100, then the unsuffixed update tag. "
        f"Selected with _h100: {', '.join(suffixed) or 'none'}. The bare folders rate_control_s1 and "
        "data_half_s1 are update-900 extracts scored on the H100 setup.",
        report["input check"] + f" Common finite points: {report['common finite points']:,}.",
        "Continuation halves. " + report["continuation halves"],
    ]
    if with_arms:
        lines.extend([
            "Arms leave all baseline rows unchanged. Each arm uses baseline points finite for its reader "
            "and adapter off. Both sides of a difference use the same finite points and eligible spans.",
            "Arm pairs use the intersection of both arm masks. Baseline points omitted by arm: " +
            ", ".join(f"{name} ({'missing' if n is None else n})" for name, n in report["arm coverage"].items()),
        ])
    if "arm groups" in report:
        lines.append(
            "Arm means average the ranks of an arm's launches inside each problem, on the points that all launches "
            "in the row share. Their intervals resample problems and hold the launches fixed.")
    lines.append("Entry | " + " | ".join(COLUMNS))
    for name in (*LAUNCHES, MEAN, *SPREAD, *EARLIER, OFF, LENGTH, HALVES):
        if name == MEAN and with_arms:
            lines.extend(arm_lines(report, columns))
        label = tags.get(name) or (f"{name}_u{report['update']}" if name in tags else name)
        if name in SPREAD:
            nums = [col["spread"][name] for col in columns]
            precision = 8 if "variance" in name else 4
            cells = ["n/a" if x is None else f"{x:.{precision}f}" for x in nums]
            lines.append(" | ".join([label, *cells]))
            continue
        rows = [col["rows"][name] for col in columns]
        lines.append(" | ".join([label, *map(format_rank, rows)]))
        if name == MEAN or tags.get(name):
            lines.extend(difference_lines(rows, BASES))
    lines.append("Missing entries: " + (", ".join(report["missing"]) or "none"))
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("update", type=int)
    parser.add_argument("--arms", nargs="+", metavar="NAME[=FOLDER]", default=(),
                        help="NAME scores NAME_u<update>; NAME=FOLDER names another score folder")
    parser.add_argument("--groups", nargs="+", metavar="LABEL=NAME+NAME", default=(),
                        help="launches of one arm, averaged inside each problem and compared in command order")
    args = parser.parse_args()
    if args.update < 1:
        parser.error("update must be positive")
    groups = {label: members.split("+") for label, _, members in (spec.partition("=") for spec in args.groups)}
    if len(groups) != len(args.groups):
        parser.error("a group label is repeated")
    unknown = {name for members in groups.values() for name in members} - {spec.partition("=")[0] for spec in args.arms}
    if unknown:
        parser.error(f"group members are not arms: {sorted(unknown)}")
    report = build(args.update, args.arms, groups)
    suffix = ""
    if args.arms:
        names = re.sub(r"[^a-zA-Z0-9_-]+", "-", "_".join([*args.arms, *args.groups]))[:100]
        arguments = json.dumps([args.arms, args.groups]).encode()
        suffix = f"_{names}_{hashlib.sha256(arguments).hexdigest()[:16]}"
    output = TABLES / f"band_table_{args.update}{suffix}"
    rendered = table(report)
    output.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    output.with_suffix(".txt").write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
