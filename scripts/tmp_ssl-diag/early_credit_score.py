"""Score early credit within a try, one sampled response per problem. For an eligible span [a,b), measured credit is
V(b) - V(a). V(t) is the fraction of continuations from prefix t whose first nonempty box is correct under the
remaining token budget. Compute the same difference for each reader, which supplies one value per prefix.

Three or more spans give a within-try Spearman correlation with average ranks for ties. Constant predicted changes
score zero when measured changes vary. Constant measured changes have no rank. With two spans, a reader tie earns
half a hit and a measured tie is undefined. With one span, use squared error in the probability change. For ranks
and orders, round reader changes to 12 significant digits and group within absolute tolerance 1e-12 by default.
Squared error uses unrounded changes. The length yardstick uses V(t)=t and has no probability-scale squared error.

Each statistic averages over its own eligible tries, weighted by span count or equally with --weighting problems.
The paired 95% interval uses percentile resampling of all selected problems, including those with zero coverage.
Omit resamples with zero scoring weight. An interval requires at least two contributing problems. The split-half
yardstick compares disjoint draw halves and requires variation in both for a rank. It uses all measured spans.
Reader comparisons use only tries with finite values from every reader at every measured endpoint of the cell.

Supply --values NAME=TABLE once per reader. Each CSV or Parquet row needs prompt_id, try_index, token_hash, t and
value. Each prefix identity must be unique. The JSON cells report main spans, adjoining nonoverlapping pairs,
and matched paragraph and line ends when available. Each cell includes coverage, reader scores, split-half
agreement and paired reader differences. --coverage-only reports geometry and restart checks. --restart-checks-only
compares empty-prefix success with saved tries and each try's outcome with success at measured depths.

P problems, R resamples, S spans.

Usage: python scripts/tmp_ssl-diag/early_credit_score.py --dataset DIR --output JSON [--values NAME=TABLE ...]
"""
import argparse
import gzip
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from early_credit_coverage import COVERAGE_DEFAULTS, EarlyCoverage, early_limit, print_coverage

DEFAULTS = dict(COVERAGE_DEFAULTS, weighting="stretches", bootstrap=2000, seed=0,
                control_tolerance=0.25, reader_tie_digits=12, reader_tie_atol=1e-12)


def identity(record, t):
    return record["prompt_id"], record["try_index"], record["token_hash"], t


def _edges(record, cfg, mode, paired):
    """Keep spans ending by the early cutoff. Matched controls share a start, and both ends must qualify.
    Their ends may differ by at most control_tolerance times the main width. For paired spans, join successive
    disjoint pairs only when the first end equals the second start.
    """
    limit = early_limit(record, cfg)
    if limit is None:
        raise ValueError("Box paragraph guard needs box_paragraph_start in the record")
    spans = record["stretches"]
    if mode.startswith("matched"):
        if record.get("config", {}).get("rule", "paragraph") != "paragraph":
            return []
        spans = [s for s in spans if s.get("line_end") is not None
                 and abs(s["end"] - s["line_end"]) <= cfg["control_tolerance"] * (s["end"] - s["start"])
                 and s["end"] <= limit and s["line_end"] <= limit]
    endpoint = "line_end" if mode == "matched_line" else "end"
    edges = [(s["start"], s[endpoint]) for s in spans if s[endpoint] <= limit]
    if paired:
        edges = [(a[0], b[1]) for a, b in zip(edges[::2], edges[1::2]) if a[1] == b[0]]
    return edges


def _statistic(pred, target):
    """Use squared error for one span, order accuracy for two, and rank correlation for three or more.
    A tied prediction gets half credit for pair order and zero correlation against varying measured changes.
    """
    n = len(target)
    if n == 1:
        return "single_mse", float((pred[0] - target[0]) ** 2)
    if n == 2:
        order = np.sign(target[1] - target[0])
        if not order:
            return "pair_accuracy", None
        guess = np.sign(pred[1] - pred[0])
        return "pair_accuracy", float((guess * order + 1) / 2)
    if n < 3 or np.ptp(target) == 0:
        return "rank", None
    x, y = rankdata(pred), rankdata(target)
    x, y = x - x.mean(), y - y.mean()
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return "rank", float(x @ y / norm) if norm else 0.0


def _summary(terms, draws):
    terms = np.asarray(terms, float)
    total = terms[:, 1].sum()
    if not total:
        return dict(value=None, ci95=None, problems=0, weight=0, defined_bootstraps=0)
    sampled = terms[draws].sum(axis=1)
    valid = sampled[:, 1] > 0
    boot = sampled[valid, 0] / sampled[valid, 1]
    support = int(np.count_nonzero(terms[:, 1]))
    interval = np.quantile(boot, [.025, .975]).tolist() if support >= 2 and len(boot) else None
    return dict(value=float(terms[:, 0].sum() / total), ci95=interval,
                problems=support, weight=float(total), defined_bootstraps=int(valid.sum()))


def _reader_order(changes, cfg):
    """Round to significant digits, then tie changes within the absolute tolerance of the smallest in each group."""
    rounded = np.array([float(format(value, f'.{cfg["reader_tie_digits"]}g')) for value in changes])
    anchor = None
    for index in np.argsort(rounded):
        value = rounded[index]
        if anchor is None or value - anchor > cfg["reader_tie_atol"]:
            anchor = value
        rounded[index] = anchor
    return rounded


def _row(records, all_edges, prediction, target, draws, cfg, reference=False):
    terms = {name: np.zeros((len(records), 2)) for name in ("rank", "pair_accuracy", "single_mse")}
    coverage = dict(zero=0, one=0, two=0, three_or_more=0, measured_constant=0,
                    prediction_constant=0, measured_pair_ties=0, prediction_pair_ties=0,
                    stretches=0)
    for p, (record, edges) in enumerate(zip(records, all_edges)):
        n = len(edges)
        bucket = ("zero", "one", "two")[n] if n < 3 else "three_or_more"
        coverage[bucket] += 1
        coverage["stretches"] += n
        if not n:
            continue
        pred = np.array([prediction(record, b) - prediction(record, a) for a, b in edges])
        if not reference and n >= 2:
            pred = _reader_order(pred, cfg)
        measured = np.array([target(record, b) - target(record, a) for a, b in edges])
        coverage["measured_constant"] += int(n >= 3 and np.ptp(measured) == 0)
        coverage["prediction_constant"] += int(n >= 3 and np.ptp(pred) == 0)
        coverage["measured_pair_ties"] += int(n == 2 and measured[0] == measured[1])
        coverage["prediction_pair_ties"] += int(n == 2 and pred[0] == pred[1])
        if n == 1:
            divisor = record["config"]["draws"] // 2 if reference else record["config"]["draws"]
            measured = measured / divisor
            if reference:
                pred = pred / divisor
        metric, value = _statistic(pred, measured)
        if reference and n >= 3 and np.ptp(pred) == 0:
            value = None
        if value is not None:
            weight = n if cfg["weighting"] == "stretches" else 1
            terms[metric][p] = value * weight, weight
    return {"coverage": coverage, **{k: _summary(v, draws) for k, v in terms.items()}}, terms


def _point_labels(records):
    labels = {}
    for record in records:
        count = record["config"]["draws"]
        if count < 2 or count % 2:
            raise ValueError("Expected an even continuation count")
        for point in record["prefixes"]:
            draws = sorted(point["draws"], key=lambda draw: draw["index"])
            if [d["index"] for d in draws] != list(range(count)):
                raise ValueError("Incomplete or repeated draw indices")
            if any(d["half"] != int(d["index"] >= count // 2) for d in draws):
                raise ValueError("Draw half does not match its fixed index")
            outcomes = np.array([d["outcome"] for d in draws])
            if not len(outcomes) or len(outcomes) % 2 or not np.isin(outcomes, [0, 1]).all():
                raise ValueError("Each prefix needs a complete, even number of binary draws")
            seeds = [d["seed"] for d in draws]
            if len(set(seeds)) != len(seeds):
                raise ValueError("Continuation draws must have distinct seeds")
            key = identity(record, point["t"])
            if key in labels:
                raise ValueError("Duplicate prefix identity")
            a, b = np.split(outcomes, 2)
            labels[key] = (int(outcomes.sum()), int(a.sum()), int(b.sum()))
    return labels


def _cell(records, edges, values, labels, draws, cfg):
    # Use the same complete responses for all predictors so missing endpoints cannot change the comparison.
    common, measured_edges = [], []
    missing = 0
    for record, spans in zip(records, edges):
        absent = {t for edge in spans for t in edge if identity(record, t) not in labels}
        allowed = {0} if not record.get("config", {}).get("include_empty", True) else set()
        if absent - allowed:
            raise ValueError("A stretch endpoint lacks continuation labels")
        measured = [(a, b) for a, b in spans
                    if identity(record, a) in labels and identity(record, b) in labels]
        measured_edges.append(measured)
        keys = {identity(record, t) for edge in measured for t in edge}
        ready = all(np.isfinite(table.get(key, np.nan)) for table in values.values() for key in keys)
        common.append(measured if ready else [])
        missing += int(not ready)
    rows, terms = {}, {}
    # Success counts preserve ties exactly for any configured continuation count.
    target = lambda r, t: labels[identity(r, t)][0]
    for name, table in values.items():
        prediction = lambda r, t, table=table: table[identity(r, t)]
        rows[name], terms[name] = _row(records, common, prediction, target, draws, cfg)
    a = lambda r, t: labels[identity(r, t)][1]
    b = lambda r, t: labels[identity(r, t)][2]
    rows["reference_halves"], terms["reference_halves"] = _row(records, measured_edges, a, b, draws, cfg, reference=True)
    # A token-length change has no probability scale for squared-error scoring.
    rows["length"]["single_mse"] = dict(value=None, ci95=None, problems=0, weight=0,
                                         defined_bootstraps=0, reason="incompatible units")
    terms["length"]["single_mse"][:] = 0
    comparisons = {}
    for left, right in itertools.combinations(values, 2):
        differences = {}
        for metric in terms[left]:
            if metric == "single_mse" and "length" in (left, right):
                continue
            delta = terms[left][metric].copy()
            delta[:, 0] -= terms[right][metric][:, 0]
            differences[metric] = _summary(delta, draws)
        comparisons[f"{left} minus {right}"] = differences
    counts = [len(e) for e in edges]
    return dict(geometry_coverage={str(n): counts.count(n) for n in sorted(set(counts))},
                unmeasured_stretches=sum(map(len, edges)) - sum(map(len, measured_edges)),
                missing_reader_problems=missing, rows=rows, paired_differences=comparisons), terms



def _quantiles(values):
    if not values:
        return dict(count=0, min=None, median=None, p90=None, max=None)
    quantiles = np.quantile(values, [0, .5, .9, 1])
    return dict(count=len(values), **dict(zip(("min", "median", "p90", "max"), map(float, quantiles))))


def _selection(records, cfg):
    by_answer = {}
    at_cap = correct = 0
    for record in records:
        answer = record.get("own_first_box")
        group = "no_box" if answer is None else "long"
        if answer is not None and len(answer.strip()) <= 2:
            group = "short_numeric" if re.fullmatch(r"[+-]?\d+", answer.strip()) else "other_short"
        count = len(_edges(record, cfg, "primary", False))
        by_answer.setdefault(group, Counter())[str(count)] += 1
        at_cap += int("try_length" in record and record["try_length"] == record["config"]["cap"])
        correct += int(record.get("own_outcome", 0))
    return dict(problems=len(records), tries_at_token_cap=at_cap, own_first_box_correct=correct,
                early_stretch_counts_by_answer=by_answer)


def _paired_check(pairs, draws):
    """Equal-problem paired bootstrap, with a sample standard error of differences."""
    terms = np.zeros((len(pairs), 2))
    present = [(index, pair) for index, pair in enumerate(pairs) if pair is not None]
    differences = np.array([left - right for _, (left, right) in present])
    for (index, _), difference in zip(present, differences):
        terms[index] = difference, 1
    result = _summary(terms, draws)
    result["standard_error"] = (float(differences.std(ddof=1) / np.sqrt(len(differences)))
                                if len(differences) > 1 else None)
    result["left_mean"] = float(np.mean([pair[0] for _, pair in present])) if present else None
    result["right_mean"] = float(np.mean([pair[1] for _, pair in present])) if present else None
    result["missing_problems"] = len(pairs) - len(present)
    return result


def _acceptance(records, labels, draws, cfg):
    empty_pairs = []
    depth_pairs = defaultdict(lambda: [None] * len(records))
    depth_tokens = defaultdict(list)
    exact_pairs = {}
    binned_pairs = defaultdict(lambda: [None] * len(records))
    for index, record in enumerate(records):
        count = record["config"]["draws"]
        saved = record.get("saved_try_outcomes")
        empty = labels.get(identity(record, 0))
        if saved is not None and (len(saved) != 8 or not np.isin(saved, [0, 1]).all()):
            raise ValueError("Acceptance check needs eight binary saved-try outcomes")
        empty_pairs.append((empty[0] / count, float(np.mean(saved)))
                           if saved is not None and empty is not None else None)
        # Ordinal main boundaries pool irregular token depths across problems.
        main_depths = [0] + [stretch["end"] for stretch in record["stretches"]]
        own = record.get("own_outcome")
        if own is not None:
            by_bin = defaultdict(list)
            for point in record["prefixes"]:
                t = point["t"]
                probability = labels[identity(record, t)][0] / count
                exact_pairs.setdefault(t, []).append((own, probability))
                if t > 0:
                    by_bin[(t - 1) // 512].append(probability)
            for bin_index, probabilities in by_bin.items():
                binned_pairs[bin_index][index] = (own, float(np.mean(probabilities)))
        for depth, t in enumerate(main_depths):
            point = labels.get(identity(record, t))
            if point is None or own is None:
                continue
            depth_pairs[depth][index] = (own, point[0] / count)
            depth_tokens[depth].append(t)
    by_depth = {str(depth): dict(**_paired_check(pairs, draws),
                                token_depth=_quantiles(depth_tokens[depth]))
                for depth, pairs in sorted(depth_pairs.items())}
    by_token = {}
    rng = np.random.default_rng(cfg["seed"])
    for t, pairs in sorted(exact_pairs.items()):
        count = len(pairs)
        samples = (rng.integers(count, size=(cfg["bootstrap"], count))
                   if count >= 2 else np.empty((0, count), int))
        by_token[str(t)] = _paired_check(pairs, samples)
        by_token[str(t)]["missing_problems"] = len(records) - count
    return dict(empty_draws_minus_saved_tries=_paired_check(empty_pairs, draws),
                own_minus_draws_by_main_depth=by_depth,
                own_minus_draws_by_token_depth=by_token,
                own_minus_draws_by_512_tokens={
                    f"{i * 512 + 1}-{(i + 1) * 512}": _paired_check(pairs, draws)
                    for i, pairs in sorted(binned_pairs.items())},
                token_bin_convention="Inclusive positive prefix lengths. Average distinct measured prefixes "
                                     "within each problem and bin, then weight contributing problems equally.",
                depth_convention="0 is empty; k is the end of main stretch k; control-only endpoints excluded",
                token_depth_convention="All measured prefixes, including controls; each problem contributes once per token offset",
                interval_convention="95% percentile bootstrap over problems; paired sample standard error")


def _descriptive(records, cfg):
    widths = {name: [] for name in ("main", "early", "early_adjacent_pairs")}
    kinds, finishes = {}, {}
    control = dict(extra_endpoints=0, shared_endpoints=0, matched_starts=0,
                   identical_ends=0, distinct_ends=0)
    width_differences, paragraph_distance, line_distance = [], [], []
    for record in records:
        spans = record["stretches"]
        widths["main"].extend(s["end"] - s["start"] for s in spans)
        for name, paired in (("early", False), ("early_adjacent_pairs", True)):
            widths[name].extend(b - a for a, b in _edges(record, cfg, "primary", paired))
        for span in spans:
            kind = span["kind"]
            kinds[kind] = kinds.get(kind, 0) + 1
        main_points = {t for s in spans for t in (s["start"], s["end"])}
        line_ends = {s["line_end"] for s in spans if s.get("line_end") is not None}
        control["extra_endpoints"] += len(line_ends - main_points)
        control["shared_endpoints"] += len(line_ends & main_points)

        paragraph_edges = _edges(record, cfg, "matched_paragraph", False)
        line_edges = _edges(record, cfg, "matched_line", False)
        first = record.get("first_written_start")
        for (_, paragraph_end), (_, line_end) in zip(paragraph_edges, line_edges):
            control["matched_starts"] += 1
            control["identical_ends"] += int(paragraph_end == line_end)
            control["distinct_ends"] += int(paragraph_end != line_end)
            width_differences.append(paragraph_end - line_end)
            if first is not None:
                paragraph_distance.append(first - paragraph_end)
                line_distance.append(first - line_end)
        for point in record["prefixes"]:
            for draw in point["draws"]:
                finishes.setdefault(draw["finish_reason"], []).append(draw["length"])
    control.update(width_difference=_quantiles(width_differences),
                   paragraph_distance_to_answer=_quantiles(paragraph_distance),
                   line_distance_to_answer=_quantiles(line_distance))
    suffixes = {reason: dict(tokens=sum(lengths), lengths=_quantiles(lengths))
                for reason, lengths in finishes.items()}
    total = sum(item["tokens"] for item in suffixes.values())
    return dict(widths={name: _quantiles(lengths) for name, lengths in widths.items()},
                selection=_selection(records, cfg), boundary_kinds=kinds, control=control, suffixes=suffixes,
                generated_tokens=total, tokens_per_problem=total / len(records) if records else None)


def score(records, values=None, config=None, coverage_only=False, restart_checks_only=False):
    """Score predicted values keyed by (prompt_id, try_index, token_hash, t) against measured changes.
    Weight within-response correlations by eligible span count unless equal problem weights are requested.
    """
    cfg = DEFAULTS | (config or {})
    if cfg["early_rule"] not in {"fraction", "pre_answer", "pre_box"} or not 0 < cfg["early_fraction"] <= 1:
        raise ValueError("Invalid early rule or fraction")
    if cfg["weighting"] not in {"stretches", "problems"} or cfg["bootstrap"] < 1:
        raise ValueError("Invalid weighting or bootstrap count")
    if cfg["control_tolerance"] < 0:
        raise ValueError("Control tolerance must be nonnegative")
    if cfg["written_min_chars"] is not None and cfg["written_min_chars"] < 0:
        raise ValueError("Written-answer minimum characters must be nonnegative")
    if cfg["coverage_written_min_chars"] < 0:
        raise ValueError("Coverage written-answer minimum characters must be nonnegative")
    if not np.isfinite(cfg["reader_tie_atol"]) or cfg["reader_tie_atol"] < 0:
        raise ValueError("Reader absolute tie tolerance must be finite and nonnegative")
    if not 1 <= cfg["reader_tie_digits"] <= 17:
        raise ValueError("Reader tie digits must be between 1 and 17")
    if len({r["prompt_id"] for r in records}) != len(records):
        raise ValueError("Expected one fixed try per problem")
    labels = _point_labels(records)
    rng = np.random.default_rng(cfg["seed"])
    shape = (cfg["bootstrap"], len(records))
    draws = rng.integers(len(records), size=shape) if records else np.empty((0, 0), int)
    report = dict(config=cfg, problems=len(records), prefixes=len(labels),
                  acceptance=_acceptance(records, labels, draws, cfg))
    if restart_checks_only:
        return report
    readers = dict(values or {})
    if set(readers) & {"length", "reference_halves"}:
        raise ValueError("Reserved reader name")
    for table in readers.values():
        if set(table) - set(labels):
            raise ValueError("Reader table has identities outside this dataset")
    readers["length"] = {key: float(key[-1]) for key in labels}
    coverage = EarlyCoverage(cfg)
    for record in records:
        coverage.add(record)
    report.update(coverage_by_rule=coverage.tables, descriptive=_descriptive(records, cfg))
    if coverage_only:
        return report
    cells, cell_terms = {}, {}
    modes = [("primary", False), ("primary", True)]
    has_control = bool(records) and all(r["config"].get("control", True)
                                      and r["config"]["rule"] == "paragraph" for r in records)
    if has_control:
        modes += [("matched_paragraph", False), ("matched_line", False)]
    for mode, paired in modes:
        edges = [_edges(record, cfg, mode, paired) for record in records]
        name = mode + ("_adjacent_pairs" if paired else "_single_stretches")
        cells[name], cell_terms[name] = _cell(records, edges, readers, labels, draws, cfg)
    control = {}
    paragraphs = cell_terms.get("matched_paragraph_single_stretches", {})
    lines = cell_terms.get("matched_line_single_stretches", {})
    for name in paragraphs:
        control[name] = {}
        for metric, term in paragraphs[name].items():
            other = lines[name][metric]
            shared = (term[:, 1] > 0) & (other[:, 1] > 0)
            delta = np.zeros_like(term)
            delta[shared, 0] = term[shared, 0] - other[shared, 0]
            delta[shared, 1] = term[shared, 1]
            control[name][metric] = _summary(delta, draws)
    return dict(**report, cells=cells,
                paragraph_control_available=has_control, paragraph_minus_line=control)


def selected_records(root, manifest, rank=0, world=1):
    """Yield this rank's complete records in manifest order, with saved tokens intact."""
    ids = manifest["selected_ids"]
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate selected problem IDs")
    for prompt_id in ids[rank::world]:
        with gzip.open(root / "records" / prompt_id[:2] / f"{prompt_id}.json.gz", "rt") as handle:
            record = json.load(handle)
        if record["prompt_id"] != prompt_id or not record.get("complete", False):
            raise ValueError(f"Incomplete or mismatched record for {prompt_id}")
        expected = manifest.get("config")
        if expected is not None and record["config"] != expected:
            raise ValueError(f"Configuration mismatch for {prompt_id}")
        yield record


def load_dataset(root, *, restart_checks_only=False):
    """Read exactly the selected IDs, rejecting incomplete or mismatched records."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    evaluation = (manifest.get("engine_smoke") is False
                  and manifest.get("role_file_used") is True
                  and manifest.get("permitted_scoring") == "evaluation")
    if not evaluation and not restart_checks_only:
        raise ValueError("Dataset manifest permits only --restart-checks-only")
    records = []
    for record in selected_records(root, manifest):
        for field in ("prompt_ids", "token_ids", "sibling_token_ids"):
            record.pop(field, None)
        records.append(record)
    return records


def load_values(path):
    import pandas as pd

    path = Path(path)
    frame = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"prompt_id": str, "token_hash": str})
    fields = ["prompt_id", "try_index", "token_hash", "t"]
    if frame.duplicated(fields).any():
        raise ValueError("Duplicate reader prefix identity")
    return {tuple(row[:4]): float(row[4]) for row in frame[fields + ["value"]].itertuples(index=False, name=None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--values", action="append", default=[], metavar="NAME=TABLE")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--coverage-only", action="store_true",
                        help="Report all early-rule coverage and restart checks before reader scoring")
    mode.add_argument("--restart-checks-only", action="store_true",
                      help="Report the two acceptance comparisons on completed records")
    parser.add_argument("--early-rule", choices=["fraction", "pre_answer", "pre_box"], default=DEFAULTS["early_rule"])
    parser.add_argument("--early-fraction", type=float, default=DEFAULTS["early_fraction"])
    parser.add_argument("--paragraph-guard", action=argparse.BooleanOptionalAction, default=DEFAULTS["paragraph_guard"])
    parser.add_argument("--weighting", choices=["stretches", "problems"], default=DEFAULTS["weighting"])
    parser.add_argument("--bootstrap", type=int, default=DEFAULTS["bootstrap"])
    parser.add_argument("--seed", type=int, default=DEFAULTS["seed"])
    parser.add_argument("--control-tolerance", type=float, default=DEFAULTS["control_tolerance"])
    parser.add_argument("--written-min-chars", type=int, default=DEFAULTS["written_min_chars"],
                        help="Use written onset only above this answer length; otherwise use box onset")
    parser.add_argument("--coverage-written-min-chars", type=int, default=DEFAULTS["coverage_written_min_chars"],
                        help="Short-answer fallback threshold for coverage comparison when scoring uses no fallback")
    parser.add_argument("--reader-tie-digits", type=int, default=DEFAULTS["reader_tie_digits"])
    parser.add_argument("--reader-tie-atol", type=float, default=DEFAULTS["reader_tie_atol"])
    args = parser.parse_args()
    if (args.coverage_only or args.restart_checks_only) and args.values:
        parser.error("diagnostic modes cannot be combined with --values")
    records = load_dataset(args.dataset, restart_checks_only=args.restart_checks_only)
    values = {}
    for entry in args.values:
        name, path = entry.split("=", 1)
        if name in values:
            raise ValueError("Duplicate reader name")
        values[name] = load_values(path)
    result = score(records, values, {k: getattr(args, k) for k in DEFAULTS},
                   args.coverage_only, args.restart_checks_only)
    if "coverage_by_rule" in result:
        print_coverage(result["coverage_by_rule"])
    if args.restart_checks_only:
        checks = result["acceptance"]
        print("Restart acceptance checks (paired success differences)")
        print("empty_draws_minus_saved_tries", json.dumps(checks["empty_draws_minus_saved_tries"]))
        for depth, row in checks["own_minus_draws_by_512_tokens"].items():
            print("own_minus_draws", depth, json.dumps(row))
    result["dataset"] = str(args.dataset.resolve())
    result["manifest_sha256"] = hashlib.sha256((args.dataset / "manifest.json").read_bytes()).hexdigest()
    result["scorer_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    coverage_source = Path(__file__).with_name("early_credit_coverage.py")
    result["coverage_sha256"] = hashlib.sha256(coverage_source.read_bytes()).hexdigest()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    files = [args.dataset / "records" / pid[:2] / f"{pid}.json.gz" for pid in manifest["selected_ids"]]
    record_bytes = sum(path.stat().st_size for path in files)
    manifest_bytes = (args.dataset / "manifest.json").stat().st_size
    result["storage"] = dict(record_bytes=record_bytes, manifest_bytes=manifest_bytes,
                             cumulative_bytes=record_bytes + manifest_bytes,
                             projected_record_bytes_1000=record_bytes * 1000 / len(files) if files else None)
    result["value_tables"] = {}
    for entry in args.values:
        name, filename = entry.split("=", 1)
        path = Path(filename)
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        result["value_tables"][name] = dict(path=str(path.resolve()), sha256=digest.hexdigest())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
