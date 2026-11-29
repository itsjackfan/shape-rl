"""Compare predicted token corrections with changes in measured success probability spread evenly across each span.
A span joins two scored positions in a sampled response to a problem with both correct and incorrect responses.

A measured change estimates progress under the continuation policy. Spreading it uniformly assigns a target to each
token without identifying which token caused the change. The old set (development problems) has irregular positions
and last-box continuation grades. The policy pilot uses a 256-token grid and first-box rewards. Saved readers use
nearby peers within 128 tokens and a fixed grade for an unmatched answer. Online peers must still be before the box
at the same position, and their rollout grades determine the unmatched-answer grade.

For a try of active length L, start with change/span width on shared spans and zero elsewhere. Subtract the mean
density over L tokens (pilot) or center only within shared spans (support only). Multiply by 0.1 L/(s + 0.0001),
where s is the problem's sample standard deviation of grades. Each active token weighs 1/L in the policy loss.
Cell means divide by the token weight in that cell. Rollout importance weights do not enter this comparison.

A shared span ends before the box and has finite changes for the target and every reader. Distance bins use the
first answer mention. Primary rows require --min-stretches shared spans per try (default one). Secondary rows include
all tries on mixed-grade problems. Each bootstrap draw refits scales on all active tokens from the other four problem
folds. An unscaled baseline keeps its original scale. Symmetric comparisons fit both scales.

The TSV reports cell metrics and 95% problem-bootstrap intervals. The NPZ stores per-try coverage, weighted moments,
folds and signal shares. Signal energy is the mean product of the two independent four-continuation corrections.
Signal share divides the fitted mean squared error reduction from zero by that energy when its lower bound is positive.

Usage: python -m credit_studies.span_change.step_correction_error --output-dir DIR --reader NAME DIR CKPT_OR_OFF

N points, S spans, K pieces, J responses, M estimators, C classes or distance bins, P problems, R draws, F moments.
"""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit_studies.span_change.carried_geometry_split import check_archive, point_readers
from credit import evaluate
from credit.data import A_ROOT, score_points
from credit_studies.peer_readout.peer_reference_read import load_states
from credit_studies.span_change.span_change_head import ADAPTER, SAVED
from credit_studies.yardstick import saved_values

COUNTS = "counts and position"
POSITIONS = ("real", "held position")
RULES = ("pilot", "support only")
CLASSES = ("all active", "stretch", "other before box", "box")
CELLS = (*CLASSES, *evaluate.BINS)
TARGET_FIELDS = ("weight", "y", "yy", "aa", "bb", "ab")
MODEL_FIELDS = ("x", "xx", "xy")
POPULATIONS = ("primary shared-stretch tries", "secondary all mixed-grade tries")
SHARE = "cross-fit share of signal energy"
INTERVAL = ["estimate", "low95", "high95"]


def mixed_tries(meta):
    keys = ["prompt_id", "g"]
    cols = [*keys, "T1", "E", "n_resp", "has_box"]
    tries = pd.read_parquet(A_ROOT / "bench/bench_meta.parquet", columns=cols).set_index(keys)
    flags = pd.read_parquet(A_ROOT / "flags.parquet").query("where == 'bench'").set_index(keys)
    tries.update(flags[["T1_new", "E_new"]].set_axis(["T1", "E"], axis=1))
    tries = tries.join(meta.set_index(keys).y1)
    tries.loc[~tries.has_box, "T1"] = tries.n_resp
    tries.loc[~tries.has_box, "E"] = tries.n_resp
    tries["spread"] = tries.groupby(level="prompt_id").y1.transform("std")
    return tries[tries.spread > 0].reset_index()


def chain_spans(points, step, offset=0):
    """Join every step-th point in a response, starting at offset, to form nonoverlapping spans."""
    a_S, b_S = [], []
    positions = points[["trace_id", "t"]].reset_index(drop=True)
    for _, rows in positions.groupby("trace_id", sort=False):
        chain = rows.sort_values("t").index.to_numpy()[offset::step]
        a_S.extend(chain[:-1])
        b_S.extend(chain[1:])
    return np.array(a_S, int), np.array(b_S, int)


def endpoint_values(readers, t_N, a_S, b_S):
    """Return forecasts at observed positions and end-state forecasts with position fixed at the span start."""
    start_N = np.full(len(t_N), -1)
    start_N[b_S] = a_S
    own_N = np.full(len(t_N), np.nan)
    held_N = own_N.copy()
    for row, value in readers:
        own_N[row] = value(row, t_N[row])
        if start_N[row] >= 0:
            held_N[row] = value(row, t_N[start_N[row]])
    return own_N, held_N[b_S]


def read_changes(points, meta, spans, specs, adapter):
    a_S, b_S = spans
    t_N = points.t.to_numpy()
    readout = torch.load(adapter / "v2/readout0.pt", map_location="cpu", weights_only=False)
    changes = {}
    for name, extraction, checkpoint in specs:
        folder = adapter / extraction
        mode = "off" if checkpoint == "off" else "on"
        q_Q, handle = readout["params"], None
        if mode == "on":
            saved = torch.load(adapter / checkpoint, map_location="cpu", weights_only=False, mmap=True)
            q_Q, handle = saved["readout"].numpy(), saved.get("handle")
            del saved
        states = load_states(folder, "old")
        readers = point_readers(points, meta, states, mode, readout, q_Q, handle, np.ones(len(points), bool))
        own_N, held_S = endpoint_values(readers, t_N, a_S, b_S)
        del states
        with np.load(folder / "score_old.values.npz", allow_pickle=True) as archive:
            check_archive(points, own_N, archive, mode)
            archived_N = archive[mode]
        changes[name] = (archived_N[b_S] - archived_N[a_S], held_S - own_N[a_S])

    path = adapter / SAVED[COUNTS].relative_to(ADAPTER)
    counts_N = saved_values(f"{path}:off", points.trace_id.to_numpy(str), t_N)
    real_S = counts_N[b_S] - counts_N[a_S]
    # Fixed answer counts and a fixed explicit position give the same value at both ends.
    changes[COUNTS] = real_S, real_S * 0
    return changes


def measured_changes(points, a_S, b_S):
    right_N8 = np.stack(points.v_out) == 1
    first_N4, last_N4 = right_N8.reshape(len(points), 2, 4).transpose(1, 0, 2)
    values = np.array([points.v, first_N4.mean(1), last_N4.mean(1)])
    return values[:, b_S] - values[:, a_S]


def corrections(change_MS, width_S, length, spread, support_only):
    """Return centered changes per token, followed by coefficients for uncovered reasoning and answer tokens."""
    center_length = width_S.sum() if support_only else length
    mean_M1 = change_MS.sum(1, keepdims=True) / max(center_length, 1)
    slopes_MS = change_MS / width_S
    outside_M1 = np.zeros_like(mean_M1) if support_only else -mean_M1
    scale = 0.1 * length / (spread + 1e-4)
    return scale * np.concatenate([slopes_MS - mean_M1, outside_M1, outside_M1], axis=1)


def try_sums(width_S, distance_S, change_MS, target_MS, start, length, spread):
    width_K = np.r_[width_S, start - width_S.sum(), length - start]
    # Two unsupported pieces suffice because every unsupported active token gets the same correction.
    counts_CK = np.zeros((len(CELLS), len(width_K)), int)
    counts_CK[0] = width_K
    counts_CK[1, :-2] = width_S
    counts_CK[2, -2], counts_CK[3, -1] = width_K[-2:]
    for c, distance in enumerate(evaluate.BINS, len(CLASSES)):
        counts_CK[c, :-2] = width_S * (distance_S == distance)
    weights_CK = counts_CK / max(length, 1)

    y_K, a_K, b_K = corrections(target_MS, width_S, length, spread, False)
    target_KF = np.stack([np.ones_like(y_K), y_K, y_K**2, a_K**2, b_K**2, a_K*b_K], axis=1)
    variants = [corrections(change_MS, width_S, length, spread, only) for only in (False, True)]
    x_MK = np.stack(variants, axis=1).reshape(-1, len(width_K))
    x_MK = np.vstack([x_MK, np.zeros_like(y_K)])
    model_CMF = np.stack([weights_CK @ m.T for m in (x_MK, x_MK**2, x_MK*y_K)], axis=-1)
    return counts_CK.sum(1), weights_CK @ target_KF, model_CMF


def summarize(points, tries, spans, changes):
    a_S, b_S = spans
    delta_MS = np.vstack(list(changes.values()))
    target_MS = measured_changes(points, a_S, b_S)
    t_N = points.t.to_numpy()
    measured_S = (t_N[b_S] < points.T1.to_numpy()[b_S]) & np.isfinite(target_MS).all(0)
    keep_S = measured_S & np.isfinite(delta_MS).all(0)
    distances = evaluate.kind_of(t_N[a_S], t_N[b_S], points["first"].to_numpy()[a_S])
    owners = points.iloc[a_S].reset_index(drop=True)
    groups = owners.groupby(["prompt_id", "g"]).indices
    sums, coverage = [], []
    for row in tries.itertuples():
        idx_S = np.asarray(groups.get((row.prompt_id, row.g), []), int)
        coverage.append((measured_S[idx_S].sum(), keep_S[idx_S].sum()))
        idx_S = idx_S[keep_S[idx_S]]
        widths = t_N[b_S[idx_S]] - t_N[a_S[idx_S]]
        sums.append(try_sums(widths, distances[idx_S], delta_MS[:, idx_S], target_MS[:, idx_S],
                             int(row.T1), int(row.E), row.spread))

    variants = [*product(changes, POSITIONS, RULES), ("zero", "real", "pilot")]
    tokens_JC, target_JCF, model_JCMF = map(np.stack, zip(*sums))
    measured_J, shared_J = np.asarray(coverage).T
    return dict(problem=tries.prompt_id.to_numpy(str), g=tries.g.to_numpy(), grade=tries.y1.to_numpy(int),
                box_start=tries.T1.to_numpy(int), active_length=tries.E.to_numpy(int), spread=tries.spread.to_numpy(),
                measured_stretches=measured_J, shared_stretches=shared_J, variant=np.asarray(variants),
                cell=np.asarray(CELLS), tokens=tokens_JC, target=target_JCF, model=model_JCMF,
                model_fields=MODEL_FIELDS, target_fields=TARGET_FIELDS)


def resampled(weights_RP, values_P):
    shape = (len(weights_RP), *values_P.shape[1:])
    flat = values_P.reshape(len(values_P), np.prod(values_P.shape[1:]))
    return (weights_RP @ flat).reshape(shape)


def ratio(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def fold_slopes(model_PMF, fold_P, weights_RP):
    """Fit a single all-active scale per estimator on the other four folds, in every draw."""
    for fold in range(5):
        train_P = fold_P != fold
        train_RMF = resampled(weights_RP[:, train_P], model_PMF[train_P])
        _, xx_RM, xy_RM = train_RMF.transpose(2, 0, 1)
        yield np.divide(xy_RM, xx_RM, out=np.zeros_like(xy_RM), where=xx_RM > 0)


def interval(values_R):
    finite_R = values_R[1:][np.isfinite(values_R[1:])]
    bounds = np.percentile(finite_R, [2.5, 97.5]) if finite_R.size else (np.nan, np.nan)
    return (values_R[0], *bounds)


def gain_rows(key, variants, frozen, raw_RM, scaled_RM, weight_R):
    name, position, rule = key
    m = variants.index(key)
    refs = (("zero", ("zero", "real", "pilot")), ("frozen", (frozen, position, rule)), (COUNTS, (COUNTS, position, rule)),
            (f"{COUNTS} real pilot", (COUNTS, "real", "pilot")), ("reader real pilot", (name, "real", "pilot")))
    for label, ref in refs:
        i = variants.index(ref)
        baseline = "zero" if label == "zero" else f"unscaled {label}"
        for metric, candidates in (("MSE reduction", raw_RM), ("cross-fit MSE reduction", scaled_RM)):
            gain = ratio(candidates[:, m] - raw_RM[:, i], weight_R)
            yield (*key, metric, baseline, *interval(gain))
        if label not in ("zero", COUNTS):
            paired = ratio(scaled_RM[:, m] - scaled_RM[:, i], weight_R)
            yield (*key, "cross-fit MSE reduction", f"cross-fit {label}", *interval(paired))


def metric_rows(model_RMF, target_RF, scaled_RM, variants, frozen):
    weight, _, yy, aa, bb, ab = target_RF.T
    _, xx, xy = model_RMF.transpose(2, 0, 1)
    energy = ratio(ab, weight)
    # An empty bootstrap cell supplies no evidence of positive energy.
    reliable = interval(np.where(weight > 0, energy, 0.))[1] > 0
    yield ("target", "", "", "half cosine", "", *interval(ratio(ab, np.sqrt(aa*bb))))
    yield ("target", "", "", "signal energy", "", *interval(energy))
    gains = 2*xy - xx
    for m, key in enumerate(variants):
        yield from gain_rows(key, variants, frozen, gains, scaled_RM, weight)
        cosine = ratio(xy[:, m], np.sqrt(xx[:, m]*yy))
        corrected = np.full_like(cosine, np.nan)
        share = np.full_like(cosine, np.nan)
        if reliable:
            corrected = ratio(xy[:, m], np.sqrt(xx[:, m]*ab.clip(min=0)))
            # Both means have the same token weight. Keep the paired denominator in each draw.
            np.divide(scaled_RM[:, m], ab, out=share, where=ab != 0)
        for metric, result in (("signed cosine", cosine), ("slope", ratio(xy[:, m], xx[:, m])),
                               ("corrected cosine", corrected), (SHARE, share)):
            yield (*key, metric, "", *interval(result))


def problem_sums(values_J, index_J, n_problems):
    out = np.zeros((n_problems, *values_J.shape[1:]))
    np.add.at(out, index_J, values_J)
    return out


def transfer_rows(model_RMF, target_RF, variants):
    yield ("target", "", "", "signed transfer", "", *interval(ratio(target_RF[:, 1], target_RF[:, 0])))
    for m, variant in enumerate(variants):
        yield (*variant, "signed transfer", "", *interval(ratio(model_RMF[:, m, 0], target_RF[:, 0])))


def with_population(cell, grade, tokens_J, index_J, results):
    present_J = tokens_J > 0
    counts = np.unique(index_J[present_J]).size, present_J.sum(), tokens_J.sum()
    return ((cell, grade, *counts, *row) for row in results)


def population_scores(data, keep_J, variants, frozen):
    problems_P, index_J = np.unique(data["problem"][keep_J], return_inverse=True)
    draws_RP = evaluate._bootstrap(problems_P)
    counts = [np.bincount(row, minlength=len(problems_P)) for row in draws_RP]
    weights_RP = np.vstack([np.ones(len(problems_P)), *counts])
    fold_P = np.random.default_rng(0).permutation(len(problems_P)) % 5
    model_JCMF, target_JCF = data["model"][keep_J], data["target"][keep_J]
    model_PCMF = problem_sums(model_JCMF, index_J, len(problems_P))
    target_PCF = problem_sums(target_JCF, index_J, len(problems_P))
    slopes = list(fold_slopes(model_PCMF[:, 0], fold_P, weights_RP))

    rows = []
    for c, cell in enumerate(CELLS):
        model_RMF = resampled(weights_RP, model_PCMF[:, c])
        target_RF = resampled(weights_RP, target_PCF[:, c])
        scaled_RM = np.zeros(model_RMF.shape[:2])
        for fold, scale_RM in enumerate(slopes):
            held_P = fold_P == fold
            held = resampled(weights_RP[:, held_P], model_PCMF[held_P, c])
            scaled_RM += 2*scale_RM*held[:, :, 2] - scale_RM**2*held[:, :, 1]
        tokens_J = data["tokens"][keep_J, c]
        results = metric_rows(model_RMF, target_RF, scaled_RM, variants, frozen)
        rows.extend(with_population(cell, "all", tokens_J, index_J, results))
        if cell not in CLASSES[1:]:
            continue
        for grade in (0, 1):
            grade_J = data["grade"][keep_J] == grade
            grade_sums = (problem_sums(field[grade_J, c], index_J[grade_J], len(problems_P))
                          for field in (model_JCMF, target_JCF))
            model, target = (resampled(weights_RP, sums) for sums in grade_sums)
            rows.extend(with_population(cell, str(grade), tokens_J[grade_J], index_J[grade_J],
                                        transfer_rows(model, target, variants)))

    table = pd.DataFrame(rows, columns=["cell", "grade", "problems", "tries", "tokens", "reader", "values",
                                        "rule", "metric", "baseline", *INTERVAL])
    return table, fold_P[index_J]


def score(data, frozen):
    shared_J = data["primary"]
    variants = list(map(tuple, data["variant"]))
    tables = []
    for population, keep_J, fold_key in zip(POPULATIONS, (shared_J, np.ones_like(shared_J)), ("primary_fold", "fold")):
        table, folds = population_scores(data, keep_J, variants, frozen)
        table.insert(0, "population", population)
        tables.append(table)
        data[fold_key] = np.full(len(shared_J), -1, int)
        data[fold_key][keep_J] = folds
    return pd.concat(tables, ignore_index=True)


def primary_tries(data, min_stretches, tries_from=None):
    """Select responses with enough shared spans and intersect with the supplied response set when present."""
    keep_J = data["shared_stretches"] >= min_stretches
    rule = f"at least {min_stretches} shared stretch(es)"
    if tries_from is None:
        return keep_J, rule
    with np.load(tries_from, allow_pickle=True) as earlier:
        allowed = set(zip(earlier["problem"][earlier["primary"]].tolist(), earlier["g"][earlier["primary"]].tolist()))
    in_earlier_J = np.array([key in allowed for key in zip(data["problem"].tolist(), data["g"].tolist())])
    return keep_J & in_earlier_J, f"{rule}, and primary in {tries_from.parent.name}"


def format_interval(row):
    if pd.isna(row.estimate):
        return "NA"
    return f"{row.estimate:+.4g} [{row.low95:+.4g}, {row.high95:+.4g}]"


def print_summary(table, data, step, offset):
    primary = table[table.population == POPULATIONS[0]]
    shared_J = data["primary"]
    stretches = data["shared_stretches"][shared_J].sum()
    width = ratio(data["tokens"][shared_J, CLASSES.index("stretch")].sum(), stretches)
    print(f"Primary population: {shared_J.sum()} tries ({data['primary_rule']}) from "
          f"{np.unique(data['problem'][shared_J]).size} problems (step {step}, offset {offset}). "
          "Secondary TSV rows include all mixed-grade tries.")
    print(__doc__.split("\n\n")[1])
    print("Scales are fitted on other problems in each draw. Intervals are 95% problem-bootstrap percentiles.")
    print("The cross-fit signal share divides the MSE gain versus zero by half-split signal energy. "
          "It requires a positive lower 95% energy bound. The fitted counts and position baseline uses real/pilot.")
    pooled = primary[primary.cell.isin(CLASSES) & (primary.metric == "MSE reduction") & (primary.baseline == "zero")]
    for name, block in pooled.groupby("reader", sort=False):
        print(f"\n{name} — primary MSE reduction versus zero")
        wide = block.assign(result=block.apply(format_interval, axis=1)).pivot(
            index="cell", columns=["values", "rule"], values="result")
        print(wide.reindex(CLASSES).to_string(na_rep="NA"))

    for cell in ("stretch", "all active"):
        block = primary[primary.cell == cell]
        target = block[block.reader == "target"].set_index("metric")
        energy = target.loc["signal energy"]
        print(f"\n{cell} — target half cosine {format_interval(target.loc['half cosine'])}, "
              f"signal energy {format_interval(energy)}, mean shared stretch width {width:.4g} tokens, "
              f"{stretches} stretches, {energy.tokens} cell tokens, {energy.tries} tries, {energy.problems} problems")
        print(compact_scores(block).to_string(na_rep="NA", float_format=lambda v: f"{v:+.4g}"))


def compact_scores(block):
    index = ["reader", "values", "rule"]
    estimators = block[(block.reader != "target") & (block.grade == "all")]
    scores = estimators.pivot(index=index, columns=["metric", "baseline"], values="estimate")
    columns = {("signed cosine", ""): "signed cosine", ("corrected cosine", ""): "corrected cosine",
               ("slope", ""): "slope", ("MSE reduction", "zero"): "MSE gain vs zero",
               ("cross-fit MSE reduction", "zero"): "cross-fit gain vs zero",
               ("cross-fit MSE reduction", "cross-fit frozen"): "both fitted vs frozen",
               ("cross-fit MSE reduction", f"cross-fit {COUNTS} real pilot"): "both fitted vs counts and position"}
    compact = scores[list(columns)].set_axis(columns.values(), axis=1)
    shares = estimators[estimators.metric == SHARE].set_index(index)
    compact["cross-fit signal share [95% interval]"] = shares.apply(format_interval, axis=1)
    return compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reader", nargs=3, action="append", required=True,
                        metavar=("NAME", "EXTRACTION", "CHECKPOINT_OR_OFF"))
    parser.add_argument("--step", type=int, default=1,
                        help="join every STEP-th point of a try (1 = adjacent points; the yardstick uses 4)")
    parser.add_argument("--offset", type=int, default=0, help="start each try's chain at this point (0 to STEP - 1)")
    parser.add_argument("--min-stretches", type=int, default=1,
                        help="primary population: tries with at least this many shared stretches (2 or more permits "
                             "a nonzero support-only correction)")
    parser.add_argument("--tries-from", type=Path, metavar="NPZ",
                        help="also restrict the primary population to the primary tries of an earlier run")
    args = parser.parse_args()
    if min(args.step, args.min_stretches) < 1 or not 0 <= args.offset < args.step:
        parser.error("--step and --min-stretches must be positive and --offset below --step")
    specs = args.reader
    if not any(checkpoint == "off" for _, _, checkpoint in specs):
        specs = [("frozen", specs[0][1], "off"), *specs]
    frozen = next(name for name, _, checkpoint in specs if checkpoint == "off")
    names = [name for name, _, _ in specs]
    if len(set(names + [COUNTS, "target", "zero"])) != len(names) + 3:
        parser.error("Reader names must be distinct and exclude zero, target, and counts and position")
    points, meta = score_points("old")
    spans = chain_spans(points, args.step, args.offset)
    changes = read_changes(points, meta, spans, specs, args.adapter)
    data = summarize(points, mixed_tries(meta), spans, changes)
    data["primary"], data["primary_rule"] = primary_tries(data, args.min_stretches, args.tries_from)
    table = score(data, frozen)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "step_correction_error.tsv", sep="\t", index=False, na_rep="NA")
    shares = table.loc[table.metric == SHARE, INTERVAL].to_numpy()
    np.savez_compressed(args.output_dir / "step_correction_error.npz", **data, frozen_reader=frozen,
                        reader_inputs=np.asarray(specs), adapter=str(args.adapter), step=args.step, offset=args.offset,
                        signal_share=shares.reshape(len(POPULATIONS), len(CELLS), len(data["variant"]), len(INTERVAL)),
                        signal_share_axes=["population", "cell", "variant", "statistic"],
                        population=POPULATIONS, statistic=INTERVAL,
                        variant_fields=["reader", "values", "rule"])
    print_summary(table, data, args.step, args.offset)


if __name__ == "__main__":
    main()
