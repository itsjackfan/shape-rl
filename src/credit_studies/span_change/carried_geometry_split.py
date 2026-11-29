"""Measure how position, query state and states of other responses to the same problem affect span credit.
Credit is the change in predicted success probability between two scored positions.

Each try (one sampled response) keeps the answer bank from its answered peers, the other tries for that problem.
All five credits subtract the same start value. "position only" advances the token count. "states only" advances
the query and its nearby peer states. "query only" advances just the query. "query held" advances position and peers
while keeping the start query. "real" advances all three. These substitutions need not add up to the real credit.

Each --reader writes NAME.tsv with ranks, 95% problem-bootstrap intervals and eligible counts. NAME.npz stores
one row per span and peer rule, with token endpoints, final grade, measured value change and all five credits.
A pre-answer span appears in both its distance bin and the pooled bin. The saved rule allows peers within 128 tokens
of the query. The strict rule also requires each peer point to precede its own first answer mention.
Compare reports paired rank differences from the first input. Profile groups pooled spans by end position and grade.

Usage: python -m credit_studies.span_change.carried_geometry_split --output-dir DIR --reader NAME DIR CKPT_OR_OFF
       python -m credit_studies.span_change.carried_geometry_split compare --output TSV BASE.npz READER.npz ...
       python -m credit_studies.span_change.carried_geometry_split profile --output TSV READER.npz

N points, S spans, A references, D features, Q readout coefficients, P problems, R bootstrap draws.
"""
import argparse
from functools import partial
from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from credit import evaluate
from credit.data import A_ROOT, score_points
from credit.estimator import Readout
from credit_studies.peer_readout.peer_reference_read import load_states
from credit_studies.span_change.span_change_head import ADAPTER, OLD, SAVED
from credit_studies.yardstick import LEVELS, per_problem, saved_values, summary

POOLED = "before the answer, all distances"
COUNTS = "counts and position (saved peers)"
HALVES = "continuation halves"
STAT = "rank or difference"
BOUNDS = ["95% low", "95% high"]
SUPPORT = ["eligible problems", "eligible spans"]
INDEX = ["peers", "span group", "full cell", "level"]
POSITION = "position only"
STATES = "states only, query and peers"
PARTS = ["real", POSITION, STATES, "query held", "query only"]
SPAN_KEY = ["peers", "cell", "problem", "try", "start", "end"]
BANDS = ["0-512", "513-1,024", "1,025-2,048", "2,049-4,096", ">4,096"]


def state_rows(points, states):
    coordinates = dict(zip(zip(states["keys"], states["ts"]), range(len(states["ts"]))))
    return np.array([coordinates.get(key, -1) for key in zip(points.trace_id, points.t)])


def point_banks(points, meta, states, state_N, peer_ok_N, sort_peers=False):
    """Return the nearest eligible peer positions and the answer references from other responses to the same problem."""
    anchors = dict(zip(zip(states["akeys_p"], states["akeys_g"]), range(len(states["akeys_g"]))))
    labels = {(p, g): (cat, grade) for p, g, cat, grade in
              zip(meta.prompt_id, meta.g, meta.cat, meta.y1) if cat >= 0}
    t_N, try_N = points.t.to_numpy(), points.g.to_numpy()

    for problem, rows in points.groupby("prompt_id", sort=False).indices.items():
        usable = rows[state_N[rows] >= 0]
        peers = np.array([r for r in usable if (problem, try_N[r]) in labels and peer_ok_N[r]], int)
        answered = sorted(g for p, g in anchors if p == problem and (p, g) in labels)
        for g in np.unique(try_N[usable]):
            others = [(problem, other) for other in answered if other != g]
            if len(others) < 2:
                continue
            cats_A, grades_A = np.asarray([labels[key] for key in others]).T
            bank = ([anchors[key] for key in others], cats_A, grades_A)
            candidates = peers[try_N[peers] != g]
            for row in usable[try_N[usable] == g]:
                near = candidates[np.abs(t_N[candidates] - t_N[row]) <= 128]
                nearest = evaluate._nearest(near, try_N, t_N, row)
                if sort_peers:
                    nearest.sort(key=lambda r: try_N[r])
                if nearest:
                    yield row, state_N[nearest], bank


def centered_value(point_D, t, *, centre_D, bank_AD, centered_AD, **readout):
    return evaluate._value(centered_AD, point_D - centre_D, t=t, absolute=(point_D, bank_AD), **readout)


def point_readers(points, meta, states, mode, readout, q_Q, handle, peer_ok_N):
    """Yield a value function for each point with its peer responses fixed and its query state and position variable."""
    points_ND, refs_AD = states[mode], states["a" + mode]
    spreads = tuple(np.asarray(readout[k], np.float32) for k in ("xsd", "asd"))
    unmatched = float(readout["unm_grade"])
    peer_match = len(q_Q) in (7, 8)
    if len(q_Q) not in (5, 6, 7, 8):
        raise ValueError(f"Unsupported reader with {len(q_Q)} coefficients")
    state_N = state_rows(points, states)
    banks = point_banks(points, meta, states, state_N, peer_ok_N, sort_peers=peer_match)
    if peer_match:
        model = Readout.from_peer_checkpoint(q_Q)
    else:
        if handle and handle.get("kind") not in (None, "direction", "match"):
            raise ValueError(f"Unsupported reader handle {handle['kind']!r}")
        points_ND = (points_ND.astype(np.float32) - np.asarray(readout["xmu"], np.float32)) / spreads[0]
        refs_AD = (refs_AD.astype(np.float32) - np.asarray(readout["amu"], np.float32)) / spreads[1]

    def with_query(read, row, t):
        query = state_N[row]
        return read(points_ND[query], t=t) if query >= 0 else np.nan

    for row, peers, (anchors, cats_A, grades_A) in banks:
        bank_AD = refs_AD[anchors]
        if peer_match:
            read = partial(evaluate._peer_value, peers_ND=points_ND[peers], refs_AD=bank_AD,
                           spreads=spreads, categories_A=cats_A, grades_A=grades_A,
                           readout=model, unmatched=unmatched)
        else:
            read = partial(centered_value, centre_D=points_ND[peers].mean(0), bank_AD=bank_AD,
                           centered_AD=bank_AD - bank_AD.mean(0), categories_A=cats_A,
                           grades_A=grades_A, q_Q=q_Q, unm=unmatched, handle=handle)
        yield row, partial(with_query, read)


def reference_population(points, meta, adapter):
    """Return masks for shared saved endpoints and for the subset with eligible pre-answer peers."""
    keys_N, t_N = points.trace_id.to_numpy(str), points.t.to_numpy()
    frozen = adapter / OLD.relative_to(ADAPTER)
    sources = [str(adapter / path.relative_to(ADAPTER)) for path in SAVED.values()]
    sources.append(f"{frozen}/score_old.values.npz:off")
    saved_N = np.logical_and.reduce([np.isfinite(saved_values(path, keys_N, t_N)) for path in sources])

    pieces = {k: [] for k in ("keys", "ts", "akeys_p", "akeys_g")}
    for _, path in evaluate._shards(frozen, "old"):
        with np.load(path, allow_pickle=True) as shard:
            for k in pieces:
                pieces[k].append(shard[k])
    coordinates = {k: np.concatenate(arrays) for k, arrays in pieces.items()}
    strict_N = np.zeros(len(points), bool)
    state_N = state_rows(points, coordinates)
    for row, *_ in point_banks(points, meta, coordinates, state_N, t_N < points["first"].to_numpy()):
        strict_N[row] = True
    return {"saved": saved_N, "strict": saved_N & strict_N}


def endpoint_changes(readers, t_N, a_S, b_S):
    """Every fourth point gives each row at most one successor and one predecessor."""
    outgoing_N = np.full(len(t_N), -1)
    incoming_N = outgoing_N.copy()
    outgoing_N[a_S] = incoming_N[b_S] = np.arange(len(a_S))
    own_N = np.full(len(t_N), np.nan)
    ends = {part: np.full(len(a_S), np.nan) for part in PARTS[1:]}

    for row, value in readers:
        own_N[row] = value(row, t_N[row])
        out, inc = outgoing_N[row], incoming_N[row]
        if out >= 0:
            end = b_S[out]
            ends[POSITION][out] = value(row, t_N[end])
            ends["query only"][out] = value(end, t_N[row])
        if inc >= 0:
            start = a_S[inc]
            ends[STATES][inc] = value(row, t_N[start])
            ends["query held"][inc] = value(start, t_N[row])
    ends["real"] = own_N[b_S]
    return own_N, {part: ends[part] - own_N[a_S] for part in PARTS}


def check_archive(points, own_N, archive, mode):
    np.testing.assert_array_equal(points.trace_id.to_numpy(str), archive["keys"].astype(str))
    np.testing.assert_array_equal(points.t.to_numpy(), archive["t"])
    np.testing.assert_allclose(own_N, archive[mode], atol=1e-6, rtol=0, equal_nan=True,
                               err_msg=f"Rebuilt {mode} endpoint values differ from score_old.values.npz")


def rank_rows(changes, measured_S, prob_S, try_S, probs_P, draws_RP):
    """Rank predicted and measured changes by Spearman correlation, averaging ties. A problem or try needs at least
    three spans with varying measured changes. A constant prediction scores zero. For the within-try score, average
    eligible try ranks equally in each problem. Weight each problem's rank by its number of eligible spans.
    """
    for level, groups in zip(LEVELS, (None, try_S)):
        ranks = {name: per_problem(dp_S, measured_S, prob_S, groups) for name, dp_S in changes.items()}
        ranks[f"real minus {POSITION}"] = {
            p: (r - ranks[POSITION][p][0], n) for p, (r, n) in ranks["real"].items()
        }
        ranks[f"{STATES} minus zero"] = ranks[STATES]
        for entry, per in ranks.items():
            row = summary(per, probs_P, draws_RP)
            low, high = row["ci95"] or (None, None)
            yield level, entry, row["rank"], low, high, row["problems"], row["spans"]


def reader_table(points, meta, states, mode, readout, q_Q, handle, archive, references, population):
    t_N, prob_N, try_N = (points[k].to_numpy() for k in ("t", "prompt_id", "trace_id"))
    try_keys = pd.MultiIndex.from_frame(points[["prompt_id", "g"]])
    grade_N = meta.set_index(["prompt_id", "g"]).y1.loc[try_keys].to_numpy()
    y_N = points.v.to_numpy()
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    _, group, a_S, b_S, bins = next(evaluate._span_groups(points, population["saved"], "old"))
    cells = {cell: mask for cell, mask in bins if cell in evaluate.BINS}
    cells[POOLED] = np.logical_or.reduce([cells.get(c, np.zeros(len(a_S), bool)) for c in evaluate.BINS[:3]])
    rows, spans = [], []

    for rule, ok_N in (("saved", np.ones(len(points), bool)), ("strict", t_N < points["first"].values)):
        readers = point_readers(points, meta, states, mode, readout, q_Q, handle, ok_N)
        own_N, changes = endpoint_changes(readers, t_N, a_S, b_S)
        if rule == "saved":
            check_archive(points, own_N, archive, mode)
            # Keep the archive's original rank ties after checking the reconstruction.
            saved_N = archive[mode]
            changes["real"] = saved_N[b_S] - saved_N[a_S]
        available_S = population[rule][a_S] & population[rule][b_S]
        for cell, mask in cells.items():
            keep_S = available_S & mask
            a, b = a_S[keep_S], b_S[keep_S]
            selected = {entry: dp_S[keep_S] for entry, dp_S in changes.items()}
            if not all(np.isfinite(dp_S).all() for dp_S in selected.values()):
                raise ValueError(f"Reader cannot value every reference span in {rule}, {cell}")
            measured_S = y_N[b] - y_N[a]
            spans.append(pd.DataFrame({"problem": prob_N[a], "try": try_N[a], "start": t_N[a],
                                       "end": t_N[b], "cell": cell, "peers": rule, "grade": grade_N[a],
                                       "measured": measured_S, **selected}))
            for result in rank_rows(selected, measured_S, prob_N[a], try_N[a], probs_P, draws_RP):
                rows.append((rule, group, cell, *result))

    columns = [*INDEX, "entry", STAT, *BOUNDS, *SUPPORT]
    scored = pd.DataFrame(rows, columns=columns)
    # The continuation-half control has its own target and eligible spans.
    keys = scored[INDEX].drop_duplicates()
    controls = keys.merge(references, on=INDEX, how="left", validate="one_to_many")
    if len(controls) != 2 * len(keys) or controls["entry"].isna().any():
        raise ValueError("Missing shared reference rows in span_geometry_rescore.tsv")
    table = pd.concat([scored, controls[columns]], ignore_index=True).sort_values(INDEX, kind="stable")
    return table, pd.concat(spans, ignore_index=True)


def score_reader(inputs, adapter, folder, checkpoint):
    points, meta, readout, references, population = inputs
    folder = adapter / folder
    mode = "off" if checkpoint == "off" else "on"
    q_Q, handle = np.asarray(readout["params"]), None
    if mode == "on":
        saved = torch.load(adapter / checkpoint, weights_only=False, map_location="cpu", mmap=True)
        q_Q, handle = saved["readout"].numpy(), saved.get("handle")
        del saved
    states = load_states(folder, "old")
    with np.load(folder / "score_old.values.npz", allow_pickle=True) as archive:
        return reader_table(points, meta, states, mode, readout, q_Q, handle, archive, references, population)


def save_spans(path, spans, probs_P):
    # Use native arrays, including Unicode identifiers, so archives need no pickle.
    arrays = {col: np.asarray(spans[col].tolist()) for col in spans}
    np.savez_compressed(path, bootstrap_problems=np.asarray(probs_P.tolist()), **arrays)


def load_spans(path):
    with np.load(path) as archive:
        spans = pd.DataFrame({k: archive[k] for k in archive.files if k != "bootstrap_problems"})
        return spans, archive["bootstrap_problems"]


def compare_cell(sample, names, probs_P, draws_RP):
    measured_S = sample[0]["measured"].to_numpy()
    prob_S, try_S = (sample.index.get_level_values(k).to_numpy() for k in ("problem", "try"))
    levels = zip(LEVELS, (None, try_S))
    for (level, groups), part in product(levels, PARTS):
        ranks = [per_problem(sample[i][part].to_numpy(), measured_S, prob_S, groups) for i in range(len(names))]
        for name, per in zip(names, ranks):
            rank = summary(per, probs_P, draws_RP)
            paired = {p: (r - ranks[0][p][0], n) for p, (r, n) in per.items()}
            diff = summary(paired, probs_P, draws_RP)
            yield (level, part, name, names[0], rank["rank"], *(rank["ci95"] or (None, None)),
                   diff["rank"], *(diff["ci95"] or (None, None)), rank["problems"], rank["spans"])


def compare(paths):
    """Match spans by identity across all inputs before ranking their predicted changes."""
    archives = [load_spans(path) for path in paths]
    probs_P = archives[0][1]
    draws_RP = evaluate._bootstrap(probs_P)
    names = [path.stem for path in paths]
    readers = [spans.set_index(SPAN_KEY) for spans, _ in archives]
    common = pd.concat(readers, keys=range(len(readers)), axis=1, join="inner")
    for i in range(1, len(readers)):
        np.testing.assert_array_equal(common[i]["measured"], common[0]["measured"],
                                      err_msg="Measured changes differ on common spans")

    rows = []
    rules, cells = (common.index.get_level_values(k) for k in ("peers", "cell"))
    for rule, cell in product(("saved", "strict"), [*evaluate.BINS, POOLED]):
        sample = common.loc[(rules == rule) & (cells == cell)]
        rows.extend((rule, cell, *row) for row in compare_cell(sample, names, probs_P, draws_RP))
    return pd.DataFrame(rows, columns=["peers", "cell", "level", "part", "reader", "baseline", "rank",
                                       *BOUNDS, "minus baseline", "difference 95% low", "difference 95% high",
                                       *SUPPORT])


def profile(path):
    """Average changes and changes per 1,000 tokens, giving contributing problems equal weight within each group."""
    spans, _ = load_spans(path)
    before = spans.loc[spans.cell == POOLED].copy()
    before["band"] = pd.cut(before.end, [-np.inf, 512, 1024, 2048, 4096, np.inf], labels=BANDS)
    width_S = before.end - before.start
    rates = before[PARTS].mul(1000 / width_S, axis=0)
    measures = pd.concat({"mean change": before[PARTS], "mean per 1,000 tokens": rates}, axis=1)
    rows = []
    for (rule, band, grade), sample in before.groupby(["peers", "band", "grade"], observed=True):
        by_problem = measures.loc[sample.index].groupby(sample.problem).mean()
        draws_RP = evaluate._bootstrap(by_problem.index)
        for (stat, part), values_P in by_problem.items():
            boot_R = values_P.to_numpy()[draws_RP].mean(1)
            low, high = np.percentile(boot_R, [2.5, 97.5])
            rows.append((rule, band, {0: "wrong", 1: "right"}[grade], part, stat, values_P.mean(),
                         low, high, len(by_problem), len(sample)))
    return pd.DataFrame(rows, columns=["peers", "end position", "final answer", "part", "statistic",
                                       "mean", *BOUNDS, "problems", "spans"])


def saved_command(mode, argv):
    parser = argparse.ArgumentParser(description={"compare": compare.__doc__, "profile": profile.__doc__}[mode])
    parser.add_argument("archives", nargs="+" if mode == "compare" else 1, type=Path, metavar="NPZ")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    table = compare(args.archives) if mode == "compare" else profile(args.archives[0])
    table.to_csv(args.output, sep="\t", index=False, na_rep="NA")


def main():
    if sys.argv[1:2] in (["compare"], ["profile"]):
        return saved_command(sys.argv[1], sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, default=A_ROOT / "adapter")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--reader", nargs=3, metavar=("NAME", "EXTRACTION", "CHECKPOINT_OR_OFF"),
                        required=True, action="append", help="Paths relative to --adapter")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    readout = torch.load(args.adapter / "v2/readout0.pt", map_location="cpu", weights_only=False)
    source = pd.read_csv(args.adapter / "diag/span_geometry_rescore.tsv", sep="\t")
    references = source[(source.fit == "shared") & source.entry.isin([COUNTS, HALVES])]
    points, meta = score_points("old")
    inputs = (points, meta, readout, references, reference_population(points, meta, args.adapter))
    pooled_far = []
    for name, folder, checkpoint in args.reader:
        table, spans = score_reader(inputs, args.adapter, folder, checkpoint)
        table.insert(0, "reader", name)
        table.to_csv(args.output_dir / f"{name}.tsv", sep="\t", index=False, na_rep="NA")
        save_spans(args.output_dir / f"{name}.npz", spans, np.unique(points.prompt_id))
        print(table.to_string(index=False, na_rep="NA"), flush=True)
        pooled_far.append(table[table["full cell"].isin([POOLED, evaluate.BINS[2]])])

    combined = pd.concat(pooled_far)
    interval = combined[[STAT, *BOUNDS]].apply(
        lambda r: "NA" if pd.isna(r.iloc[0]) else "{:+.4f} [{:+.4f}, {:+.4f}]".format(*r), axis=1)
    wide = combined.assign(interval=interval).pivot(index=["full cell", "peers", "level", "reader"],
                                                    columns="entry", values="interval")
    print("\nPooled and far spans before the answer (95% problem-bootstrap intervals)")
    print(wide.to_string())


if __name__ == "__main__":
    main()
