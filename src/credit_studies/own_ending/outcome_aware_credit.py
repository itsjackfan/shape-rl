"""Rank credit on spans of a finished try, a sampled response with a known final grade. For a span [a,b] in token
positions, let h = (b-a)/T, where T is the first-answer position. R is the try's grade and B is the mean grade of
the other answered tries of the problem. Length allocation L = h*(R-B) gives equal credit per token within a try.
Compute L directly for each span so tied allocations stay tied.

On the old set (development problems), compare L with the reader change d = V(b)-V(a), the sums L+w*d for
w = 0.5, 1, 2, 4, and the baseline form h*(R-(V(a)+V(b))/2). The exchange control substitutes a different try's
change for d, alone or in L+d, on matched spans only. The partner must give the same answer and grade, in the same
problem and distance band. Minimize the larger discrepancy in span length and tokens remaining to the answer,
allowing at most 128 tokens in either. A unique answer has no match. OUT_JSON reports matched and total span counts,
problem and within-try ranks against measured continuation changes, and paired differences by pre-answer distance.

Usage: python -m credit_studies.own_ending.outcome_aware_credit [--set old] OUT_JSON NAME=VALUES_NPZ[:KEY] ...
       python -m credit_studies.own_ending.outcome_aware_credit --set comp OUT_JSON EXTRACTION_DIRECTORY
KEY defaults to on. On comp (competition problems), both peer rules share finite endpoints after exclusions.
Rank 256- and 1,024-token spans ending over 1,024 tokens before the answer. Each width needs ten common spans.
Report L, d, L+d, counts and position, and agreement between changes from the first and last four continuations.

Dimensions: N points, S spans, P problems, R bootstrap draws, C continuations.
"""
import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from credit import evaluate
from credit.data import comp_points, score_points
from credit_studies.peer_readout.mask_values import retained_points
from credit_studies.own_ending.own_ending_floor import own_and_peer_grades
from credit_studies.peer_readout.peer_box_check import competition_metadata, write_competition_peers
from credit_studies.yardstick import LEVELS, cell_report, per_problem, saved_values, summary

WEIGHTS = (0.5, 1., 2., 4.)
READERS = ('extension', 'original', 'frozen')
PAIRS = (('extension', 'frozen'), ('original', 'frozen'), ('extension', 'original'))


def partners(points, meta, a_S, b_S, cell_S, own_N):
    """Match another response's span on problem, answer, grade, and distance band, or return -1 when none qualifies.
    Both length and remaining distance to the answer must match within 128 tokens.
    """
    category_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
    t_N, tries_N, prob_N = points.t.values, points.g.values.astype(int), points.prompt_id.values
    length_S, gap_S = t_N[b_S] - t_N[a_S], points['first'].values[b_S] - t_N[b_S]
    category_S = np.array([category_of.get((prob_N[a], tries_N[a]), -1) for a in a_S])
    out_S = np.full(len(a_S), -1)
    for problem in np.unique(prob_N[a_S]):
        of_S = np.flatnonzero((prob_N[a_S] == problem) & (category_S >= 0))
        for s in of_S:
            other_S = of_S[(category_S[of_S] == category_S[s]) & (tries_N[a_S[of_S]] != tries_N[a_S[s]])
                           & (cell_S[of_S] == cell_S[s]) & (own_N[a_S[of_S]] == own_N[a_S[s]])]
            cost_S = np.maximum(np.abs(length_S[other_S] - length_S[s]), np.abs(gap_S[other_S] - gap_S[s]))
            if len(other_S) and cost_S.min() <= 128:
                out_S[s] = other_S[cost_S.argmin()]
    return out_S


def length_allocation(points, own_N, peers_N, a_S, b_S):
    """Multiply the final grade minus the mean grade of other answered responses by span length / first-answer position.
    Compute the change directly to preserve ties between equal allocations.
    """
    t_N = points.t.values
    share_S = (t_N[b_S] - t_N[a_S]) / points['first'].values[a_S]
    return share_S * (own_N[a_S] - peers_N[a_S])


def span_counts(points, a_S):
    rows = points.iloc[a_S]
    return {'spans': len(rows), 'tries': int(rows.trace_id.nunique()), 'problems': int(rows.prompt_id.nunique())}


def contributing_tries(per, prob_S, try_S, target_S, within):
    kept_S = np.isin(prob_S, list(per))
    groups = np.unique(try_S[kept_S])
    if not within:
        return len(groups)
    return sum(1 for g in groups if (try_S == g).sum() >= 3 and np.ptp(target_S[try_S == g]) > 0)


def rank_rows(reads, contrasts, prob_S, try_S, probs_P, draws_RP):
    rows = {}
    for level, tries in zip(LEVELS, (None, try_S)):
        estimates, block = {}, {}
        for name, (change_S, target_S) in reads.items():
            per = per_problem(change_S, target_S, prob_S, tries)
            estimates[name] = per
            block[name] = summary(per, probs_P, draws_RP)
            block[name]['tries'] = contributing_tries(per, prob_S, try_S, target_S, tries is not None)
        for left, right in contrasts:
            gap, draws_R, shared = evaluate.paired_shared(estimates[left], estimates[right], probs_P, draws_RP)
            block[f'{left} minus {right}'] = {
                'difference': round(gap, 4) if shared else None,
                'ci95': evaluate._q95(draws_R) if shared else None, 'shared problems': shared}
        rows[level] = block
    return rows


def far_reads(points, values, suffix, a_S, b_S, allocation_S, halves):
    """Return predicted and measured changes on the selected spans, including the grade advantage allocated by length.
    The continuation reference compares changes measured from two disjoint sets of continuations.
    """
    dy_S = points.v.values[b_S] - points.v.values[a_S]
    reads = {'length allocation': (allocation_S, dy_S)}
    for name in (*READERS, 'frozen_counts'):
        v_N = values[name + suffix]
        change_S = v_N[b_S] - v_N[a_S]
        if name == 'frozen_counts':
            reads['counts and position'] = (change_S, dy_S)
        else:
            reads[name] = (change_S, dy_S)
            reads[name + ' plus allocation'] = (allocation_S + change_S, dy_S)
    reads['continuation halves'] = tuple(v_N[b_S] - v_N[a_S] for v_N in halves)
    return reads


def far_table(points, meta, values, retained_N):
    prob_N, try_N, t_N = points.prompt_id.values, points.trace_id.values, points.t.values
    probs_P = np.unique(prob_N[retained_N])
    draws_RP = evaluate._bootstrap(probs_P)
    own_N, peers_N = own_and_peer_grades(points, meta)
    grades_NC = np.stack(points.v_out.values) == 1
    if grades_NC.shape[1] != 8:
        raise ValueError('The reference uses the first four and last four of eight continuations.')
    halves = (grades_NC[:, :4].mean(1), grades_NC[:, 4:].mean(1))
    eligible_N = retained_N & np.isfinite(points.v.values) & np.isfinite(own_N) & np.isfinite(peers_N)
    support = {}
    for rule, suffix in (('saved', ''), ('strict', '_strict')):
        finite_N = np.all([np.isfinite(values[name + suffix]) for name in (*READERS, 'frozen_counts')], axis=0)
        support[rule] = eligible_N & finite_N
    common_N = support['saved'] & support['strict']
    contrasts = list(PAIRS) + [(a + ' plus allocation', b + ' plus allocation') for a, b in PAIRS]
    contrasts += [(name + ' plus allocation', 'length allocation') for name in READERS]

    report = {}
    for step, label, starts_S, ends_S, _ in evaluate._span_groups(points, retained_N, 'comp'):
        width = step * 256
        if not np.all(t_N[ends_S] - t_N[starts_S] == width):
            raise ValueError(f'A {width}-token cell contains a gap in the recorded positions.')
        far_S = evaluate.kind_of(t_N[starts_S], t_N[ends_S], points['first'].values[starts_S]) == evaluate.BINS[2]
        a_S, b_S = starts_S[far_S], ends_S[far_S]
        coverage = {'before exclusions': span_counts(points, a_S)}
        masks = {name: eligible_N & np.isfinite(v_N) for name, v_N in values.items()}
        for name, mask_N in {'after exclusions': retained_N, **masks, **support, 'common': common_N}.items():
            selected_S = mask_N[a_S] & mask_N[b_S]
            coverage[name] = span_counts(points, a_S[selected_S])
        keep_S = common_N[a_S] & common_N[b_S]
        a_S, b_S = a_S[keep_S], b_S[keep_S]
        allocation_S = length_allocation(points, own_N, peers_N, a_S, b_S)
        block = {'coverage': coverage}
        if len(a_S) < 10:
            report[label] = {**block, 'ranks': None, 'reason': 'Fewer than ten common far spans.'}
            continue
        for rule, suffix in (('saved', ''), ('strict', '_strict')):
            reads = far_reads(points, values, suffix, a_S, b_S, allocation_S, halves)
            block[rule] = rank_rows(reads, contrasts, prob_N[a_S], try_N[a_S], probs_P, draws_RP)
        report[label] = block
    return report


def competition_table(out_json, folder):
    if out_json.exists():
        raise FileExistsError(out_json)
    points, meta, anchors = competition_metadata()
    retained_N = retained_points(points, folder / 'copies.json')
    with TemporaryDirectory(dir=out_json.parent) as tmp:
        peer_npz = Path(tmp) / 'peers.npz'
        write_competition_peers(peer_npz, folder, points, meta, anchors, retained_N)

        with np.load(peer_npz, allow_pickle=False) as peers:
            if not np.array_equal(peers['keys'], points.trace_id) or not np.array_equal(peers['t'], points.t):
                raise ValueError('Competition endpoint coordinates differ from the point metadata.')
            values = {name + suffix: peers[name + suffix]
                      for name in (*READERS, 'frozen_counts') for suffix in ('', '_strict')}
        if any(value_N.shape != (len(points),) for value_N in values.values()):
            raise ValueError('Competition endpoint arrays differ in size from the point metadata.')
        measured = comp_points()
        if not measured[points.columns].equals(points):
            raise ValueError('Competition point metadata changed before table construction.')
        report = {'set': 'comp', 'excluded prompt ids': sorted(set(points.prompt_id[~retained_N])),
                  'points': len(points), 'points after exclusions': int(retained_N.sum()),
                  'far spans': far_table(measured, meta, values, retained_N)}
        table = Path(tmp) / 'table.json'
        table.write_text(json.dumps(report, indent=1, allow_nan=False))
        os.link(table, out_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', choices=('old', 'comp'), default='old')
    parser.add_argument('out_json', type=Path)
    parser.add_argument('entries', nargs='+')
    args = parser.parse_args()
    if args.set == 'comp':
        if len(args.entries) != 1:
            parser.error('--set comp requires OUT_JSON EXTRACTION_DIRECTORY')
        competition_table(args.out_json, Path(args.entries[0]).resolve())
        return
    out_json, entries = args.out_json, [arg.split('=', 1) for arg in args.entries]
    points, meta = score_points('old')
    keys_N, t_N, prob_N, y_N = points.trace_id.values.astype(str), points.t.values, points.prompt_id.values, points.v.values
    values = {name: saved_values(spec, keys_N, t_N) for name, spec in entries}
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    own_N, peers_N = own_and_peer_grades(points, meta)
    probs_P = np.unique(prob_N)
    draws_RP, report = evaluate._bootstrap(probs_P), {}

    _, _, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, 'old'))
    before = [(cell, mask_S) for cell, mask_S in bins if cell.startswith('before')]
    cells = [('before the answer, all distances', np.any([mask_S for _, mask_S in before], 0)), *before]
    cell_S = np.full(len(a_S), -1)
    for k, (_, mask_S) in enumerate(before):
        cell_S[mask_S] = k
    partner_S = partners(points, meta, a_S, b_S, cell_S, own_N)
    share = (t_N[b_S] - t_N[a_S]) / points['first'].values[a_S]
    allocation_S = length_allocation(points, own_N, peers_N, a_S, b_S)

    for name, v_N in values.items():
        counted_S, dy_S = v_N[b_S] - v_N[a_S], y_N[b_S] - y_N[a_S]
        reads = {'length allocation': allocation_S, 'counted': counted_S,
                 'baseline form': share * (own_N[a_S] - (v_N[a_S] + v_N[b_S]) / 2)}
        reads.update({f'sum, weight {w:g}': allocation_S + w * counted_S for w in WEIGHTS})
        exchanged_S = counted_S[np.maximum(partner_S, 0)]
        control = {'sum, real': allocation_S + counted_S, 'sum, exchanged': allocation_S + exchanged_S,
                   'counted, real': counted_S, 'counted, exchanged': exchanged_S, 'length allocation': allocation_S}
        report[name] = {}
        for cell, mask_S in cells:
            block = cell_report({key: (d_S[mask_S], dy_S[mask_S]) for key, d_S in reads.items()}, ['length allocation'],
                                prob_N[a_S][mask_S], keys_N[a_S][mask_S], probs_P, draws_RP)
            matched_S = mask_S & (partner_S >= 0)
            exchange = cell_report({key: (d_S[matched_S], dy_S[matched_S]) for key, d_S in control.items()},
                                   ['sum, exchanged', 'counted, exchanged'], prob_N[a_S][matched_S],
                                   keys_N[a_S][matched_S], probs_P, draws_RP)
            report[name][cell] = {'spans': int(mask_S.sum()), 'matched spans': int(matched_S.sum()), **block,
                                  'exchange control': exchange}
        pooled = report[name][cells[0][0]]
        line = [f"{key} {pooled['problem rank'][key]['rank']:.3f} / {pooled['within-try rank'][key]['rank']:.3f}" for key in reads]
        print(f'{name} | ' + ' | '.join(line), flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
