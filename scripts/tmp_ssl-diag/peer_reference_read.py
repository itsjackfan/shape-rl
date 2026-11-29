"""Which references carry credit: the other tries' ANSWER-END cue states, or their cue states at the SAME position?

Usage: PYTHONPATH=<repo>/src python peer_reference_read.py OUT_JSON {old,comp} CHECKPOINT_PT STATES_FOLDER

STATES_FOLDER holds states_<set>_*.npz of credit.evaluate extract for CHECKPOINT_PT. For every measured point (try
i, position t) the counted read compares the point's centred cue state with the cue states at the END of the other
tries (answer references). Here three reads share one formula (credit.evaluate._value: cosines, answer counts, the
readout's five numbers) and differ only in the references:
    counted            the answer references of all answered other tries (reproduces score_<set>.values.npz);
    answer, same peers the answer references of only those other tries that also have a state at position t;
    peer states        those same tries' cue states at position t (standardized as points), centred on their mean;
    shuffled           the peer-states read with every peer given the answer and grade of the next peer (in try
                       order, cyclically): a wrong assignment that stays the same while the set of peers does, so
                       the control keeps its consistency over time (Codex's review, 2026-11-26; the first version
                       drew a new permutation at every point).
The last three use identical peers, answer counts and grades, so they differ only in which state stands for a peer;
a point needs at least two such peers. The readout's cosine coefficients are multiplied by each SCALES value (the
size of a cosine differs between reference kinds); every scale is reported. Both the adapter-on ("trained") and the
adapter-off ("frozen") states are read. Ranks: yardstick.py, spans that end before the answer, all reads on the same
points. Earlier tests of same-position peers used frozen ordinary states (STATE.md, 11-12 November) or compared two
prefixes with answer references (25-26 November); this reads same-position peers on trained cue states.

Dimensions: N points, A references, D features, S spans.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit import evaluate
from credit.data import A_ROOT, score_points
from yardstick import per_problem, summary

SCALES = (0.5, 1., 2., 4.)
READS = ('answer, same peers', 'peer states', 'shuffled')


def load_states(folder, which):
    shards = [np.load(path, allow_pickle=True) for _, path in evaluate._shards(folder, which)]
    keys = ('keys', 'ts', 'on', 'off', 'akeys_p', 'akeys_g', 'aon', 'aoff')
    return {key: np.concatenate([z[key] for z in shards]) for key in keys}


def problem_values(rows, context, which):
    """{(mode, read, scale): [(row, value), ...]} for the points (rows) of one problem."""
    points_ND, anchors_AD, q, unm, t_N, tries_N, state_row, anchor_of, cat_of, grade_of = context
    out = {}
    usable = [r for r in rows if state_row[r] >= 0]
    answered = sorted(g for g in anchor_of if cat_of.get(g, -1) >= 0)
    for row in usable:
        i, t = int(tries_N[row]), t_N[row]
        near = [p for p in usable if int(tries_N[p]) != i and cat_of.get(int(tries_N[p]), -1) >= 0
                and (t_N[p] == t if which == 'comp' else abs(t_N[p] - t) <= 128)]
        peers = evaluate._nearest(near, tries_N, t_N, row) if which == 'old' else near
        others = [g for g in answered if g != i]
        if not peers or not others:
            continue
        peers = sorted(peers, key=lambda p: int(tries_N[p]))
        peer_tries = [int(tries_N[p]) for p in peers]
        cats_P = np.array([cat_of[g] for g in peer_tries])
        grades_P = np.array([grade_of[g] for g in peer_tries])
        for mode in ('trained', 'frozen'):
            peer_PD = points_ND[mode][[state_row[p] for p in peers]]
            x_D = points_ND[mode][state_row[row]] - peer_PD.mean(0)
            all_AD = anchors_AD[mode][[anchor_of[g] for g in others]]
            cats_A, grades_A = np.array([cat_of[g] for g in others]), np.array([grade_of[g] for g in others])
            counted = evaluate._value(all_AD - all_AD.mean(0), x_D, cats_A, grades_A, t, q[mode], unm)
            out.setdefault((mode, 'counted', 1.), []).append((row, counted))
            if len(peers) < 2:
                continue
            same_PD = anchors_AD[mode][[anchor_of[g] for g in peer_tries]]
            references = {'answer, same peers': (same_PD - same_PD.mean(0), cats_P, grades_P),
                          'peer states': (peer_PD - peer_PD.mean(0), cats_P, grades_P),
                          'shuffled': (peer_PD - peer_PD.mean(0), np.roll(cats_P, 1), np.roll(grades_P, 1))}
            for scale in SCALES:
                scaled_Q = q[mode] * np.r_[scale, scale, np.ones(len(q[mode]) - 2)]
                for read, (centred_PD, cats, grades) in references.items():
                    value = evaluate._value(centred_PD, x_D, cats, grades, t, scaled_Q, unm)
                    out.setdefault((mode, read, scale), []).append((row, value))
    return out


def main():
    out_json, which, checkpoint, folder = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
    states, (points, meta) = load_states(folder, which), score_points(which)
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    q = {'trained': torch.load(checkpoint, weights_only=False, map_location='cpu')['readout'].double().numpy(),
         'frozen': np.asarray(readout0['params'], float)}
    stats = {key: np.asarray(readout0[key], np.float32) for key in ('xmu', 'xsd', 'amu', 'asd')}
    points_ND = {mode: (states[key].astype(np.float32) - stats['xmu']) / stats['xsd']
                 for mode, key in (('trained', 'on'), ('frozen', 'off'))}
    anchors_AD = {mode: (states[key].astype(np.float32) - stats['amu']) / stats['asd']
                  for mode, key in (('trained', 'aon'), ('frozen', 'aoff'))}
    t_N, tries_N, prob_N = points.t.values.astype(int), points.g.values.astype(int), points.prompt_id.values
    keys_N = points.trace_id.values.astype(str)
    where = {(str(k), int(t)): row for row, (k, t) in enumerate(zip(states['keys'], states['ts']))}
    state_row = np.array([where.get((k, int(t)), -1) for k, t in zip(keys_N, t_N)])
    values = {}
    for problem, rows in pd.Series(np.arange(len(points))).groupby(prob_N):
        of_problem = meta[meta.prompt_id == problem]
        anchor_rows = np.flatnonzero(states['akeys_p'] == problem)
        anchor_of = {int(states['akeys_g'][row]): int(row) for row in anchor_rows}
        cat_of = {int(g): int(c) for g, c in zip(of_problem.g, of_problem.cat)}
        grade_of = {int(g): float(y) for g, y in zip(of_problem.g, of_problem.y1)}
        context = (points_ND, anchors_AD, q, float(readout0['unm_grade']), t_N, tries_N, state_row, anchor_of, cat_of, grade_of)
        for key, pairs in problem_values(rows.values, context, which).items():
            values.setdefault(key, np.full(len(points), np.nan))
            index, value = zip(*pairs)
            values[key][list(index)] = value

    with np.load(folder / f'score_{which}.values.npz', allow_pickle=True) as z:
        gap = {mode: float(np.nanmax(np.abs(values[mode, 'counted', 1.] - z[key])))
               for mode, key in (('trained', 'on'), ('frozen', 'off'))}
    print('largest difference of the counted read from the saved values:', gap, flush=True)

    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    table, y_N = {}, points.v.values
    for _, label, a_S, b_S, bins in evaluate._span_groups(points, finite_N, which):
        before_S = np.any([mask_S for cell, mask_S in bins if cell.startswith('before')], 0)
        for cell, mask_S in [*bins, ('before the answer, all distances', before_S)]:
            if not cell.startswith('before'):
                continue
            sa_S, sb_S = a_S[mask_S], b_S[mask_S]
            for (mode, read, scale), v_N in values.items():
                change = (v_N[sb_S] - v_N[sa_S], y_N[sb_S] - y_N[sa_S])
                for level, tries in (('problem rank', None), ('within-try rank', keys_N[sa_S])):
                    result = summary(per_problem(*change, prob_N[sa_S], tries), probs_P, draws_RP)
                    table[f'{label} | {cell} | {level} | {mode} | {read} | scale {scale}'] = [result['rank'], result['ci95'], result['spans']]
    Path(out_json).write_text(json.dumps({'set': which, 'checkpoint': checkpoint, 'check': gap,
                                          'points with two or more peers': int(finite_N.sum()), 'ranks': table}, indent=1))
    for key, (rank, ci, spans) in table.items():
        if 'all distances' in key:
            print(f'{key} | {rank} {ci} | {spans} spans')


if __name__ == '__main__':
    main()
