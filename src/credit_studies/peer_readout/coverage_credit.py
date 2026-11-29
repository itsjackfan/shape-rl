"""Compare answer forecasts and span credit on the old set (development problems).
A try is a sampled response. A shared answer occurs among its referenced peers (other tries of the problem).
A unique answer can receive probability only through the unseen slot in a peer-only forecast.

The forecast table uses points strictly before the first answer, in three token-distance bands, with equal weight
per problem. Target loss is minus the log probability of the try's answer, or of the unseen slot for a unique answer.
An unanswered try has no target loss. For shared answers, peer loss conditions on the named answers alone.
Top-1 selects the highest named logit. Top-1 by cosine uses the highest mean cosine. Both choose the first sorted
category in a tie. Top-1 by counts splits tied maxima equally. Chance is one over the number of named answers.

The credit table ranks endpoint value differences against changes in the fraction of correct continuations.
It gives problem and within-try ranks by answer group and pre-answer distance on endpoints shared by all reads.
The row without the unseen slot renormalizes the named probabilities before averaging their grades.

Usage: python -m credit_studies.peer_readout.coverage_credit OUT_JSON [OPTIONS] ENTRY ...
ENTRY is NAME=STATES_FOLDER,CHECKPOINT_PT or NAME=STATES_FOLDER,off for adapter off. The folder supplies the
states_old_*.npz shards and score_old.values.npz for the check against saved values. OUT_JSON holds point shares,
forecasts and credit. --own-reference adds the try's cue state just before its first boxed answer to the bank.
This hindsight read can name a unique answer and changes the reference mean and counts. The ending shares the prefix.
--cosine-scales=2,4 multiplies both named-answer cosine coefficients, keeping the count and unseen terms fixed.
Either option may stand alone. When using both, put --own-reference first.

Dimensions: N points, A references, C categories or continuations, D features, S spans, Q coefficients,
P problems, R resamples.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit import evaluate
from credit.data import A_ROOT, score_points
from credit.estimator import Readout
from credit_studies.peer_readout.peer_reference_read import load_states
from credit_studies.yardstick import cell_report

KINDS = ('shared', 'shared, majority answer', 'shared, minority answer', 'unique', 'no answer')
FIELDS = ('value', 'value without the unseen slot', 'unseen probability', 'target loss', 'peer loss', 'top-1',
          'top-1 by counts', 'top-1 by cosine', 'chance')


def forecast(centered_AD, x_D, categories_A, grades_A, t, q_Q, unm, own, handle=None, absolute=None):
    """Return FIELDS in order. Value is the sum of category probabilities times mean grades, including the unseen grade.
    The unseen logit can also use a learned direction or the mismatch between uncentred states.
    """
    cosine_A = (centered_AD @ x_D) / (np.linalg.norm(centered_AD, axis=1) * np.linalg.norm(x_D) + 1e-9)
    cands = sorted(set(categories_A))
    scores_C = np.array([cosine_A[categories_A == c].mean() for c in cands])
    count_C = np.array([(categories_A == c).sum() for c in cands], float)
    grade_C = np.array([grades_A[categories_A == c].mean() for c in cands])
    unseen = None
    if handle is not None and handle.get('kind') == 'match':
        unseen = (np.asarray(handle['unseen']), evaluate._mismatch(*absolute, categories_A, cands, handle))
    elif handle is not None:
        direction_D = np.asarray(handle['direction'], np.float32)
        unseen = (np.asarray(handle['unseen']), float(x_D @ direction_D / (np.linalg.norm(x_D) * np.linalg.norm(direction_D) + 1e-9)))
    logits_C = Readout.numpy_logits(q_Q, scores_C, count_C, np.log1p(t / 256), unseen)
    probability_C = np.exp(logits_C - logits_C.max())
    probability_C /= probability_C.sum()
    target = cands.index(own) if own in cands else len(cands)
    loss = float(-np.log(probability_C[target])) if own >= 0 else np.nan
    peers = float(probability_C[:-1] @ grade_C)
    # When all named answers have the same grade, return it exactly to preserve ties in value changes.
    named_value = float(grade_C[0]) if np.ptp(grade_C) == 0 else peers / probability_C[:-1].sum()
    named = [np.nan] * 5
    if own in cands:
        tied_C = count_C == count_C.max()
        named = [float(-np.log(probability_C[target] / probability_C[:-1].sum())),
                 float(np.argmax(logits_C[:-1]) == target), float(tied_C[target]) / tied_C.sum(),
                 float(np.argmax(scores_C) == target), 1 / len(cands)]
    return (peers + probability_C[-1] * unm, named_value, float(probability_C[-1]), loss, *named)


def centred_points(points, meta, states, mode, readout0, own=False, peer_ok_N=None):
    """Yield row, centred query, centred references, their categories, their grades, own category and uncentred states.
    The last pair holds the standardized query and the same references before centring for the mismatch readout.
    Choose each answered peer's nearest allowed point within 128 tokens after applying peer_ok_N. Skip a query
    without a centring peer or an answer reference. Adding the own reference changes only the reference bank.
    """
    point_key, anchor_key = ('on', 'aon') if mode == 'on' else ('off', 'aoff')
    points_ND = (states[point_key].astype(np.float32) - np.asarray(readout0['xmu'], np.float32)) / np.asarray(readout0['xsd'], np.float32)
    anchors_AD = (states[anchor_key].astype(np.float32) - np.asarray(readout0['amu'], np.float32)) / np.asarray(readout0['asd'], np.float32)
    where = {(str(k), int(t)): row for row, (k, t) in enumerate(zip(states['keys'], states['ts']))}
    t_N, tries_N, prob_N = points.t.values.astype(int), points.g.values.astype(int), points.prompt_id.values
    rows_N = np.array([where.get((str(k), int(t)), -1) for k, t in zip(points.trace_id.values, t_N)])
    anchor_of = {(p, int(g)): row for row, (p, g) in enumerate(zip(states['akeys_p'], states['akeys_g']))}
    cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
    grade_of = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
    for problem, index in pd.Series(np.arange(len(points))).groupby(prob_N):
        index_N = index.values
        answered = [g for g in sorted(g for (p, g) in anchor_of if p == problem) if cat_of.get((problem, g), -1) >= 0]
        if len(answered) < 2:
            continue
        for row in index_N[rows_N[index_N] >= 0]:
            i = int(tries_N[row])
            near = [p for p in index_N if int(tries_N[p]) != i and cat_of.get((problem, int(tries_N[p])), -1) >= 0
                    and rows_N[p] >= 0 and abs(t_N[p] - t_N[row]) <= 128 and (peer_ok_N is None or peer_ok_N[p])]
            peers, others = evaluate._nearest(near, tries_N, t_N, row), [g for g in answered if own or g != i]
            if not peers or not others:
                continue
            x_D = points_ND[rows_N[row]] - points_ND[rows_N[peers]].mean(0)
            references_AD = anchors_AD[[anchor_of[(problem, g)] for g in others]]
            yield (row, x_D, references_AD - references_AD.mean(0), np.array([cat_of[(problem, g)] for g in others]),
                   np.array([grade_of[(problem, g)] for g in others]), cat_of.get((problem, i), -1),
                   (points_ND[rows_N[row]], references_AD))


def point_forecasts(points, meta, states, mode, q_Q, readout0, handle=None, own_reference=False, peer_ok_N=None):
    """Return one point-aligned array per forecast statistic, with NaN where the statistic is undefined."""
    out, t_N, unm = {field: np.full(len(points), np.nan) for field in FIELDS}, points.t.values, float(readout0['unm_grade'])
    rows = centred_points(points, meta, states, mode, readout0, own_reference, peer_ok_N)
    for row, x_D, centred_AD, categories_A, grades_A, own, absolute in rows:
        parts = forecast(centred_AD, x_D, categories_A, grades_A, int(t_N[row]), q_Q, unm, own, handle, absolute)
        for field, value in zip(FIELDS, parts):
            out[field][row] = value
    return out


def open_read(source, readout0):
    """Load development states and logit coefficients for the checkpoint, or for the frozen model when given 'off'."""
    folder, checkpoint = source.split(',')
    states = load_states(Path(folder), 'old')
    if checkpoint == 'off':
        return states, 'off', np.asarray(readout0['params'], float), None
    saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
    return states, 'on', saved['readout'].double().numpy(), saved.get('handle')


def kinds_of_tries(points, meta, states):
    """Group points by answer overlap with referenced peers. A tie for the highest peer count counts as a majority."""
    referenced = {(p, int(g)) for p, g in zip(states['akeys_p'], states['akeys_g'])}
    cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
    cat_of = {key: c for key, c in cat_of.items() if key in referenced}
    by_problem = {}
    for (p, g), c in cat_of.items():
        if c >= 0:
            by_problem.setdefault(p, []).append((g, c))
    kinds = []
    for p, g in zip(points.prompt_id.values, points.g.values.astype(int)):
        own = cat_of.get((p, g), -1)
        others = pd.Series([c for other, c in by_problem.get(p, []) if other != g]).value_counts()
        if own < 0:
            kinds.append('no answer')
        elif own not in others.index:
            kinds.append('unique')
        else:
            kinds.append('shared, majority answer' if others[own] == others.max() else 'shared, minority answer')
    kinds_N = np.array(kinds)
    return {kind: np.char.startswith(kinds_N, kind) for kind in KINDS}


def forecast_table(points, kinds, fields):
    """Average points within each problem, then weight problems equally by answer group and distance to the answer."""
    gap_N = points['first'].values - points.t.values
    edges = {'<=256': (0, 256), '257-1,024': (256, 1024), '>1,024': (1024, np.inf)}
    prob_N, finite_N, out = points.prompt_id.values, np.isfinite(fields['value']), {}
    columns = {**fields, 'measured value': points.v.values}
    for kind in KINDS:
        for gap, (low, high) in edges.items():
            mask_N = finite_N & kinds[kind] & (gap_N > low) & (gap_N <= high)
            problems = np.unique(prob_N[mask_N])
            row = {'points': int(mask_N.sum()), 'problems': len(problems)}
            if len(problems):
                for name, v_N in columns.items():
                    per_problem = [np.nanmean(v_N[mask_N & (prob_N == p)]) for p in problems]
                    row[name] = round(float(np.mean(per_problem)), 4)
            out[f'{kind} | {gap}'] = row
    return out


def credit_table(points, kinds, values, baselines):
    """Rank changes between scored positions against measured changes using points shared by every prediction.
    Rank the two halves of the sampled continuations against each other as a reference.
    """
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    prob_N, keys_N, y_N = points.prompt_id.values, points.trace_id.values.astype(str), points.v.values
    probs_P = np.unique(prob_N)
    draws_RP, out = evaluate._bootstrap(probs_P), {}
    grades_NC = np.stack(points.v_out.values) == 1
    half = grades_NC.shape[1] // 2
    first_N, second_N = grades_NC[:, :half].mean(1), grades_NC[:, half:].mean(1)
    for _, _, a_S, b_S, bins in evaluate._span_groups(points, finite_N, 'old'):
        before_S = np.any([mask_S for cell, mask_S in bins if cell.startswith('before')], 0)
        cells = [(cell, mask_S) for cell, mask_S in bins if cell.startswith('before')]
        for cell, mask_S in [('before the answer, all distances', before_S), *cells]:
            for kind, kind_N in [('all tries', np.ones(len(points), bool)), *kinds.items()]:
                keep_S = mask_S & kind_N[a_S]
                sa_S, sb_S = a_S[keep_S], b_S[keep_S]
                reads = {name: (v_N[sb_S] - v_N[sa_S], y_N[sb_S] - y_N[sa_S]) for name, v_N in values.items()}
                reads['reference: continuation halves'] = (first_N[sb_S] - first_N[sa_S], second_N[sb_S] - second_N[sa_S])
                report = cell_report(reads, baselines, prob_N[sa_S], keys_N[sa_S], probs_P, draws_RP)
                out[f'{kind} | {cell}'] = {'spans': int(keep_S.sum()), **report}
    return out


def main():
    out_json, args = Path(sys.argv[1]), sys.argv[2:]
    scales, own_reference = [], args[0] == '--own-reference'
    args = args[own_reference:]
    if args[0].startswith('--cosine-scales='):
        scales = [float(x) for x in args.pop(0).split('=')[1].split(',')]
    specs = [arg.partition('=') for arg in args]
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    values, forecasts, kinds = {}, {}, None
    for name, _, source in specs:
        states, mode, q_Q, handle = open_read(source, readout0)
        if kinds is None:
            kinds = kinds_of_tries(points, meta, states)
        fields = point_forecasts(points, meta, states, mode, q_Q, readout0, handle)
        with np.load(Path(source.split(',')[0]) / 'score_old.values.npz', allow_pickle=True) as z:
            saved_N = z[mode].astype(float)
        same_mask = bool((np.isfinite(saved_N) == np.isfinite(fields['value'])).all())
        gap = float(np.nanmax(np.abs(saved_N - fields['value'])))
        assert same_mask and gap < 1e-6, f'{name}: the rebuilt values differ from the saved read ({same_mask}, {gap})'
        print(f'{name}: same valued points as the saved read: {same_mask}; largest value difference {gap:.2e}', flush=True)
        forecasts[name] = {'check': {'same valued points': same_mask, 'largest value difference': gap},
                           'forecast': forecast_table(points, kinds, fields)}
        values[name] = fields['value']
        values[f'{name}, no unseen slot'] = fields['value without the unseen slot']
        for scale in scales:
            scaled_Q = q_Q * np.r_[scale, scale, np.ones(len(q_Q) - 2)]
            scaled = point_forecasts(points, meta, states, mode, scaled_Q, readout0, handle)
            values[f'{name}, cosine scale {scale:g}'] = scaled['value']
            values[f'{name}, cosine scale {scale:g}, no unseen slot'] = scaled['value without the unseen slot']
        for scale in [1., *scales] if own_reference else []:
            scaled_Q = q_Q * np.r_[scale, scale, np.ones(len(q_Q) - 2)]
            hindsight = point_forecasts(points, meta, states, mode, scaled_Q, readout0, handle, own_reference=True)
            values[f'{name}, cosine scale {scale:g}, own reference'] = hindsight['value']

    credit = credit_table(points, kinds, values, [specs[0][0]])
    share = {kind: round(float(mask_N.mean()), 3) for kind, mask_N in kinds.items()}
    Path(out_json).write_text(json.dumps({'share of points by kind of try': share, 'reads': forecasts, 'credit': credit}, indent=1))

    print(f'\nshare of points by kind of try: {share}; tables in {out_json}')

if __name__ == '__main__':
    main()
