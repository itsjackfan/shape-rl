"""Old-set forecast and credit, split by whether another try of the problem ends on the same answer. (CPU)

Usage: PYTHONPATH=<repo>/src python coverage_credit.py OUT_JSON [--own-reference] [--cosine-scales=2,4] NAME=STATES_FOLDER,CHECKPOINT_PT ...

STATES_FOLDER holds states_old_*.npz of credit.evaluate extract for CHECKPOINT_PT; "NAME=STATES_FOLDER,off" reads the
folder's adapter-off states with the readout fitted on frozen states (readout0). A try is
    shared     when another answered try of its problem ends on the same answer: the forecast can name its answer;
               "majority answer" when no other answer has more of the other tries, "minority answer" otherwise;
    unique     when no other try does: the forecast's only right slot is the single unseen slot, whose value is one
               shared grade estimate;
    no answer  when the try gives none.
For every point the script rebuilds the forecast of credit.evaluate._values (adapter-on states, the checkpoint's
readout, and the coverage handle where the checkpoint has one) and checks its value against the saved
score_old.values.npz. Two tables:
  1. FORECAST, points before the first answer, by kind of try and distance to the answer, problems weighted equally:
     the cross-entropy of the try's target (own answer if shared, unseen slot if unique), the probability on the
     unseen slot, the predicted value and the measured value (share of 8 continuations graded right). For shared
     tries also, with the unseen slot removed so that its level plays no part: "peer loss", the cross-entropy of the
     own answer among the other tries' answers; "top-1", how often the own answer has the highest logit; and
     "top-1 by counts", the same from the answer counts alone (ties split evenly). On minority-answer tries the
     counts are always wrong, so top-1 there is what the state's geometry adds. "top-1 by cosine": how often the own
     answer has the highest mean cosine, with no counts at all, beside "chance" (one over the number of answers).
  2. CREDIT, yardstick.py ranks over the spans of each kind of try separately (problem rank among those spans;
     within-try rank), in every distance cell, for the counted value and for the value with the unseen slot removed
     (probability renormalized over the other tries' answers). Every read is ranked on the points that all reads value.
     The reference row ranks the changes measured by one half of the continuations against the other half's.
     With --cosine-scales every read is also valued with its two cosine coefficients multiplied by each scale (the
     count and position terms and the unseen logit unchanged): how much more the geometry could carry at inference.
     With --own-reference every read is also valued with the try's OWN answer-end state among the references (names
     end in "own reference"): a finished try's ending is known when credit is assigned, so the forecast can then name
     a unique answer (credit from hindsight, not a value function: it reads the future; the softmax still keeps mass
     on other answers, so the value need not end on the own grade; "ending" is the prefix just before the first
     boxed answer). The own reference also changes the bank's centre and counts, and it shares its prefix with every point of the try, so
     part of any rise is plain closeness to the end; the row with cosine scale 0 shows what counts and position give.
Purpose: Codex found (2026-11-26) that the extension's held-out forecast improved on shared answers and worsened on
unique ones; this traces that split to measured credit on the same problems and endpoints.

Dimensions: N points, A references, C answer categories, D features, S spans.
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
from peer_reference_read import load_states
from yardstick import cell_report

KINDS = ('shared', 'shared, majority answer', 'shared, minority answer', 'unique', 'no answer')
FIELDS = ('value', 'value without the unseen slot', 'unseen probability', 'target loss', 'peer loss', 'top-1',
          'top-1 by counts', 'top-1 by cosine', 'chance')


def forecast(centered_AD, x_D, categories_A, grades_A, t, q_Q, unm, own, handle=None, absolute=None):
    """credit.evaluate._value with its parts, in the order of FIELDS. handle: a checkpoint's handle or None: the
    unseen slot then also reads the cosine of the centred cue state with one learned direction, or (kind 'match')
    the mismatch of the uncentred state with the best matching answer; absolute = (standardized point state,
    standardized references of the same tries as centered_AD), needed for the match handle only."""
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
    # one grade for every named answer: return it exactly, so that rounding cannot pass for a change (Codex, 2026-11-26)
    named_value = float(grade_C[0]) if np.ptp(grade_C) == 0 else peers / probability_C[:-1].sum()
    named = [np.nan] * 5
    if own in cands:
        tied_C = count_C == count_C.max()
        named = [float(-np.log(probability_C[target] / probability_C[:-1].sum())),
                 float(np.argmax(logits_C[:-1]) == target), float(tied_C[target]) / tied_C.sum(),
                 float(np.argmax(scores_C) == target), 1 / len(cands)]
    return (peers + probability_C[-1] * unm, named_value, float(probability_C[-1]), loss, *named)


def centred_points(points, meta, states, mode, readout0, own=False, peer_ok_N=None):
    """Mirrors credit.evaluate._values. For every point that the counted read values, yield:
    its index, its centred cue state, the centred references of the other answered tries, their categories,
    their grades, the try's own category, and (standardized point state, the same references before centring). peer_ok_N: a mask over points; only these may centre another try's
    point (None = every point, as in credit.evaluate._values). The mask is applied before the nearest point of each
    peer is chosen, so a peer can be replaced by another of its points, and a point with no peer left is not valued."""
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
    """{field: value per point (NaN where the counted read has none)} for one read."""
    out, t_N, unm = {field: np.full(len(points), np.nan) for field in FIELDS}, points.t.values, float(readout0['unm_grade'])
    rows = centred_points(points, meta, states, mode, readout0, own_reference, peer_ok_N)
    for row, x_D, centred_AD, categories_A, grades_A, own, absolute in rows:
        parts = forecast(centred_AD, x_D, categories_A, grades_A, int(t_N[row]), q_Q, unm, own, handle, absolute)
        for field, value in zip(FIELDS, parts):
            out[field][row] = value
    return out


def open_read(source, readout0):
    """(states, 'on' or 'off', readout coefficients, coverage handle) of a "STATES_FOLDER,CHECKPOINT_PT" or
    "STATES_FOLDER,off" specification."""
    folder, checkpoint = source.split(',')
    states = load_states(Path(folder), 'old')
    if checkpoint == 'off':
        return states, 'off', np.asarray(readout0['params'], float), None
    saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
    return states, 'on', saved['readout'].double().numpy(), saved.get('handle')


def kinds_of_tries(points, meta, states):
    """{kind: mask over points} by the answers of the other answered tries that have a reference state."""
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
    """{kind | gap: equal-problem means of the fields and of the measured value} over points before the answer."""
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
    """{kind | cell: yardstick.cell_report} over the spans of each kind of try; values: read name -> value per point."""
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    prob_N, keys_N, y_N = points.prompt_id.values, points.trace_id.values.astype(str), points.v.values
    probs_P = np.unique(prob_N)
    draws_RP, out = evaluate._bootstrap(probs_P), {}
    grades_NC = np.stack(points.v_out.values) == 1  # the yardstick's reference: one half of the continuations against the other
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
