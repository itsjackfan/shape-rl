"""Does absolute distance to a peer answer cluster reveal absence and place step credit? (CPU; old set)

Usage: PYTHONPATH=<repo>/src python bank_absence_credit.py OUT_DIR STATES_FOLDER,CHECKPOINT_PT
           [--centre-from=STATES_FOLDER,CHECKPOINT_PT] [--relative-to-peers] [NAME=VALUES_NPZ[:KEY] ...]

Use the checkpoint's training-set standardization, then subtract the mean state of the problems
of the other folds (points and references separately): a trained adapter moves every cue state by
one large common vector, and without this step all uncentred cosine distances are near zero
(extension at 1,800: 0.0001 within an answer, 0.0003 between answers, 0.0075 point to reference).
The bank's own mean is not subtracted, so the common direction of the answer references stays.
For each answer, divide the query's mean cosine distance to its references by the mean distance
between distinct references of that answer. Add one pair at the typical within-answer distance of
the other folds to the spread estimate; a singleton then uses that distance. Take the smallest
ratio across answers.

With --centre-from the subtracted mean states come from ANOTHER read of the same problems (an
earlier checkpoint of the run): does a centre that lags the adapter still work? With
--relative-to-peers the ratio of a point is taken minus the mean ratio of the other answered
tries' nearest points (within 128 tokens, before their own answer; each against its own bank):
the ratio shrinks toward the end for every try, and this removes that common course.

Fit a logistic correction to the reader's absence odds on endpoints of answered tries before
their answer (t < first), with the ordinary leave-one-try-out bank. Answer identity supplies the
label. Each fold holds out whole problems and keeps the pool's near-duplicate groups together;
the centres and the typical distance of a fold come from its training problems only and are
applied to its training and its held-out rows alike. Use that same fit for two tests: matched prefixes against one bank with both queries removed (the matching
rule of fixed_bank_test.py), and value changes with the ordinary bank. The credit read uses
only peers before their first answer (t < first) for centring, as does the fitted two-query read.
The historical pair row reproduces fixed_bank_test.py on all its original matches. Both
queries always share the centre and the position in the readout.

Controls: exchange the feature within matched pairs, or permute it within problem and 256-token
position band for credit (a within-band permutation: it can return a value of the same try). Separately fit a deliberately informative feature: the signed true
absence label, gradually revealed toward the answer, plus fixed noise per try. Only this
hindsight control sees the query's label and remaining length. Its time course is imposed.
Unanswered tries use the native probability in that control. Grades enter only the value and
evaluation. Corrections preserve the conditional distribution over named answers.

Writes score_old.values.npz (on = corrected, plus native, historical, shuffled and planted),
and report.json with the fit folds, paired discrimination and credit by try kind. Credit rows
use the same endpoints. The outcome-aware sum uses weight one. yardstick.py and
outcome_aware_credit.py take these values directly.

Dimensions: N points, A bank references, C answer categories, D hidden features, S spans.
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

from coverage_credit import kinds_of_tries, open_read, point_forecasts
from credit import evaluate
from credit.data import A_ROOT, score_points
from fixed_bank_test import BINS, scores, summary, unseen, won
from own_ending_floor import own_and_peer_grades
from yardstick import cell_report, saved_values


def unit(x_ND):
    return x_ND / np.maximum(np.linalg.norm(x_ND, axis=1, keepdims=True), 1e-9)


def bank_distance(query_ND, refs_AD, cats_A, typical):
    """The nearest cluster in units of its spread; `typical` is the prior within-answer distance."""
    anchors_AD = unit(refs_AD)
    centres, spreads = [], []
    for cat in np.unique(cats_A):
        cluster_AD = anchors_AD[cats_A == cat]
        n = len(cluster_AD)
        gram_AA = cluster_AD @ cluster_AD.T
        distances = 1 - gram_AA[np.triu_indices(n, k=1)]
        spreads.append((typical + distances.sum()) / (1 + distances.size))
        centres.append(cluster_AD.mean(0))
    return ((1 - unit(query_ND) @ np.stack(centres).T) / spreads).min(axis=1)


def matched_rows(rows_i, rows_j, peers, t_N, gap_N):
    """Same partner, distance bins, availability and tie order as fixed_bank_test.pair_outcomes."""
    bins_N = np.searchsorted([256, 1024], gap_N)
    for i in rows_i[gap_N[rows_i] > 0]:
        distance = np.abs(t_N[rows_j] - t_N[i])
        match = (distance <= 128) & (gap_N[rows_j] > 0) & (bins_N[rows_j] == bins_N[i])
        near = peers[np.abs(t_N[peers] - t_N[i]) <= 128]
        if match.any() and near.size:
            yield i, rows_j[match][distance[match].argmin()], near, BINS[bins_N[i]]


def pair_prior(query_ND, centre_D, centred_AD, cats_A, counts_C, t, q_Q):
    return [unseen(scores(x_D - centre_D, centred_AD, cats_A)[0], counts_C, t, q_Q) for x_D in query_ND]


def coverage_pairs(rows, refs, x_ND, anchors_AD, own, points, q_Q):
    """own: (recentred points, recentred references, typical within-answer distance) of this problem's fold."""
    t_N, tries_N = points.t.to_numpy(), points.g.to_numpy()
    gap_N = points['first'].to_numpy() - t_N
    rows_of = {g: rows[tries_N[rows] == g] for g in refs.index}
    for i, j in combinations(sorted(refs.index), 2):
        bank = refs.drop([i, j])
        cats_A = bank.cat.to_numpy()
        outside = ~np.isin(refs.loc[[i, j], 'cat'], cats_A)
        if len(bank) < 2 or outside.sum() != 1:
            continue
        ref_AD = anchors_AD[bank.anchor]
        centred_AD = ref_AD - ref_AD.mean(0)
        counts_C = np.unique(cats_A, return_counts=True)[1]
        peers = rows[np.isin(tries_N[rows], bank.index)]
        matches = matched_rows(rows_of[i], rows_of[j], peers, t_N, gap_N)
        for a, b, near, cell in matches:
            query_ND = x_ND[[a, b]]
            priors = []
            for candidates in (near, near[gap_N[near] > 0]):
                present = evaluate._nearest(candidates, tries_N, t_N, a)
                prior = pair_prior(query_ND, x_ND[present].mean(0), centred_AD, cats_A,
                                   counts_C, t_N[a], q_Q) if present else [np.nan, np.nan]
                priors.append(prior)
            distance = bank_distance(own[0][[a, b]], own[1][bank.anchor], cats_A, own[2])
            for k, row in enumerate((a, b)):
                yield row, cell, priors[0][k], priors[1][k], distance[k], float(outside[k])


def recentred(x_ND, anchors_AD, centre_x_ND, centre_a_AD, has_state_N, fold_N, fold_A, cats_of):
    """{fold: (points, references, typical within-answer reference distance)} with the mean of the centre states
    of the OTHER folds' problems subtracted (the centre states are the read's own, or a lagging read's).
    cats_of: {problem: (reference rows, their answer categories)}."""
    out = {}
    for fold in np.unique(fold_N):
        other_A = fold_A != fold
        own_x_ND = x_ND - centre_x_ND[has_state_N & (fold_N != fold)].mean(0)
        own_a_AD = anchors_AD - centre_a_AD[other_A].mean(0)
        within = []
        for rows_A, cats_A in cats_of.values():
            if other_A[rows_A[0]]:
                unit_AD = unit(own_a_AD[rows_A])
                same = np.triu(cats_A[:, None] == cats_A[None, :], k=1)
                within.extend(1 - (unit_AD @ unit_AD.T)[same])
        out[fold] = (own_x_ND, own_a_AD, float(np.median(within)))
    return out


def standardized(points, states, mode, readout0):
    """(point states in the order of the points, has a state, reference states, their problems and tries)."""
    def standard(key, prefix):
        return ((states[key].astype(np.float32) - np.asarray(readout0[prefix + 'mu'], np.float32))
                / np.asarray(readout0[prefix + 'sd'], np.float32))

    index = pd.MultiIndex.from_arrays([states['keys'].astype(str), states['ts']])
    row_N = index.get_indexer(zip(points.trace_id.astype(str), points.t))
    return standard(mode, 'x')[row_N], row_N >= 0, standard('a' + mode, 'a'), states['akeys_p'], states['akeys_g']


def peer_mean(feature_N, frame, tries_N, t_N, gap_N):
    """Per point of one problem: the mean feature of the other answered tries' nearest points before their answer."""
    rows = frame.index.to_numpy()
    usable = rows[np.isfinite(feature_N[rows]) & (gap_N[rows] > 0)]
    out = np.full(len(rows), np.nan)
    for k, row in enumerate(rows):
        near = usable[(tries_N[usable] != tries_N[row]) & (np.abs(t_N[usable] - t_N[row]) <= 128)]
        peers = evaluate._nearest(near, tries_N, t_N, row)
        if peers:
            out[k] = feature_N[peers].mean()
    return out


def geometry(points, meta, read, readout0, q_Q, folds, lagging=None, relative=False):
    """(feature of every point under every fold's centres [fold, point], the matched pairs of the fixed-bank test).
    read, lagging: (states, mode) of the read and, optionally, of the read whose mean states are subtracted."""
    x_ND, has_state_N, anchors_AD, problems_A, tries_A = standardized(points, *read, readout0)
    centre_x_ND, centre_a_AD = x_ND, anchors_AD
    if lagging is not None:
        centre_x_ND, lag_state_N, lag_AD, lag_problems_A, lag_tries_A = standardized(points, *lagging, readout0)
        assert (lag_state_N == has_state_N).all(), 'the lagging read covers other points'
        lag_row = {key: row for row, key in enumerate(zip(lag_problems_A, lag_tries_A))}
        centre_a_AD = lag_AD[[lag_row[key] for key in zip(problems_A, tries_A)]]
    roster = pd.DataFrame(dict(prompt_id=problems_A, g=tries_A, anchor=np.arange(len(anchors_AD))))
    roster = roster.merge(meta[['prompt_id', 'g', 'cat']], on=['prompt_id', 'g']).query('cat >= 0')
    rosters = {p: frame.set_index('g') for p, frame in roster.groupby('prompt_id')}

    cats_of = {p: (frame.anchor.to_numpy(), frame.cat.to_numpy()) for p, frame in rosters.items()}
    fold_N = folds.reindex(points.prompt_id).to_numpy()
    by_fold = recentred(x_ND, anchors_AD, centre_x_ND, centre_a_AD, has_state_N, fold_N,
                        folds.reindex(problems_A).to_numpy(), cats_of)
    t_N, tries_N = points.t.to_numpy(), points.g.to_numpy()
    gap_N = points['first'].to_numpy() - t_N

    feature_KN = np.full((len(by_fold), len(points)), np.nan)
    pairs = []
    for problem, frame in points[has_state_N].groupby('prompt_id'):
        refs = rosters.get(problem)
        if refs is None or len(refs) < 2:
            continue
        for fold, (own_x_ND, own_a_AD, typical) in by_fold.items():
            for g, own in frame.groupby('g'):
                bank = refs.drop(g, errors='ignore')
                feature_KN[fold, own.index] = bank_distance(own_x_ND[own.index], own_a_AD[bank.anchor],
                                                            bank.cat.to_numpy(), typical)
            if relative:
                feature_KN[fold, frame.index] -= peer_mean(feature_KN[fold], frame, tries_N, t_N, gap_N)
        pairs.extend(coverage_pairs(frame.index.to_numpy(), refs, x_ND, anchors_AD, by_fold[folds[problem]], points, q_Q))
    columns = ['row', 'cell', 'historical', 'native', 'distance', 'label']
    return feature_KN, pd.DataFrame(pairs, columns=columns)


def fold_assignment(problems):
    table = pd.read_parquet(A_ROOT / 'cache/pool.parquet', columns=['prompt_id', 'group']).set_index('prompt_id')
    groups = table.loc[problems, 'group']
    folds = pd.Series(index=problems, dtype=int)
    for k, (_, held) in enumerate(GroupKFold(5).split(problems, groups=groups)):
        folds.iloc[held] = k
    return folds.astype(int)


def fit_correction(feature_N, native_N, label_N):
    """Fit an intercept and one slope on standardized features, with fixed native log odds as offset."""
    mean, sd = feature_N.mean(), feature_N.std() or 1.
    z_N = (feature_N - mean) / sd
    offset_N = logit(native_N)

    def objective(coef):
        a, b = coef
        odds_N = offset_N + a + b * z_N
        loss = (np.logaddexp(0., odds_N) - label_N * odds_N).sum() + b * b / 2
        err_N = expit(odds_N) - label_N
        return loss, np.array([err_N.sum(), err_N @ z_N + b])

    result = minimize(objective, np.zeros(2), jac=True, method='L-BFGS-B')
    if not result.success:
        raise RuntimeError(result.message)
    a, b = result.x
    return a - b * mean / sd, b / sd


def controls(frame, points, noise_N, pairs, rng):
    rows_N = frame.row.to_numpy()
    gap_N = (points['first'].to_numpy() - points.t.to_numpy())[rows_N]
    strength_N = .25 + .75 * np.exp(-np.maximum(gap_N, 0) / 256)
    frame['plant'] = (2 * frame.label - 1) * strength_N + noise_N[rows_N]
    if pairs:
        features = frame.distance.to_numpy().reshape(-1, 2).copy()
        swap = rng.random(len(features)) < .5
        features[swap] = features[swap, ::-1]
        frame['permutation'] = features.ravel()
    else:
        # Keep points that have seen answer tokens out of pre-answer permutations.
        strata = [frame.problem, points.t.to_numpy()[rows_N] // 256, np.sign(gap_N)]
        frame['permutation'] = frame.groupby(strata).distance.transform(lambda s: rng.permutation(s))


def cross_fit(endpoints, pairs, train_N):
    fits = []
    for fold in sorted(endpoints.fold.unique()):
        train = endpoints[train_N & (endpoints.fold != fold)]
        for feature, names in [('distance', [('distance', 'on'), ('permutation', 'shuffled')]),
                               ('plant', [('plant', 'planted')])]:
            column = f'distance {fold}' if feature == 'distance' else feature  # this fold's centres on its training rows
            a, b = fit_correction(train[column].to_numpy(), train.native.to_numpy(), train.label.to_numpy())
            fits.append(dict(fold=int(fold), feature=feature, intercept=a, slope=b, fit_points=len(train)))
            for frame in (endpoints, pairs):
                select = frame.fold == fold
                offset = logit(frame.loc[select, 'native'])
                for source, name in names:
                    adjustment = (a + b * frame.loc[select, source]).fillna(0.)
                    frame.loc[select, name] = expit(offset + adjustment)
    return fits


def discrimination(pairs):
    """Each bank contributes one signed difference. Ties count one half. Average problems equally."""
    rows = {}
    for name in ('historical', 'native', 'distance', 'on', 'shuffled', 'planted'):
        matched = pairs if name == 'historical' else pairs[pairs.native.notna()]
        inside, outside = (matched[matched.label == label].reset_index(drop=True) for label in (0, 1))
        correct = won((outside[name] - inside[name]).to_numpy())
        cells = inside.assign(correct=correct).groupby(['cell', 'problem']).correct.agg(list)
        rows[name] = {cell: summary(block.droplevel('cell').to_dict(), np.random.default_rng(0))
                      for cell, block in cells.groupby(level='cell')}
    return rows


def credit_by_kind(points, meta, kinds, values):
    """Both ranks in every span cell; also pair the weight-one sum with the native sum and length allocation."""
    own_N, peers_N = own_and_peer_grades(points, meta)
    prob_N, keys_N, y_N = points.prompt_id.to_numpy(), points.trace_id.to_numpy(), points.v.to_numpy()
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], axis=0)
    _, _, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, 'old'))
    length_S = points.t.to_numpy()[b_S] - points.t.to_numpy()[a_S]
    with np.errstate(divide='ignore', invalid='ignore'):
        allocation_S = length_S / points['first'].to_numpy()[a_S] * (own_N[a_S] - peers_N[a_S])
    dy_S = y_N[b_S] - y_N[a_S]
    delta = {key: v_N[b_S] - v_N[a_S] for key, v_N in values.items()}
    before_S = np.logical_or.reduce([mask for cell, mask in bins if cell.startswith('before')])
    report = {}
    for cell, mask_S in [*bins, ('before the answer, all distances', before_S)]:
        for kind, kind_N in {'all tries': np.ones(len(points), bool), **kinds}.items():
            keep_S = mask_S & kind_N[a_S]
            args = (prob_N[a_S[keep_S]], keys_N[a_S[keep_S]], probs_P, draws_RP)
            changes = {k: (d[keep_S], dy_S[keep_S]) for k, d in delta.items()}
            block = {'spans': int(keep_S.sum()), 'value change': cell_report(changes, ['native', 'shuffled'], *args)}
            if cell.startswith('before'):
                allocated = {k: (allocation_S[keep_S] + v, y) for k, (v, y) in changes.items()}
                allocated['length allocation'] = (allocation_S[keep_S], dy_S[keep_S])
                block['length allocation plus change'] = cell_report(allocated, ['native', 'length allocation'], *args)
            report[f'{kind} | {cell}'] = block
    return report


def main():
    out, source = Path(sys.argv[1]), sys.argv[2]
    options = [arg for arg in sys.argv[3:] if arg.startswith('--')]
    centre_from = next((arg.split('=', 1)[1] for arg in options if arg.startswith('--centre-from=')), None)
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', map_location='cpu', weights_only=False)
    states, mode, q_Q, handle = open_read(source, readout0)
    assert handle is None, 'fixed-bank comparator requires the five-coefficient reader'
    lagging = open_read(centre_from, readout0)[:2] if centre_from else None
    kinds = kinds_of_tries(points, meta, states)
    gap_N = points['first'].to_numpy() - points.t.to_numpy()
    folds = fold_assignment(np.unique(np.r_[points.prompt_id.to_numpy(), states['akeys_p']]))
    fields = point_forecasts(points, meta, states, mode, q_Q, readout0, peer_ok_N=gap_N > 0)
    distance_KN, pairs = geometry(points, meta, (states, mode), readout0, q_Q, folds, lagging,
                                  '--relative-to-peers' in options)
    rows_N = np.flatnonzero(np.isfinite(fields['value']))
    assert np.isfinite(distance_KN[:, rows_N]).all()
    label_N = np.where(kinds['no answer'], np.nan, kinds['unique'].astype(float))
    own_fold_N = folds.reindex(points.prompt_id).to_numpy()[rows_N]
    endpoints = pd.DataFrame(dict(row=rows_N, native=fields['unseen probability'][rows_N],
                                  distance=distance_KN[own_fold_N, rows_N], label=label_N[rows_N]))
    for fold, distance_N in enumerate(distance_KN):
        endpoints[f'distance {fold}'] = distance_N[rows_N]

    rng = np.random.default_rng(27)
    tries_N, tries = pd.factorize(points.trace_id)
    noise_N = rng.normal(0., .30, len(tries))[tries_N]
    for frame in (endpoints, pairs):
        frame['problem'] = points.prompt_id.to_numpy()[frame.row]
        frame['fold'] = frame.problem.map(folds)
        controls(frame, points, noise_N, frame is pairs, rng)
    train_N = (gap_N[rows_N] > 0) & endpoints.label.notna()
    fits = cross_fit(endpoints, pairs, train_N)

    keys_N, t_N = points.trace_id.to_numpy().astype(str), points.t.to_numpy()
    saved = Path(source.split(',')[0]) / 'score_old.values.npz'
    historical_N = saved_values(f'{saved}:{mode}', keys_N, t_N)
    values = {'historical': historical_N, 'native': fields['value']}
    named_N, unmatched = fields['value without the unseen slot'][rows_N], float(readout0['unm_grade'])
    for name in ('on', 'shuffled', 'planted'):
        values[name] = np.full(len(points), np.nan)
        p_N = endpoints[name].to_numpy()
        values[name][rows_N] = (1 - p_N) * named_N + p_N * unmatched

    for entry in (arg for arg in sys.argv[3:] if not arg.startswith('--')):
        name, spec = entry.split('=', 1)
        values[name] = saved_values(spec, keys_N, t_N)

    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / 'score_old.values.npz', keys=keys_N, t=t_N, **values)
    report = {'source': source, 'options': options, 'fold by problem': folds.to_dict(), 'fits': fits,
              'fixed bank': discrimination(pairs), 'credit': credit_by_kind(points, meta, kinds, values)}
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['fixed bank'], indent=1), flush=True)


if __name__ == '__main__':
    main()
