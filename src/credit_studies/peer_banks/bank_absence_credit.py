"""Estimate whether a try's answer is absent from its bank of peer answers on the old set (development problems).
A peer is another try of the problem. Standardize query and ending states with their respective feature scales,
then subtract separate mean states estimated outside the held-out fold. This keeps the common direction of a
problem's answer bank. For each answer c, divide the mean query-to-reference cosine distance by the mean distance
between distinct references of c. Include one extra pair at the training-fold median within-answer distance in the
denominator. This gives a singleton a scale. The distance row ranks the smallest of these ratios directly.

Let p be the five-coefficient reader's unseen probability with strictly pre-answer centring peers. Fit
logit(p_corrected) = logit(p) + a + b*z on answered tries strictly before their first answer, where z is the
standardized distance and the label is one for an absent answer. Minimize summed binary log loss plus b²/2.
Five folds hold out near-duplicate problem groups. Use each fold's training centres and scales for both fit and test.
Fit with one try left out of the bank. Apply the fit to each held-out endpoint and to two matched prefixes that
share one bank with both tries removed. For a fixed-bank pair, exactly one answer must be absent. Both prefixes
use the same readout position and centring peers. Grades enter only when computing values and assessing credit.

Usage: python -m credit_studies.peer_banks.bank_absence_credit OUT_DIR SOURCE [OPTIONS] [ENTRY ...]
SOURCE is STATES_FOLDER,CHECKPOINT_PT or STATES_FOLDER,off for frozen states. For a reader with learned centres
or with mismatch coefficients (seven or eight coefficients), use its adapted states with the frozen readout's
coefficients for the starting odds and named-answer probabilities.
The fixed-bank rows are then distance, on, shuffled and planted. Span credit uses the same head, with the
uncorrected value saved as 'frozen head'.
--centre-from=STATES_FOLDER,CHECKPOINT_PT supplies alternate mean states on the same points and references.
--relative-to-peers subtracts the mean feature of other tries' nearby pre-answer points for the endpoint read.
ENTRY is NAME=VALUES_NPZ[:KEY] for an additional credit comparison. OUT_DIR must be new.
score_old.values.npz stores keys (try IDs), t (token positions) and values. on uses the corrected absence probability.
The native field uses the strict reader and historical uses the saved reader. With corrected probability q,
value = (1-q) * named value + q * unseen grade. The conditional probabilities of named answers stay fixed.
shuffled exchanges the feature at random within pairs or permutes endpoints within problem, 256-token band and
side of the answer.
planted fits a noisy signed absence label whose strength increases toward the answer, with fixed noise per try.
Unanswered tries keep the starting probability for this control. report.json gives fold fits, fixed-bank discrimination
and credit ranks by answer overlap and span distance, including the weight-one sum with outcome-by-length allocation.

Dimensions: N points, A references, C categories, D features, S spans, K folds, P problems, R draws, Q coefficients.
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

from credit_studies.peer_readout.coverage_credit import kinds_of_tries, open_read, point_forecasts
from credit import evaluate
from credit.data import A_ROOT, score_points
from credit_studies.peer_banks.fixed_bank import BINS, scores, summary, unseen, won
from credit_studies.own_ending.own_ending_floor import own_and_peer_grades
from credit_studies.yardstick import cell_report, saved_values


def unit(x_ND):
    return x_ND / np.maximum(np.linalg.norm(x_ND, axis=1, keepdims=True), 1e-9)


def bank_distance(query_ND, refs_AD, cats_A, typical):
    """Return the smallest mean cosine distance to an answer's references divided by its within-answer mean distance.
    Add one pair at the typical distance when computing the denominator so singleton answers have a scale.
    """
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
    """Yield the nearest pre-answer partner in the same distance band within 128 tokens, along with nearby peer rows.
    Ties use input order.
    """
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
    """Hold out two responses with exactly one answer absent from the shared bank. Return each query's absence label,
    distance, and unseen probabilities with unrestricted or pre-answer peers for centring.
    """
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
    """For each held-out fold, subtract separate mean point and reference states estimated from the other folds.
    Return both centred arrays and the training median cosine distance between same-answer references.
    """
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
    """Align standardized point states to scoring rows and return their presence mask, reference states, and
    reference IDs.
    """
    def standard(key, prefix):
        return ((states[key].astype(np.float32) - np.asarray(readout0[prefix + 'mu'], np.float32))
                / np.asarray(readout0[prefix + 'sd'], np.float32))

    index = pd.MultiIndex.from_arrays([states['keys'].astype(str), states['ts']])
    row_N = index.get_indexer(zip(points.trace_id.astype(str), points.t))
    return standard(mode, 'x')[row_N], row_N >= 0, standard('a' + mode, 'a'), states['akeys_p'], states['akeys_g']


def peer_mean(feature_N, frame, tries_N, t_N, gap_N):
    """Average the feature over the nearest usable pre-answer point of each other response within 128 tokens."""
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
    """Return distances for every point under each fold's centres and matched pairs with a shared reference bank.
    An optional second set of states supplies the training-fold means.
    """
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
    """Fit a logistic correction to the native log odds with a standardized feature and a squared slope penalty.
    Return the intercept and slope in the original feature units.
    """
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
    """Shuffle distances within pairs or within position bands of one problem. The planted control uses the true
    absence label with fixed noise per response and increasing signal near the answer.
    """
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
        # Separate points before, at, and after the answer so shuffling cannot mix them.
        strata = [frame.problem, points.t.to_numpy()[rows_N] // 256, np.sign(gap_N)]
        frame['permutation'] = frame.groupby(strata).distance.transform(lambda s: rng.permutation(s))


def cross_fit(endpoints, pairs, train_N):
    """Fit on answered responses before their answer, holding out whole groups of similar problems.
    Apply the correction to the unseen probability while retaining the native log odds as an offset.
    """
    fits = []
    for fold in sorted(endpoints.fold.unique()):
        train = endpoints[train_N & (endpoints.fold != fold)]
        for feature, names in [('distance', [('distance', 'on'), ('permutation', 'shuffled')]),
                               ('plant', [('plant', 'planted')])]:
            column = f'distance {fold}' if feature == 'distance' else feature
            a, b = fit_correction(train[column].to_numpy(), train.native.to_numpy(), train.label.to_numpy())
            fits.append(dict(fold=int(fold), feature=feature, intercept=a, slope=b, fit_points=len(train)))
            for frame in (endpoints, pairs):
                select = frame.fold == fold
                offset = logit(frame.loc[select, 'native'])
                for source, name in names:
                    adjustment = (a + b * frame.loc[select, source]).fillna(0.)
                    frame.loc[select, name] = expit(offset + adjustment)
    return fits


def discrimination(pairs, names=('historical', 'native', 'distance', 'on', 'shuffled', 'planted')):
    """Score whether the absent answer has the higher score. Split ties and weight problems equally."""
    rows = {}
    for name in names:
        matched = pairs if name == 'historical' else pairs[pairs.native.notna()]
        inside, outside = (matched[matched.label == label].reset_index(drop=True) for label in (0, 1))
        correct = won((outside[name] - inside[name]).to_numpy())
        cells = inside.assign(correct=correct).groupby(['cell', 'problem']).correct.agg(list)
        rows[name] = {cell: summary(block.droplevel('cell').to_dict(), np.random.default_rng(0))
                      for cell, block in cells.groupby(level='cell')}
    return rows


def credit_by_kind(points, meta, kinds, values, baseline='native'):
    """Rank value changes on shared spans by answer group and distance. For pre-answer spans, also add each change
    to the grade advantage allocated by span length.
    """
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
            block = {'spans': int(keep_S.sum()), 'value change': cell_report(changes, [baseline, 'shuffled'], *args)}
            if cell.startswith('before'):
                allocated = {k: (allocation_S[keep_S] + v, y) for k, (v, y) in changes.items()}
                allocated['length allocation'] = (allocation_S[keep_S], dy_S[keep_S])
                block['length allocation plus change'] = cell_report(allocated, [baseline, 'length allocation'], *args)
            report[f'{kind} | {cell}'] = block
    return report


def main():
    out, source = Path(sys.argv[1]), sys.argv[2]
    options = [arg for arg in sys.argv[3:] if arg.startswith('--')]
    centre_from = next((arg.split('=', 1)[1] for arg in options if arg.startswith('--centre-from=')), None)
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', map_location='cpu', weights_only=False)
    states, mode, q_Q, handle = open_read(source, readout0)
    frozen_head = handle is not None or len(q_Q) in (7, 8)  # learned centres, or the two mismatch coefficients
    if frozen_head:
        q_Q = np.asarray(readout0['params'], float)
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
    if not frozen_head:
        saved = Path(source.split(',')[0]) / 'score_old.values.npz'
        values = {'historical': saved_values(f'{saved}:{mode}', keys_N, t_N)}
        baseline = 'native'
        fixed = discrimination(pairs)
    else:
        values = {}
        baseline = 'frozen head'
        fixed = discrimination(pairs, ('distance', 'on', 'shuffled', 'planted'))
    values[baseline] = fields['value']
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
              'fixed bank': fixed, 'credit': credit_by_kind(points, meta, kinds, values, baseline)}
    if frozen_head:
        report['base readout'] = 'adapter/v2/readout0.pt'
    (out / 'report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report['fixed bank'], indent=1), flush=True)


if __name__ == '__main__':
    main()
