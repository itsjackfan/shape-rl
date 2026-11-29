"""Predict the change in the fraction of correct continuations across a span on the old set (development problems).
Fit three nested regressions on the same spans for each reader. The first sees the peer-only value change, the try's
grade and answer slot, the mean peer grade, and per-answer counts and grade sums. The second adds span and try length,
distances to the first answer and ending reference, and the grade advantage allocated by length. The third adds each
endpoint's cosine with the try's own ending. Its rank gain measures what the own vector adds given distance.

Usage: python -m credit_studies.own_ending.own_ending_mechanism OUT_JSON
Fit all eligible tries and unique-answer tries separately. Each prediction comes from quadratic ridge regression
with penalty one, fitted on the other four near-duplicate-group folds. OUT_JSON stores folds, coverage and paired
rank differences by distance, including the difference in vector gains with the adapter on and off.
The 95% intervals resample problems with held-out predictions fixed.

Dimensions: N points, S spans, F regression features, D state features, A answer references, P problems, R resamples.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline

from credit_studies.peer_readout.coverage_credit import centred_points, open_read
from credit import evaluate
from credit.data import A_ROOT, score_points
from credit_studies.own_ending.outcome_aware_credit import span_counts
from credit_studies.own_ending.own_ending_controls import _endpoints, _rank_block, _slots
from credit_studies.own_ending.own_ending_floor import own_and_peer_grades
from credit_studies.yardstick import saved_values


def default_sources():
    adapter = A_ROOT / 'adapter'
    readers = [('ext_spr_s1', 'ext_spr_s1', 1800),
               ('ext_const_s1', 'ext_const_s1', 1800),
               ('data_half_s1', 'data_half_s1', 900),
               ('rate_control_s1', 'rate_control_s1', 900),
               ('rate_control_s1_repeat_u900', 'rate_control_s1_repeat', 900),
               ('rate_control_s2_u900', 'rate_control_s2', 900)]
    sources = {tag: f'{adapter}/eval_iter/{tag},{adapter}/runs_iter/{run}/update_{step}.pt'
               for tag, run, step in readers}
    sources['adapter_off'] = f'{adapter}/eval_iter/ext_spr_s1,off'
    return sources


def group_folds(group_S, folds=5, seed=0):
    """Keep all problems from each near-duplicate group in the same fold."""
    assert not pd.isna(group_S).any(), 'Near-duplicate group is missing'
    order = np.random.default_rng(seed).permutation(np.unique(group_S))
    fold_of = dict(zip(order, np.arange(len(order)) % folds))
    return np.array([fold_of[group] for group in group_S])


def cross_fit(features_SF, target_S, fold_S, ridge=1.):
    """Predict held-out groups by fitting both scaling steps and the quadratic ridge regression on the other groups."""
    prediction_S = np.full(len(target_S), np.nan)
    for fold in np.unique(fold_S):
        held_S = fold_S == fold
        train_S = ~held_S
        if not train_S.any():
            continue
        model = make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False),
                              StandardScaler(), Ridge(alpha=ridge, solver='cholesky'))
        model.fit(features_SF[train_S], target_S[train_S])
        prediction_S[held_S] = model.predict(features_SF[held_S])
    return prediction_S


def outcome_features(points, meta, states):
    """Return own and mean peer grades, a one-hot own answer, and peer counts and grade sums in sorted category order.
    Peers are the other sampled responses to the problem.
    """
    referenced = set(zip(states['akeys_p'], states['akeys_g']))
    banks = meta[[key in referenced for key in zip(meta.prompt_id, meta.g)]]
    banks = banks[banks.cat >= 0]
    width = int(meta.groupby('prompt_id').cat.nunique().max())
    rows = {}

    for problem, bank in banks.groupby('prompt_id'):
        categories = sorted(bank.cat.unique())
        for own in bank.itertuples():
            peers = bank[bank.g != own.g]
            own_slot_F = np.zeros(width)
            own_slot_F[categories.index(own.cat)] = 1.

            count_F = np.zeros(width)
            grade_F = np.zeros(width)
            for slot, category in enumerate(categories):
                matches = peers[peers.cat == category]
                count_F[slot] = len(matches)
                grade_F[slot] = matches.y1.sum()
            rows[problem, own.g] = np.r_[own_slot_F, count_F, grade_F]

    empty_F = np.full(3 * width, np.nan)
    slots_NF = np.stack([rows.get(key, empty_F) for key in zip(points.prompt_id, points.g)])
    own_N, peers_N = own_and_peer_grades(points, meta)
    return np.column_stack((own_N, peers_N, slots_NF))


def own_reference_similarity(points, meta, states, mode, readout0):
    """Compute the cosine of the current answer-prompt state with the response's own ending state.
    Centre the current state on peers and the ending state on all answer references, including its own.
    """
    slots = _slots(meta, states)
    similarity_N = np.full(len(points), np.nan)
    keys = list(zip(points.prompt_id, points.g))
    for row, cue_D, refs_AD, *_ in centred_points(points, meta, states, mode, readout0, own=True):
        if keys[row] in slots:
            own_D = refs_AD[slots[keys[row]][0]]
            similarity_N[row] = own_D @ cue_D / (np.linalg.norm(own_D) * np.linalg.norm(cue_D) + 1e-9)
    return similarity_N


def reader_points(points, meta, source, readout0):
    """Align reference-based values, outcome features, and own-ending similarities by scored position."""
    states, mode, q_Q, handle = open_read(source, readout0)
    values = _endpoints(points, meta, readout0, states, mode, q_Q, handle)
    similarity_N = own_reference_similarity(points, meta, states, mode, readout0)
    folder = Path(source.split(',')[0])
    saved_N = saved_values(f'{folder}/score_old.values.npz:{mode}',
                           points.trace_id.to_numpy().astype(str), points.t.to_numpy())
    before_N = (points.t < points.T1) & (points.t < points['first'])
    valued_N = np.isfinite(values['ordinary'])
    slots = _slots(meta, states)
    has_own_N = np.array([key in slots for key in zip(points.prompt_id, points.g)])
    np.testing.assert_array_equal(valued_N, before_N & has_own_N & np.isfinite(saved_N))
    np.testing.assert_allclose(values['ordinary'][valued_N], saved_N[valued_N], atol=1e-6, rtol=0)
    return {'ordinary': values['ordinary'], 'own': values['own'],
            'outcome': outcome_features(points, meta, states), 'similarity': similarity_N}


def designs(points, reader, a_S, b_S):
    """Return nested feature matrices for the same spans, adding distance features and then endpoint cosines."""
    ordinary_S = reader['ordinary'][b_S] - reader['ordinary'][a_S]
    first_SF = np.column_stack((ordinary_S, reader['outcome'][a_S]))
    time_N, first_N, end_N = (points[column].to_numpy() for column in ('t', 'first', 'T1'))
    width_S = time_N[b_S] - time_N[a_S]
    length_S = points.n_resp.to_numpy()[a_S]
    distance_SF = np.column_stack((width_S, length_S, width_S / length_S,
                                  first_N[a_S] - time_N[a_S], first_N[b_S] - time_N[b_S],
                                  end_N[a_S] - time_N[a_S], end_N[b_S] - time_N[b_S]))
    allocation_S = width_S / first_N[a_S] * (reader['outcome'][a_S, 0] - reader['outcome'][a_S, 1])
    second_SF = np.column_stack((first_SF, distance_SF, np.log1p(distance_SF), allocation_S))
    third_SF = np.column_stack((second_SF, reader['similarity'][a_S], reader['similarity'][b_S]))
    return {'1 outcome': first_SF, '2 distance': second_SF, '3 vector': third_SF}


def mechanism_report(points, meta, readers, group_N, off, support_N=None):
    a_S, b_S = evaluate.spans(points, step=4)
    common_N = np.isfinite(points.v.to_numpy())
    if support_N is not None:
        common_N &= support_N
    for reader in readers.values():
        common_N &= (np.isfinite(reader['ordinary']) & np.isfinite(reader['own']) &
                     np.isfinite(reader['similarity']) & np.isfinite(reader['outcome']).all(1))
    keep_S = common_N[a_S] & common_N[b_S]
    a_S, b_S = a_S[keep_S], b_S[keep_S]

    answered = meta[meta.cat >= 0]
    shared = answered[answered.duplicated(['prompt_id', 'cat'], keep=False)]
    shared_keys = set(zip(shared.prompt_id, shared.g))
    starts = points.iloc[a_S]
    unique_S = np.array([key not in shared_keys for key in zip(starts.prompt_id, starts.g)])
    population = {'all tries': np.ones(len(a_S), bool), 'unique': unique_S}

    target_S = points.v.to_numpy()[b_S] - points.v.to_numpy()[a_S]
    fold_N = group_folds(group_N)
    probs_P = np.unique(points.prompt_id)
    draws_RP = evaluate._bootstrap(probs_P)
    result = {}

    for kind, selected_S in population.items():
        a, b = a_S[selected_S], b_S[selected_S]
        predictions = {}
        for name, reader in readers.items():
            predictions[name] = {
                level: cross_fit(matrix, target_S[selected_S], fold_N[a])
                for level, matrix in designs(points, reader, a, b).items()
            }
        result[kind] = population_report(points, a, b, predictions, off, probs_P, draws_RP)

    return {'fold of problem': {str(p): int(f) for p, f in zip(points.prompt_id, fold_N)},
            'populations': result}


def historical_support(points, meta):
    """Intersect pre-answer positions with a saved value and an answer reference for every listed source."""
    path = A_ROOT / 'adapter/diag/task3_own_ending/own_ending_controls.json'
    report = json.loads(path.read_text())
    support_N = (points.t < points.T1).to_numpy() & (points.t < points['first']).to_numpy()
    answered = set(zip(meta[meta.cat >= 0].prompt_id, meta[meta.cat >= 0].g))
    keys = list(zip(points.prompt_id, points.g))
    for source in report['sources'].values():
        folder, checkpoint = source.split(',')
        mode = 'off' if checkpoint == 'off' else 'on'
        values_N = saved_values(f'{folder}/score_old.values.npz:{mode}',
                                points.trace_id.to_numpy().astype(str), points.t.to_numpy())
        anchors = set()
        for _, shard in evaluate._shards(Path(folder), 'old'):
            with np.load(shard, allow_pickle=True) as saved:
                anchors.update(zip(saved['akeys_p'], saved['akeys_g']))
        eligible = answered & anchors
        support_N &= np.isfinite(values_N) & np.array([key in eligible for key in keys])
    first = next(iter(report['ranks'].values()))
    expected = {kind: first[f'{kind} | all']['coverage']['eligible'] for kind in ('unique', 'all tries')}
    return support_N, {'source': str(path), 'expected coverage': expected}


def population_report(points, a_S, b_S, predictions, off, probs_P, draws_RP):
    measured_S = points.v.to_numpy()[b_S] - points.v.to_numpy()[a_S]
    prob_S = points.prompt_id.to_numpy()[a_S]
    trace_S = points.trace_id.to_numpy()[a_S]
    gap_S = points['first'].to_numpy()[a_S] - points.t.to_numpy()[b_S]
    fit_S = np.all([np.isfinite(v) for read in predictions.values() for v in read.values()], axis=0)
    cells = {'all': gap_S >= 0, 'near': gap_S <= 256, 'mid': (gap_S > 256) & (gap_S <= 1024),
             'far': gap_S > 1024}
    result = {}
    for name, values in predictions.items():
        contrasts = {'2 minus 1': ('2 distance', '1 outcome'), '3 minus 2': ('3 vector', '2 distance')}
        rows = values.copy()
        if name != off:
            rows.update({'off 3 vector': predictions[off]['3 vector'],
                         'off 2 distance': predictions[off]['2 distance']})
            contrasts['3 minus 2, trained minus off'] = ('3 vector', '2 distance', 'off 3 vector', 'off 2 distance')
        result[name] = {}
        for cell, mask_S in cells.items():
            keep_S = mask_S & fit_S
            result[name][cell] = {
                'coverage': span_counts(points, a_S[keep_S]),
                'without fitted predictions': int((mask_S & ~fit_S).sum()),
                **_rank_block({k: v[keep_S] for k, v in rows.items()}, contrasts,
                              measured_S[keep_S], prob_S[keep_S], trace_S[keep_S], probs_P, draws_RP)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_json', type=Path)
    args = parser.parse_args()
    sources = default_sources()
    off, = [name for name, source in sources.items() if source.endswith(',off')]
    points, meta = score_points('old')
    lengths = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet',
                              columns=['prompt_id', 'g', 'n_resp']).set_index(['prompt_id', 'g'])
    points['n_resp'] = lengths.n_resp.loc[list(zip(points.prompt_id, points.g))].to_numpy()
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False, map_location='cpu')
    groups = pd.read_parquet(A_ROOT / 'cache/pool.parquet', columns=['prompt_id', 'group']).set_index('prompt_id')
    readers = {name: reader_points(points, meta, source, readout0) for name, source in sources.items()}
    support_N, support = historical_support(points, meta)
    result = mechanism_report(points, meta, readers, groups.group.loc[points.prompt_id].to_numpy(), off, support_N)
    observed = {kind: result['populations'][kind][off]['all']['coverage'] for kind in ('unique', 'all tries')}
    support['observed coverage'] = observed
    support['matches historical coverage'] = observed == support['expected coverage']
    assert support['matches historical coverage'], support
    report = {'set': 'development', 'sources': sources, 'fit': 'five group folds, quadratic ridge, alpha=1, seed=0',
              'distance features': 'width, n_resp, width/n_resp, both distances to first and T1, each raw and log1p; '
                                   'established outcome-by-length allocation',
              'support': support,
              'interval': 'paired problem bootstrap conditional on fitted predictions',
              'interpretation': 'A wide interval leaves the incremental effect unresolved. It does not establish '
                                'absence, equivalence, causality, or a benefit from representation training.',
              **result}
    with args.out_json.open('x') as out:
        json.dump(report, out, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
