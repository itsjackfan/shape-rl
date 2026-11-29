"""Test whether a later pre-answer state in a finished try helps place credit on an earlier span of that try.
Compare the cosine from each endpoint to the same later state with the two cosines to another try's matched state.
Both fits predict the measured continuation change minus the saved reader change, then add the reader change back.
The common controls include grades, positions and the two own-ending cosines. Each added cosine also enters
multiplied by the try's grade advantage over its peers. Five folds keep near-duplicate problems together.

Usage: python -m credit_studies.own_ending.later_state_hindsight OUT_JSON [--eval-root FOLDER] [OPTIONS]
--states {cue,ordinary} selects a state after an appended answer prompt or the prefix's final token state.
--horizon counts measured points after the span end before checking availability. A missing state removes the
span. Use last for the final strictly pre-answer point, which must still be later than the span end.
--distance {early,all} selects spans ending over 1,024 tokens before the answer or all eligible pre-answer spans.
--read {linear,both} selects linear ridge regression alone or beside quadratic ridge, each with penalty one.
Defaults use cue states, one measured point ahead, early spans and a linear fit. OUT_JSON lists the matches,
coverage, folds and paired ranks, with problem-resampling intervals conditional on the held-out predictions.

Dimensions: N points, S spans, D hidden features, F regression features, P problems, R draws.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit import evaluate
from credit.data import A_ROOT, score_points
from credit_studies.own_ending.outcome_aware_credit import length_allocation, span_counts
from credit_studies.own_ending.own_ending_controls import _rank_block
from credit_studies.own_ending.own_ending_floor import own_and_peer_grades
from credit_studies.own_ending.own_ending_mechanism import (
    cross_fit as quadratic_fit, group_folds, own_reference_similarity
)
from credit_studies.peer_readout.peer_reference_read import load_states
from credit_studies.yardstick import saved_values

TAGS = ('ext_spr_s1', 'data_half_s1', 'rate_control_s1', 'rate_control_s2_u900')


def future_rows(points, pre_N, horizon):
    """Return the row K measured points later, or the last pre-answer row for 'last'. Use -1 when unavailable."""
    future_N = np.full(len(points), -1, int)
    for _, group in points.groupby('trace_id', sort=False):
        rows = group.sort_values('t').index.to_numpy()
        if horizon == 'last':
            before = rows[pre_N[rows]]
            if len(before):
                future_N[rows] = before[-1]
        else:
            future_N[rows[:-horizon]] = rows[horizon:]
    return future_N


def matching_spans(points, own_N, endpoint_N, available_N, horizon=1, distance='early'):
    """Return rows for the start, end, future state, and matched state. Match problem, grade, and distance band,
    allowing up to 128 tokens' difference in position between the two future states.
    """
    a_S, b_S = evaluate.spans(points, step=4)
    t_N = points.t.to_numpy()
    gap_N = points['first'].to_numpy() - t_N
    pre_N = (gap_N > 0) & (t_N < points.T1.to_numpy())
    keep_S = pre_N[a_S] & pre_N[b_S] & endpoint_N[a_S] & endpoint_N[b_S] & (t_N[a_S] < t_N[b_S])
    if distance == 'early':
        keep_S &= gap_N[b_S] > 1024
    a_S, b_S = a_S[keep_S], b_S[keep_S]
    coverage = {f'{distance} endpoints': span_counts(points, a_S)}
    f_S = future_rows(points, pre_N, horizon)[b_S]
    has_future_S = f_S >= 0
    has_future_S &= available_N[np.maximum(f_S, 0)] & pre_N[np.maximum(f_S, 0)]
    has_future_S &= t_N[np.maximum(f_S, 0)] > t_N[b_S]
    a_S, b_S, f_S = a_S[has_future_S], b_S[has_future_S], f_S[has_future_S]
    coverage['strictly pre-answer future'] = span_counts(points, a_S)

    problem_N = points.prompt_id.to_numpy()
    trace_N = points.trace_id.to_numpy().astype(str)
    band_N = np.searchsorted([256, 1024], gap_N, side='left')
    eligible = {}
    for row in np.flatnonzero(pre_N & available_N):
        key = (problem_N[row], own_N[row], band_N[row])
        eligible.setdefault(key, []).append(row)
    matched = []
    for a, b, future in zip(a_S, b_S, f_S):
        key = (problem_N[future], own_N[future], band_N[future])
        donor_N = np.asarray(eligible[key], int)
        keep_N = (trace_N[donor_N] != trace_N[future]) & (t_N[donor_N] > t_N[b])
        keep_N &= np.abs(t_N[donor_N] - t_N[future]) <= 128
        candidates = donor_N[keep_N]
        if not len(candidates):
            continue
        donor = min(candidates, key=lambda row: (
            abs(t_N[row] - t_N[future]), abs(gap_N[row] - gap_N[future]), trace_N[row], t_N[row]))
        matched.append((a, b, future, donor))
    rows_S4 = np.asarray(matched, int).reshape(-1, 4)
    coverage['matched future'] = span_counts(points, rows_S4[:, 0])
    return rows_S4, coverage


def cue_features(cues_ND, rows_S4):
    """Compare both endpoints of a span with the same later state, once for the response and once for its match."""
    normalized_ND = cues_ND / (np.linalg.norm(cues_ND, axis=1, keepdims=True) + 1e-9)
    a_S, b_S, f_S, d_S = rows_S4.T
    endpoints_S2D = normalized_ND[np.column_stack((a_S, b_S))]
    return {
        'own': np.einsum('sed,sd->se', endpoints_S2D, normalized_ND[f_S]),
        'exchanged': np.einsum('sed,sd->se', endpoints_S2D, normalized_ND[d_S]),
    }


def position_controls(points, own_N, peers_N, rows_S4):
    a_S, b_S, f_S, d_S = rows_S4.T
    t_N = points.t.to_numpy()
    first_N = points['first'].to_numpy()
    grade_S = own_N[a_S] - peers_N[a_S]
    features = {
        'own grade': own_N[a_S], 'peer grade': peers_N[a_S],
        'width / first': (t_N[b_S] - t_N[a_S]) / first_N[a_S],
        'log try length': np.log1p(points.n_resp.to_numpy()[a_S]),
        'end / first': t_N[b_S] / first_N[a_S],
        'log end to answer': np.log1p(first_N[b_S] - t_N[b_S]),
        'log future lead': np.log1p(t_N[f_S] - t_N[b_S]),
        'donor position difference': (t_N[d_S] - t_N[f_S]) / 128,
        'donor answer distance difference': (
            first_N[d_S] - t_N[d_S] - first_N[f_S] + t_N[f_S]) / 1024,
    }
    features['grade times width / first'] = grade_S * features['width / first']
    features['grade times end / first'] = grade_S * features['end / first']
    return np.column_stack(list(features.values())), list(features)


def linear_fit(features_SF, target_S, folds_S):
    """Predict each held-out fold with ridge penalty one and scaling fitted on the other folds."""
    out_S = np.full(len(target_S), np.nan)
    if len(np.unique(folds_S)) < 2:
        return out_S
    for fold in np.unique(folds_S):
        held_S = folds_S == fold
        model = make_pipeline(StandardScaler(), Ridge(alpha=1., solver='cholesky'))
        model.fit(features_SF[~held_S], target_S[~held_S])
        out_S[held_S] = model.predict(features_SF[held_S])
    return out_S


def fitted_changes(ordinary_S, allocation_S, controls_SF, geometry, grade_S, measured_S, folds_S,
                   fit=linear_fit):
    """Fit the error in the predicted change using outcome and position controls, then add own or matched
    similarities.
    """
    changes = {'ordinary': ordinary_S, 'ordinary + length': ordinary_S + allocation_S}
    baseline = 'ordinary + controls'
    residual_S = measured_S - ordinary_S
    changes[baseline] = ordinary_S + fit(controls_SF, residual_S, folds_S)
    contrasts = {f'{baseline} minus {base}': (baseline, base)
                 for base in ('ordinary', 'ordinary + length')}
    for kind, similarity_S2 in geometry.items():
        name = f'{baseline} + {kind}'
        features_SF = np.column_stack((controls_SF, similarity_S2, grade_S[:, None] * similarity_S2))
        changes[name] = ordinary_S + fit(features_SF, residual_S, folds_S)
        for comparator in ('ordinary', 'ordinary + length', baseline):
            contrasts[f'{name} minus {comparator}'] = (name, comparator)
    contrasts['own minus exchanged'] = (f'{baseline} + own', f'{baseline} + exchanged')
    return changes, contrasts


def state_rows(folder, points):
    where = {}
    offset = 0
    for _, path in evaluate._shards(folder, 'old'):
        with np.load(path, allow_pickle=True) as saved:
            keys = list(zip(saved['keys'].astype(str), saved['ts']))
        where.update({key: offset + row for row, key in enumerate(keys)})
        offset += len(keys)
    return np.array([where.get((str(key), t), -1) for key, t in zip(points.trace_id, points.t)])


def ordinary_geometry(bench, points, rows_S4):
    """bench_states.npy has axes (bench_points.parquet row, layer in 8/16/24/32, hidden feature).
    Align measured rows by (row, trace_id, t) and take layer 32 for both endpoints and both later states.
    """
    keys = ['row', 'trace_id', 't']
    saved = pd.read_parquet(bench / 'bench_points.parquet', columns=keys)
    states = np.load(bench / 'bench_states.npy', mmap_mode='r')
    if states.ndim != 3 or states.shape[:2] != (len(saved), 4):
        raise ValueError('bench states disagree with the saved point or layer layout')
    measured = np.flatnonzero(saved.row.to_numpy() >= 0)
    measured_keys = pd.MultiIndex.from_frame(saved[keys].iloc[measured])
    offsets = measured_keys.get_indexer(pd.MultiIndex.from_frame(points[keys]))
    if (offsets < 0).any():
        raise ValueError('scoring point missing from measured bench rows')
    used, inverse = np.unique(rows_S4, return_inverse=True)
    vectors = states[measured[offsets[used]], 3, :].astype(np.float32)
    return cue_features(vectors, inverse.reshape(rows_S4.shape))


def reader_geometry(folder, rows_N, mode, readout0, points, meta, rows_S4, state_kind):
    states = load_states(folder, 'old')
    if state_kind == 'ordinary':
        geometry = ordinary_geometry(A_ROOT / 'bench', points, rows_S4)
    else:
        cues_ND = states[mode].astype(np.float32)[np.maximum(rows_N, 0)]
        cues_ND = (cues_ND - np.asarray(readout0['xmu'])) / np.asarray(readout0['xsd'])
        geometry = cue_features(cues_ND, rows_S4)
    own_N = own_reference_similarity(points, meta, states, mode, readout0)
    return geometry, own_N[rows_S4[:, :2]]


def match_details(points, rows_S4):
    records = []
    for a, b, future, donor in rows_S4:
        records.append({
            'trace': str(points.trace_id.iloc[a]), 'start': int(points.t.iloc[a]),
            'end': int(points.t.iloc[b]), 'future': int(points.t.iloc[future]),
            'donor trace': str(points.trace_id.iloc[donor]), 'donor': int(points.t.iloc[donor]),
            'position difference': int(points.t.iloc[donor] - points.t.iloc[future]),
            'answer distance difference': int(
                points['first'].iloc[donor] - points.t.iloc[donor]
                - points['first'].iloc[future] + points.t.iloc[future]),
        })
    return records


def rank_support(points, a_S, measured_S):
    spans = pd.DataFrame({'trace': points.trace_id.to_numpy()[a_S], 'change': measured_S})
    return sum(len(group) >= 3 and np.ptp(group.change.to_numpy()) > 0
               for _, group in spans.groupby('trace'))


def fitted_report(points, a_S, measured_S, changes, contrasts, fitted_S, probs_P, draws_RP):
    starts = a_S[fitted_S]
    measured = measured_S[fitted_S]
    ranks = _rank_block({key: values[fitted_S] for key, values in changes.items()}, contrasts,
                        measured, points.prompt_id.to_numpy()[starts], points.trace_id.to_numpy()[starts],
                        probs_P, draws_RP)
    return {
        'fitted support': span_counts(points, starts),
        'rank eligible tries': int(rank_support(points, starts, measured)),
        'rankable problems': ranks['within-try rank']['own minus exchanged']['problems'],
        'without fitted predictions': int((~fitted_S).sum()),
        **ranks,
    }


def run(eval_root, states='cue', horizon=1, distance='early', read='linear'):
    points, meta = score_points('old')
    lengths = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet', columns=['prompt_id', 'g', 'n_resp'])
    points['n_resp'] = (
        lengths.set_index(['prompt_id', 'g']).n_resp
        .loc[list(zip(points.prompt_id, points.g))].to_numpy()
    )
    own_N, peers_N = own_and_peer_grades(points, meta)
    sources = {tag: (eval_root / tag, 'on') for tag in TAGS} if states == 'cue' else {}
    sources['adapter off'] = (eval_root / TAGS[0], 'off')
    folders = dict.fromkeys(folder for folder, _ in sources.values())
    locations = {folder: state_rows(folder, points) for folder in folders}
    ordinary = {name: saved_values(
        f'{folder}/score_old.values.npz:{mode}', points.trace_id.to_numpy().astype(str), points.t.to_numpy())
        for name, (folder, mode) in sources.items()}
    available_N = np.all([rows >= 0 for rows in locations.values()], axis=0)
    endpoint_N = available_N & np.isfinite(points.v.to_numpy())
    endpoint_N &= np.all([np.isfinite(values) for values in ordinary.values()], axis=0)
    if states == 'ordinary':
        # Only the endpoints need saved forecasts. Ordinary token states cover every measured position.
        available_N = np.ones(len(points), bool)
    rows_S4, coverage = matching_spans(points, own_N, endpoint_N, available_N, horizon, distance)
    fits = {'linear': linear_fit}
    if read == 'both':
        fits['quadratic'] = quadratic_fit
    result = {'set': 'development', 'states': states, 'k': horizon, 'distance': distance,
              'position caliper': 128, 'early endpoint distance': '>1024' if distance == 'early' else '>0',
              'distance bands': [256, 1024],
              'sources': {name: [str(folder), mode] for name, (folder, mode) in sources.items()},
              'fit': f'{" and ".join(fits)} ridge alpha=1, five near-duplicate-group folds, seed=0',
              'interval': 'paired problem bootstrap conditional on fitted predictions',
              'coverage': coverage, 'readers': {}}
    if states == 'ordinary':
        result['state source'] = {'path': str(A_ROOT / 'bench/bench_states.npy'), 'layer': 32,
                                  'position': 'prompt length + t - 1', 'geometry': 'raw cosine'}

    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False, map_location='cpu')
    reader_features = {
        name: reader_geometry(folder, locations[folder], mode, readout0, points, meta, rows_S4, states)
        for name, (folder, mode) in sources.items()
    }
    common_S = np.all([np.isfinite(np.column_stack((reference_S2, *geometry.values()))).all(1)
                       for geometry, reference_S2 in reader_features.values()], axis=0)
    rows_S4 = rows_S4[common_S]
    a_S, b_S, _, _ = rows_S4.T
    result['coverage']['finite geometry and own answer reference'] = span_counts(points, a_S)
    result['matches'] = match_details(points, rows_S4)

    controls_SF, feature_names = position_controls(points, own_N, peers_N, rows_S4)
    reference_names = ['own reference cosine at start', 'own reference cosine at end']
    result['control features'] = feature_names + reference_names + [f'grade times {name}' for name in reference_names]
    measured_S = points.v.to_numpy()[b_S] - points.v.to_numpy()[a_S]
    allocation_S = length_allocation(points, own_N, peers_N, a_S, b_S)

    groups = pd.read_parquet(A_ROOT / 'cache/pool.parquet', columns=['prompt_id', 'group']).set_index('prompt_id')
    groups_N = groups.group.loc[points.prompt_id].to_numpy()
    folds_S = group_folds(groups_N)[a_S]
    result['folds'] = {str(group): int(fold) for group, fold in zip(groups_N[a_S], folds_S)}
    probs_P = np.unique(points.prompt_id)
    draws_RP = evaluate._bootstrap(probs_P)
    grade_S = own_N[a_S] - peers_N[a_S]

    for name, (geometry, reference_S2) in reader_features.items():
        geometry = {key: values[common_S] for key, values in geometry.items()}
        reference_S2 = reference_S2[common_S]
        controls_with_reference_SF = np.column_stack((controls_SF, reference_S2, grade_S[:, None] * reference_S2))
        ordinary_S = ordinary[name][b_S] - ordinary[name][a_S]
        predictions = {label: fitted_changes(ordinary_S, allocation_S, controls_with_reference_SF,
                                             geometry, grade_S, measured_S, folds_S, fit)
                       for label, fit in fits.items()}
        fitted_S = np.all([np.isfinite(v) for changes, _ in predictions.values()
                           for v in changes.values()], axis=0)
        reports = {label: fitted_report(points, a_S, measured_S, changes, contrasts, fitted_S, probs_P, draws_RP)
                   for label, (changes, contrasts) in predictions.items()}
        result['readers'][name] = reports.pop('linear')
        result['readers'][name].update(reports)
    return result


def parse_horizon(value):
    if value == 'last':
        return value
    if not value.isdecimal() or int(value) < 1:
        raise argparse.ArgumentTypeError('use a positive measured-point count or last')
    return int(value)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_json', type=Path)
    parser.add_argument('--eval-root', type=Path, default=A_ROOT / 'adapter/eval_iter')
    parser.add_argument('--states', choices=('cue', 'ordinary'), default='cue')
    parser.add_argument('--horizon', type=parse_horizon, default=1, metavar='K|last',
                        help='measured points after the stretch end, or the last strictly pre-answer point')
    parser.add_argument('--distance', choices=('early', 'all'), default='early')
    parser.add_argument('--read', choices=('linear', 'both'), default='linear',
                        help='add quadratic ridge beside linear ridge with both')
    args = parser.parse_args()
    report = run(args.eval_root, args.states, args.horizon, args.distance, args.read)
    with args.out_json.open('x') as handle:
        json.dump(report, handle, indent=1, allow_nan=False)


if __name__ == '__main__':
    main()
