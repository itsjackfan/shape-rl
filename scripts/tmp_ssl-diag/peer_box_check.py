"""How far do old-set values move when a centring peer that has already written its answer is left out? (CPU)

Usage: PYTHONPATH=<repo>/src python peer_box_check.py [--set old] OUT_NPZ NAME=STATES_FOLDER,CHECKPOINT_PT [NAME=STATES_FOLDER,off] ...

An offline sensitivity check. credit.evaluate._values centres a point's cue state on the nearest point (within 128
tokens) of every other answered try, and does not ask whether that peer point lies before the peer's own answer.
The cue state at position t has read the response tokens [0, t). "first" (readout/bench_first.parquet) is the prefix
length at which the try's first answer has been written (for a try without one it falls back to the try's end), so a
point has read nothing of the answer's end only when t < first. For every read this rebuilds
    "<NAME>"         the saved values (asserted equal to score_old.values.npz), and
    "<NAME>_strict"  the values when only points with t < first of their own try may centre another try's point; the
                     nearest remaining point of each peer within 128 tokens is taken, so a peer can be replaced by
                     an earlier point of the same try, and a point with no peer left loses its value,
and writes both to OUT_NPZ in the layout of score_old.values.npz, for yardstick.py and outcome_aware_credit.py.
This is not the online reader's rule (credit.reader): that one takes peers at exactly the same 256-token grid
position, strictly before the box starts, and keeps the endpoint for the reference.
Printed per read, over the valued points of answered tries that lie before their own answer: how many had a centring
peer at or past its answer, how many of those lose their value, and the mean and largest absolute value change at
the ones that keep a value.

The joint competition table in outcome_aware_credit.py uses the functions below. Competition
peers coincide exactly in token position. Strict peers must precede their own first answer.
The counts reference uses frozen states and coefficients with both geometry terms zeroed.

Dimensions: N points, A references, D features, Q coefficients.
"""
import argparse
import shlex
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from coverage_credit import centred_points, open_read, point_forecasts
from credit import evaluate, kernels
from credit.data import A_ROOT, _competition_meta, score_points

KERNEL_FINGERPRINT = '2b0d0becc6882a8f'
EXTRACTIONS = {
    'extension': ('64089796', 'runs_iter/ext_spr_s1/update_1800.pt'),
    'original': ('64089823', 'runs/spr1_s1/checkpoint.pt'),
}
STATE_FIELDS = {
    'point': ('keys', 'ts', 'on', 'off'),
    'reference': ('akeys_p', 'akeys_g', 'aon', 'aoff'),
}


def exposed_points(points, meta, states, mode, readout0, before_own_N):
    """Mask over points: the saved read centres this point on at least one peer point outside before_own_N."""
    t_N, tries_N, prob_N = points.t.values.astype(int), points.g.values.astype(int), points.prompt_id.values
    where = {(str(k), int(t)) for k, t in zip(states['keys'], states['ts'])}
    has_state_N = np.array([(str(k), int(t)) in where for k, t in zip(points.trace_id.values, t_N)])
    answered = {(p, int(g)) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat) if c >= 0}
    answered_N = np.array([(p, int(g)) in answered for p, g in zip(prob_N, tries_N)])
    exposed_N = np.zeros(len(points), bool)
    for row, *_ in centred_points(points, meta, states, mode, readout0):
        near = np.flatnonzero((prob_N == prob_N[row]) & (tries_N != tries_N[row]) & answered_N & has_state_N
                              & (np.abs(t_N - t_N[row]) <= 128))
        exposed_N[row] = not before_own_N[evaluate._nearest(list(near), tries_N, t_N, row)].all()
    return exposed_N, answered_N



def competition_values(points, meta, states, mode, q_Q, readout0, handle=None, counts=False):
    """Coincident-peer values and strict sensitivity; usable on development fixtures."""
    point_key, anchor_key = ('on', 'aon') if mode == 'on' else ('off', 'aoff')
    points_ND = states[point_key].astype(np.float32) - np.asarray(readout0['xmu'], np.float32)
    points_ND /= np.asarray(readout0['xsd'], np.float32)
    anchors_AD = states[anchor_key].astype(np.float32) - np.asarray(readout0['amu'], np.float32)
    anchors_AD /= np.asarray(readout0['asd'], np.float32)
    where = {(str(k), int(t)): r for r, (k, t) in enumerate(zip(states['keys'], states['ts']))}
    t_N, tries_N = points.t.values.astype(int), points.g.values.astype(int)
    rows_N = np.array([where.get((str(k), int(t)), -1) for k, t in zip(points.trace_id.values, t_N)])
    anchor_of = {(p, int(g)): r for r, (p, g) in enumerate(zip(states['akeys_p'], states['akeys_g']))}
    cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}
    grade_of = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
    before_N = t_N < points['first'].values
    counts_Q = np.asarray(readout0['params'], float).copy()
    counts_Q[:2] = 0
    names = ('', '_strict', '_counts', '_counts_strict') if counts else ('', '_strict')
    values = {key: np.full(len(points), np.nan) for key in names}

    for problem, index in pd.Series(np.arange(len(points))).groupby(points.prompt_id.values):
        index_N = index.values
        answered = sorted(g for p, g in anchor_of if p == problem and cat_of.get((p, g), -1) >= 0)
        if len(answered) < 2:
            continue
        usable_N = index_N[rows_N[index_N] >= 0]
        for row in usable_N:
            others = [g for g in answered if g != tries_N[row]]
            peers_N = np.array([r for r in usable_N if tries_N[r] != tries_N[row]
                                and cat_of.get((problem, int(tries_N[r])), -1) >= 0
                                and t_N[r] == t_N[row]], dtype=int)
            if not others or not len(peers_N):
                continue
            refs_AD = anchors_AD[[anchor_of[(problem, g)] for g in others]]
            centered_AD = refs_AD - refs_AD.mean(0)
            categories_A = np.array([cat_of[(problem, g)] for g in others])
            grades_A = np.array([grade_of[(problem, g)] for g in others])
            point_D = points_ND[rows_N[row]]
            for suffix, selected_N in (('', peers_N), ('_strict', peers_N[before_N[peers_N]])):
                if not len(selected_N):
                    continue
                x_D = point_D - points_ND[rows_N[selected_N]].mean(0)
                common = (centered_AD, x_D, categories_A, grades_A, t_N[row])
                values[suffix][row] = evaluate._value(
                    *common, q_Q, float(readout0['unm_grade']), handle, absolute=(point_D, refs_AD))
                if counts:
                    values['_counts' + suffix][row] = evaluate._value(
                        *common, counts_Q, float(readout0['unm_grade']))
    return values



def check_coordinates(states, points, anchors):
    """Reject missing, extra or repeated coordinates before either peer rule is valued."""
    expected = {
        'point': list(zip(points.trace_id.astype(str), points.t.astype(int))),
        'reference': list(zip(anchors.prompt_id.astype(str), anchors.g.astype(int))),
    }
    actual = {
        'point': list(zip(states['keys'].astype(str), states['ts'].astype(int))),
        'reference': list(zip(states['akeys_p'].astype(str), states['akeys_g'].astype(int))),
    }
    for kind, coordinates in actual.items():
        if len(set(coordinates)) != len(coordinates):
            raise ValueError(f'{kind}: repeated extraction coordinates')
        if len(set(expected[kind])) != len(expected[kind]):
            raise ValueError(f'{kind}: repeated metadata coordinates')
        if set(coordinates) != set(expected[kind]):
            raise ValueError(f'{kind}: extraction coordinates differ from the complete metadata')


def competition_states(folder, points, anchors):
    """Require complete extraction coordinates and the pinned fast-kernel identity."""
    paths = evaluate._shards(folder, 'comp')
    if [rank for rank, _ in paths] != [0, 1]:
        raise ValueError(f'{folder}: expected exactly ranks 0 and 1')
    if kernels.fingerprint() != KERNEL_FINGERPRINT:
        raise ValueError(f'Expected fast kernels {KERNEL_FINGERPRINT}. Check FLA_DIR and the kernel table.')
    pieces = {field: [] for fields in STATE_FIELDS.values() for field in fields}
    for _, path in paths:
        with np.load(path, allow_pickle=True) as shard:
            if 'kernels' not in shard or str(shard['kernels']) != KERNEL_FINGERPRINT:
                raise ValueError(f'{path}: extraction kernel fingerprint differs from the reviewed table')
            for kind, fields in STATE_FIELDS.items():
                keys, ts, adapted, frozen = (shard[field] for field in fields)
                if keys.ndim != 1 or ts.shape != keys.shape or not np.issubdtype(ts.dtype, np.integer):
                    raise ValueError(f'{path}: invalid {kind} coordinate columns')
                if adapted.ndim != 2 or adapted.shape != frozen.shape or len(adapted) != len(keys):
                    raise ValueError(f'{path}: {kind} state rows differ from their coordinates')
                for field, array in zip(fields, (keys, ts, adapted, frozen)):
                    pieces[field].append(array)
    states = {field: np.concatenate(arrays) for field, arrays in pieces.items()}
    check_coordinates(states, points, anchors)
    return states


def competition_point_metadata():
    columns = ['prompt_id', 'trace_id', 'g', 't']
    shards = sorted((A_ROOT / 'points256r').glob('points_*.parquet'))
    points = pd.concat([pd.read_parquet(p, columns=columns) for p in shards], ignore_index=True)
    first = pd.read_parquet(A_ROOT / 'readout/comp_first.parquet', columns=['trace_id', 'first'])
    points = points.join(first.set_index('trace_id'), on='trace_id', validate='many_to_one')
    if points['first'].isna().any():
        raise ValueError('Missing first-answer positions in competition metadata')
    return points.sort_values(['trace_id', 't']).reset_index(drop=True)


def competition_metadata():
    points = competition_point_metadata()
    anchors = pd.read_parquet(A_ROOT / 'anchors/anchors_comp.parquet', columns=['prompt_id', 'g'])
    if (len(points), len(anchors)) != (16554, 1304):
        raise ValueError('The competition coordinates differ in size from the reviewed population.')
    meta = _competition_meta(['prompt_id', 'g', 'cat', 'y1'])
    return points, meta[meta.prompt_id.isin(points.prompt_id)], anchors


def extraction_checkpoints(folder):
    adapter = A_ROOT / 'adapter'
    if folder != adapter / 'eval_iter/competition_far_20261127':
        raise ValueError(f'Unexpected competition extraction directory: {folder}')
    checkpoints = {}
    for name, (job, relative_path) in EXTRACTIONS.items():
        checkpoint = adapter / relative_path
        expected = ['-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
                    '-m', 'credit.evaluate', 'extract', 'comp', str(checkpoint), str(folder / name)]
        log = folder / f'{name}-{job}.out'
        with log.open() as stream:
            command = next((line[4:] for line in stream if line.startswith('=== ')), '')
        if shlex.split(command) != expected:
            raise ValueError(f'{log}: first extraction command differs from the reviewed command')
        checkpoints[name] = checkpoint
    return checkpoints


def write_competition_peers(path, folder, points, meta, anchors, retained_N):
    checkpoints = extraction_checkpoints(folder)
    states = {name: competition_states(folder / name, points, anchors) for name in checkpoints}
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False, map_location='cpu')
    retained = points.loc[retained_N].reset_index(drop=True)
    retained_meta = meta[meta.prompt_id.isin(retained.prompt_id)]
    inputs = (retained, retained_meta)
    values = {}
    for name, checkpoint in checkpoints.items():
        saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
        values[name] = competition_values(*inputs, states[name], 'on', saved['readout'].numpy(),
                                          readout0, saved.get('handle'))
    values['frozen'] = competition_values(*inputs, states['extension'], 'off', readout0['params'],
                                          readout0, counts=True)

    aligned = {}
    for name, read in values.items():
        for suffix, value_N in read.items():
            aligned[name + suffix] = np.full(len(points), np.nan)
            aligned[name + suffix][retained_N] = value_N
    np.savez(path, keys=points.trace_id.to_numpy(dtype=str), t=points.t.to_numpy(), **aligned)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--set', choices=('old',), default='old')
    parser.add_argument('out_npz', type=Path)
    parser.add_argument('entries', nargs='+', metavar='NAME=STATES_FOLDER,CHECKPOINT_PT')
    args = parser.parse_args()
    out_npz, specs = args.out_npz, [arg.partition('=') for arg in args.entries]
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    t_N = points.t.values.astype(int)
    before_own_N = t_N < points['first'].values
    values = {}
    for name, _, source in specs:
        states, mode, q_Q, handle = open_read(source, readout0)
        saved_N = point_forecasts(points, meta, states, mode, q_Q, readout0, handle)['value']
        with np.load(Path(source.split(',')[0]) / 'score_old.values.npz', allow_pickle=True) as z:
            assert np.allclose(z[mode].astype(float), saved_N, atol=1e-6, equal_nan=True), name
        strict_N = point_forecasts(points, meta, states, mode, q_Q, readout0, handle, peer_ok_N=before_own_N)['value']
        values[name], values[f'{name}_strict'] = saved_N, strict_N

        exposed_N, answered_N = exposed_points(points, meta, states, mode, readout0, before_own_N)
        valued_N = np.isfinite(saved_N) & before_own_N & answered_N
        kept_N = valued_N & exposed_N & np.isfinite(strict_N)
        change_N = np.abs(strict_N - saved_N)[kept_N]
        moved = f'{change_N.mean():.4f} on average, {change_N.max():.4f} at most' if len(change_N) else 'no such point'
        print(f'{name}: {int(valued_N.sum())} valued points of answered tries before their own answer; '
              f'{int((valued_N & exposed_N).sum())} had a centring peer at or past its answer; '
              f'{int((valued_N & exposed_N).sum() - kept_N.sum())} of those lose their value; '
              f'value change at the other {int(kept_N.sum())}: {moved}', flush=True)
    np.savez(out_npz, keys=np.asarray(points.trace_id.values, dtype=object), t=t_N, **values)


if __name__ == '__main__':
    main()
