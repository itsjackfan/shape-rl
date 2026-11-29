"""Credit ranks of every (layer, cue-token read) of probe_extract.py, trained and frozen (CPU, 8 processes).

Usage: PYTHONPATH=<repo>/src python probe_score.py PROBE_DIR CHECKPOINT_PT SAVED_VALUES_NPZ OUT_JSON
       (PROBE_DIR holds the probe_old_<rank>.npz shards of probe_extract.py)

Each cell is read with the counted formula (credit.evaluate._values: peer centring, cosines with the centred
references, answer counts, the readout's five numbers). Two things differ from the counted read:
    statistics  the per-feature mean and spread that standardize points and references come from the cell's own
                adapter-off states of the old set (the counted read takes them from the frozen training cache, which
                exists for layer 32 and the last token only);
    scale       the readout's two cosine coefficients are multiplied by each SCALES value, because the size of a
                cosine differs between layers and tokens; no scale is selected, every one is reported.
Check: the layer-32 last-token cell with the counted statistics and scale 1 must reproduce SAVED_VALUES_NPZ
(credit.evaluate score of the same checkpoint); the largest differences and the number of points valued in only one of the two are printed (the probe stores states in
half precision, so small differences are expected).
Ranks (yardstick.py): problem rank and within-try rank over old-set spans that end before the answer, pooled and by
distance cell; every cell is ranked on the same points. This is a map of where the trained and the frozen network
carry the signal, not a tuned result: the adapter was trained for the layer-32 last-token read only.

Dimensions: N points, A references, L layers, R reads, D features, S spans.
"""
import json
import multiprocessing
import sys
from pathlib import Path

import numpy as np
import torch

from credit import evaluate
from credit.data import A_ROOT, score_points
from yardstick import per_problem, summary

SCALES = (0.5, 1., 2., 4.)
POINT_KEYS = ('keys', 'ts', 'on_NLRD', 'off_NLRD')
REFERENCE_KEYS = ('akeys_p', 'akeys_g', 'aon_ALRD', 'aoff_ALRD')
SHARED = {}


def cell_values(job):
    """{(mode, scale): values_N} of one (layer, read); counted statistics when job[2] is set."""
    layer, read, counted = job
    probe, readout0, q_on = SHARED['probe'], SHARED['readout0'], SHARED['q_on']
    states = {key: probe[key] for key in ('keys', 'ts', 'akeys_p', 'akeys_g')}
    for name, source in (('on', 'on_NLRD'), ('off', 'off_NLRD'), ('aon', 'aon_ALRD'), ('aoff', 'aoff_ALRD')):
        states[name] = probe[source][:, layer, read].astype(np.float32)
    readout = dict(readout0)
    if not counted:
        readout.update(xmu=states['off'].mean(0), xsd=states['off'].std(0) + 1e-6,
                       amu=states['aoff'].mean(0), asd=states['aoff'].std(0) + 1e-6)
    out = {}
    for scale in ((1.,) if counted else SCALES):
        factor_Q = np.ones(len(q_on))
        factor_Q[:2] = scale
        readout['params'] = np.asarray(readout0['params']) * factor_Q[:len(readout0['params'])]
        values = evaluate._values(SHARED['points'], SHARED['meta'], states, readout,
                                  {'readout': torch.tensor(q_on * factor_Q)}, 'old')
        out['trained', scale], out['frozen', scale] = values['on'], values['off']
    return job, out


def ranks(values_N, groups, probs_P, draws_RP):
    y_N, prob_N, keys_N = SHARED['points'].v.values, SHARED['points'].prompt_id.values, SHARED['keys']
    out = {}
    for cell, (a_S, b_S) in groups.items():
        change = (values_N[b_S] - values_N[a_S], y_N[b_S] - y_N[a_S])
        for level, tries in (('problem rank', None), ('within-try rank', keys_N[a_S])):
            result = summary(per_problem(*change, prob_N[a_S], tries), probs_P, draws_RP)
            out[f'{cell} | {level}'] = [result['rank'], result['ci95']]
    return out


def main():
    probe_path, checkpoint, saved_path, out_json = sys.argv[1:5]
    shards = [np.load(path, allow_pickle=True) for path in sorted(Path(probe_path).glob('probe_old_*.npz'))]
    assert len({str(z['kernels']) for z in shards}) == 1, 'shards computed with different kernels'
    probe = {key: np.concatenate([z[key] for z in shards]) for key in POINT_KEYS + REFERENCE_KEYS}
    probe.update(layers=shards[0]['layers'], reads=shards[0]['reads'])
    points, meta = score_points('old')
    SHARED.update(probe=probe, points=points, meta=meta, keys=points.trace_id.values.astype(str),
                  readout0=torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False),
                  q_on=torch.load(checkpoint, weights_only=False, map_location='cpu')['readout'].double().numpy())
    layers, reads = probe['layers'].tolist(), [str(r) for r in probe['reads']]
    jobs = [(layer, read, False) for layer in range(len(layers)) for read in range(len(reads))]
    jobs.append((layers.index(32), reads.index('last cue token'), True))
    with multiprocessing.get_context('fork').Pool(8) as pool:
        results = dict(pool.map(cell_values, jobs, chunksize=1))

    check = results.pop(jobs[-1])
    with np.load(saved_path, allow_pickle=True) as z:
        assert (z['keys'].astype(str) == SHARED['keys']).all()
        assert (z['t'] == points.t.values).all()
        gaps = {}
        for mode, key in (('trained', 'on'), ('frozen', 'off')):
            ours_N, saved_N = check[mode, 1.], z[key]
            both_N = np.isfinite(ours_N) & np.isfinite(saved_N)
            gaps[mode] = {'largest difference': float(np.abs(ours_N - saved_N)[both_N].max()),
                          'points valued in one only': int((np.isfinite(ours_N) != np.isfinite(saved_N)).sum())}
    print('layer 32, last token, counted statistics, against the saved counted values:', gaps, flush=True)

    finite_N = np.all([np.isfinite(v_N) for cell in results.values() for v_N in cell.values()], 0)
    probs_P = np.unique(points.prompt_id.values)
    draws_RP = evaluate._bootstrap(probs_P)
    _, _, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, 'old'))
    before = {cell: mask_S for cell, mask_S in bins if cell.startswith('before')}
    before['before the answer, all distances'] = np.any(list(before.values()), 0)
    groups = {cell: (a_S[mask_S], b_S[mask_S]) for cell, mask_S in before.items()}
    table = {}
    for (layer, read, _), cell in results.items():
        for (mode, scale), values_N in cell.items():
            table[f'{mode} | layer {layers[layer]} | {reads[read]} | scale {scale}'] = ranks(values_N, groups, probs_P, draws_RP)
    Path(out_json).write_text(json.dumps({'check': gaps, 'points': int(finite_N.sum()), 'cells': table}, indent=1))

    pooled = 'before the answer, all distances'
    for mode in ('trained', 'frozen'):
        for scale in SCALES:
            print(f'\n{mode}, cosine scale {scale}: problem rank / within-try rank, all spans before the answer')
            print('| layer | ' + ' | '.join(reads) + ' |\n' + '|---' * (1 + len(reads)) + '|')
            for layer in layers:
                cells = [table[f'{mode} | layer {layer} | {read} | scale {scale}'] for read in reads]
                print(f'| {layer} | ' + ' | '.join(f"{c[pooled + ' | problem rank'][0]:.3f} / {c[pooled + ' | within-try rank'][0]:.3f}"
                                                  for c in cells) + ' |')


if __name__ == '__main__':
    main()
