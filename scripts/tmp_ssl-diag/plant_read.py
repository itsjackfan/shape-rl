"""Read the planted-marker control from saved checking points: did the arm learn the prompt marker on new problems?

Usage: PYTHONPATH=<repo>/src python plant_read.py RUN_DIR OUT_JSON [--frac 0.5 --acc 0.75]

The marker (credit.data.plant_marks, seed 777) tells, with 75% reliability, whether another try reached the same
answer. Reading (as in the 2026-11-20 control): far checking points, adapter-on minus adapter-off loss on marked tries
minus the same on unmarked tries; problems resampled with both groups in each draw. Negative with an interval below
zero means the recipe learned the marker and it transferred. Also split by the marker's claim and by the target kind.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from credit.data import A_ROOT, pool, plant_marks


def contrast(delta_N, group_N, prob_N, draws_RP, probs_P):
    """mean(delta | group) - mean(delta | not group), with problem-resampled 95% interval."""
    index_N = np.searchsorted(probs_P, prob_N)
    sums = {g: np.bincount(index_N, weights=delta_N * (group_N == g), minlength=len(probs_P)) for g in (True, False)}
    counts = {g: np.bincount(index_N, weights=(group_N == g).astype(float), minlength=len(probs_P)) for g in (True, False)}
    point = delta_N[group_N].mean() - delta_N[~group_N].mean()
    boot_R = (sums[True][draws_RP].sum(1) / np.maximum(counts[True][draws_RP].sum(1), 1)
              - sums[False][draws_RP].sum(1) / np.maximum(counts[False][draws_RP].sum(1), 1))
    return {'difference': round(float(point), 5), 'ci95': [round(float(np.percentile(boot_R, q)), 5) for q in (2.5, 97.5)],
            'points in group': int(group_N.sum()), 'points outside': int((~group_N).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run_dir', type=Path)
    ap.add_argument('out_json', type=Path)
    ap.add_argument('--frac', type=float, default=0.5)
    ap.add_argument('--acc', type=float, default=0.75)
    args = ap.parse_args()
    data = pool(A_ROOT / 'cache_cue')
    marks = plant_marks(data, args.frac, args.acc)
    kept_J = np.flatnonzero(data.kept_J)
    pairs, counts = np.unique(np.stack([data.pcode_J[kept_J], data.meta.cat.values[kept_J]]), axis=1, return_counts=True)
    kept_count = dict(zip(map(tuple, pairs.T.tolist()), counts.tolist()))  # kept tries per (problem, answer)
    out = {}
    for path in sorted(args.run_dir.glob('points_checking_*.npz'), key=lambda p: int(p.stem.rsplit('_', 1)[1])):
        z = np.load(path)
        far_N = z['bins'] == 2
        rows_N, prob_N = z['rows'][far_N], z['prob'][far_N]
        delta_N = (z['on'] - z['off'])[far_N]
        tries_N = data.tri_N[rows_N]
        marked_N = np.array([int(j) in marks for j in tries_N])
        claim_unseen_N = np.array([marks.get(int(j), -1) == 0 for j in tries_N])
        unseen_target_N = np.array([kept_count[(data.pcode_J[j], data.meta.cat.values[j])] <= 1 for j in tries_N])
        probs_P = np.unique(prob_N)
        draws_RP = np.random.default_rng(0).integers(len(probs_P), size=(1000, len(probs_P)))
        cell = {'far points': int(far_N.sum()), 'problems': int(len(probs_P)),
                'marked minus unmarked': contrast(delta_N, marked_N, prob_N, draws_RP, probs_P)}
        for name, keep_N in (('unseen targets', unseen_target_N), ('targets another try reached', ~unseen_target_N)):
            cell[f'marked minus unmarked, {name}'] = contrast(delta_N[keep_N], marked_N[keep_N], prob_N[keep_N],
                                                             draws_RP, probs_P)
        cell['marker says unseen minus unmarked'] = contrast(delta_N[claim_unseen_N | ~marked_N],
                                                             claim_unseen_N[claim_unseen_N | ~marked_N],
                                                             prob_N[claim_unseen_N | ~marked_N], draws_RP, probs_P)
        claim_reached_N = np.array([marks.get(int(j), -1) == 1 for j in tries_N])
        for kind, keep_N, claim_N in (('unseen targets: marker says unseen', unseen_target_N, claim_unseen_N),
                                      ('unseen targets: marker says reached', unseen_target_N, claim_reached_N),
                                      ('reached targets: marker says reached', ~unseen_target_N, claim_reached_N),
                                      ('reached targets: marker says unseen', ~unseen_target_N, claim_unseen_N)):
            group_N = keep_N & (claim_N | ~marked_N)  # one target kind; this claim against unmarked tries
            cell[f'{kind}, minus unmarked'] = contrast(delta_N[group_N], claim_N[group_N], prob_N[group_N],
                                                      draws_RP, probs_P)
        out[path.stem] = cell
        print(path.stem, json.dumps(cell), flush=True)
    args.out_json.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
