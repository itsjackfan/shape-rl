"""Held-out check of future cue-state prediction: on checking problems, does the arm's predictor beat copying the
current projection, and does copying beat a later projection taken from another try?

Usage: FLA_DIR=... PYTHONPATH=<repo>/src python latent_heldout.py CHECKPOINT OUT_JSON [--problems 60]

Reads every try of each checking problem through the checkpoint's cue adapter, projects the centred cue states as in
training (credit.estimator.LatentPredictor, fixed R; A from the checkpoint, or zero for an arm without the predictor),
and scores each loss point against the same try's later loss points within 1,280 tokens: 1 - cos(prediction, later),
1 - cos(current, later) (copy), and 1 - cos(current, another try's projection at the same later position) (swap).
Intervals resample problems (1,000 draws). Target dispersion: mean cosine between projections of different tries at
one position.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, load_tries, pool
from credit.encoder import Encoder
from credit.estimator import STEP, LatentPredictor, Pass, PassResult, centred_points
from credit.train import _Order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('checkpoint', type=Path)
    ap.add_argument('out_json', type=Path)
    ap.add_argument('--problems', type=int, default=60)
    ap.add_argument('--horizon', type=int, default=5)
    args = ap.parse_args()
    data = pool(A_ROOT / 'cache_cue')
    r0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    saved = torch.load(args.checkpoint, weights_only=False, map_location='cpu')
    encoder = Encoder(r=16, alpha=16, dev='cuda:0')
    encoder.load_state_dict(saved)
    stats = [torch.tensor(np.asarray(r0[k], np.float32), device='cuda:0') for k in ('xmu', 'xsd', 'amu', 'asd')]
    latent = LatentPredictor(len(stats[0])).to('cuda:0')
    if saved.get('aux') is not None and 'A' in saved['aux']:
        latent.load_state_dict(saved['aux'])
    held = sorted(p for p, v in data.problems.items() if v.split != 'train')
    problems = _Order._sample(held, 200, 1234)[:args.problems]
    prompts = sorted(set(data.meta.prompt_id.values[np.isin(data.pcode_J, problems)]))
    ps = Pass(data, encoder, load_tries(prompts, set(data.meta.source.values)), 'adapted', *stats)
    rows_out, dispersion = [], []
    with torch.no_grad():
        for p in problems:
            problem = data.problems[p]
            on, _ = ps._read(problem.try_rows_J, problem.groups, False, True, False, PassResult())
            z_of = {}
            for t in sorted(problem.groups):
                group = problem.groups[t]
                ids = [int(data.tri_N[r]) for r in group.rows_N]
                states = encoder.cue([(on[i], t) for i in ids], adapter='cue').float()
                z = latent.project(centred_points(states, *stats[:2]))
                if len(ids) > 1:
                    cos = z @ z.T
                    dispersion.append(float((cos.sum() - cos.diagonal().sum()) / (len(ids) * (len(ids) - 1))))
                for k, (i, loss) in enumerate(zip(ids, group.loss_N)):
                    if loss:
                        z_of[i, t] = z[k]
            for (i, t), z in z_of.items():
                later = [(u, z_of[i, u]) for u in range(t + STEP, t + (args.horizon + 1) * STEP, STEP) if (i, u) in z_of]
                if not later:
                    continue
                predicted = latent.predict(z[None])[0]
                swaps = [z_of[j, u] for u, _ in later for j in {jj for jj, uu in z_of if uu == u and jj != i}]
                rows_out.append((p, float(np.mean([1 - float(predicted @ zl) for _, zl in later])),
                                 float(np.mean([1 - float(z @ zl) for _, zl in later])),
                                 float(np.mean([1 - float(z @ zs) for zs in swaps])) if swaps else np.nan))
    frame = pd.DataFrame(rows_out, columns=['problem', 'predict', 'copied', 'swapped'])
    frame.to_parquet(args.out_json.with_suffix('.rows.parquet'))
    probs_P = np.unique(frame.problem)
    index_N = np.searchsorted(probs_P, frame.problem)
    draws_RP = np.random.default_rng(0).integers(len(probs_P), size=(1000, len(probs_P)))

    def mean_ci(x_N):
        keep_N = np.isfinite(x_N)
        sums = np.bincount(index_N[keep_N], weights=x_N[keep_N], minlength=len(probs_P))
        counts = np.bincount(index_N[keep_N], minlength=len(probs_P)).astype(float)
        boot_R = sums[draws_RP].sum(1) / np.maximum(counts[draws_RP].sum(1), 1)
        return {'mean': round(float(x_N[keep_N].mean()), 5),
                'ci95': [round(float(np.percentile(boot_R, q)), 5) for q in (2.5, 97.5)]}

    out = {'checkpoint': str(args.checkpoint), 'problems': int(len(probs_P)), 'points': int(len(frame)),
           'predict': mean_ci(frame['predict'].values), 'copy': mean_ci(frame['copied'].values),
           'swap': mean_ci(frame['swapped'].values),
           'predict minus copy': mean_ci((frame['predict'] - frame['copied']).values),
           'copy minus swap': mean_ci((frame['copied'] - frame['swapped']).values),
           'mean cosine between tries at one position': round(float(np.mean(dispersion)), 4)}
    args.out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1), flush=True)


if __name__ == '__main__':
    main()
