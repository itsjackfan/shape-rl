"""Tonight's counted comparisons: each candidate against the same-seed self-prediction comparator (pinned kernels).

Usage: PYTHONPATH=<repo>/src python night_analysis.py OUT_JSON

For every seed whose comparator and candidate are scored (anscat/adapter/eval_night/<tag>/score_comp.values.npz):
the counted paired rank (credit.evaluate.pair: competition set, 1,024-token spans ending more than 1,024 tokens before
the first answer, shared problems, 1,000 problem resamples), change size, the own / peer-mean / position split and the
coverage / identity split of the far value changes, each ranked on the pair's shared problems. Then the two seeds'
paired differences averaged, with the same problem resamples (problems are shared across seeds, so draws pair up).

Dimensions: N points, S spans, P problems, R resamples.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from credit import evaluate
from credit.data import score_points
from gain_split import ADAPTER, PARTS, READOUT0, Arm, per_problem, weighted
from swap_and_coverage import coverage_and_grade

EVAL, RUNS = ADAPTER / 'eval_night', ADAPTER / 'runs_night'
SEEDS = {1: ('night_spr1_s1', ['night_coverage', 'night_latent', 'night_reach']),
         2: ('night_spr_s2', ['night_coverage_s2', 'night_latent_s2'])}
FAR = 'before, ends > 1,024 tokens before'


def split_parts(arm, a_S, b_S, unseen):
    """Rows: the PARTS of credit's three-mover split, then coverage and identity."""
    parts_FS = arm.parts(a_S, b_S)
    qa, ga = map(np.array, zip(*(coverage_and_grade(arm, n) for n in a_S)))
    qb, gb = map(np.array, zip(*(coverage_and_grade(arm, n) for n in b_S)))
    coverage_S = ((ga + gb) / 2 - unseen) * (qb - qa)
    identity_S = (qa + qb) / 2 * (gb - ga)
    return np.vstack([parts_FS, coverage_S, identity_S])


def main():
    out_json = Path(sys.argv[1])
    points, meta = score_points('comp')
    readout = torch.load(READOUT0, weights_only=False)
    unseen = float(readout['unm_grade'])
    y_N, prob_N = points.v.values, points.prompt_id.values
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    names = PARTS + ['coverage', 'identity']
    out, boots = {}, {}
    for seed, (base, candidates) in SEEDS.items():
        if not (EVAL / base / 'score_comp.values.npz').exists():
            continue
        arms = {base: Arm(base, 'on', points, meta, readout, EVAL, RUNS / base / 'best.pt')}
        for cand in candidates:
            if not (EVAL / cand / 'score_comp.values.npz').exists():
                continue
            evaluate.pair(EVAL / cand / 'score_comp.values.npz', EVAL / base / 'score_comp.values.npz',
                          EVAL / f'pair_{cand}_vs_{base}.json')
            arms[cand] = Arm(cand, 'on', points, meta, readout, EVAL, RUNS / cand / 'best.pt')
            values = {s: arms[s].values() for s in (cand, base)}
            finite_N = np.isfinite(values[cand]) & np.isfinite(values[base])
            _, _, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, 'comp'))
            mask_S = dict(bins)[FAR]
            sa_S, sb_S = a_S[mask_S], b_S[mask_S]
            dy_S, prob_S = y_N[sb_S] - y_N[sa_S], prob_N[sa_S]
            totals = {s: evaluate.change_score(values[s], y_N, prob_N, sa_S, sb_S)[2] for s in (cand, base)}
            shared = set(totals[cand]) & set(totals[base])
            cell = {'spans': int(mask_S.sum()), 'shared problems': len(shared)}
            ranks = {}
            for s in (cand, base):
                rows_FS = split_parts(arms[s], sa_S, sb_S, unseen)
                for name, d_S in zip(names, rows_FS):
                    per, _ = per_problem(d_S, dy_S, prob_S, shared)
                    ranks[s, name] = weighted(per, probs_P, draws_RP)
                dp_S = values[s][sb_S] - values[s][sa_S]
                cell[f'{s} change size (root mean square)'] = round(float(np.sqrt((dp_S ** 2).mean())), 5)
            for name in names:
                delta_R = ranks[cand, name][1] - ranks[base, name][1]
                boots[seed, cand.replace('_s2', ''), name] = (ranks[cand, name][0] - ranks[base, name][0], delta_R)
                cell[name] = {'candidate': round(ranks[cand, name][0], 4), 'comparator': round(ranks[base, name][0], 4),
                              'candidate minus comparator': round(ranks[cand, name][0] - ranks[base, name][0], 4),
                              'ci95': evaluate._q95(delta_R)}
            out[f'seed {seed}: {cand} vs {base}'] = cell
            print(f'seed {seed} {cand}: ' + json.dumps({n: cell[n]['candidate minus comparator'] for n in names}),
                  flush=True)
    for cand in ('night_coverage', 'night_latent'):
        keyed = [boots.get((seed, cand, 'total')) for seed in (1, 2)]
        if all(k is not None for k in keyed):
            out[f'{cand}: mean of the two seeds, total'] = {
                'candidate minus comparator': round((keyed[0][0] + keyed[1][0]) / 2, 4),
                'ci95': evaluate._q95((keyed[0][1] + keyed[1][1]) / 2)}
    out_json.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
