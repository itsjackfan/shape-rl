"""Two reads of saved competition states: a readout-number swap between arms, and a coverage / identity split.

Usage: PYTHONPATH=<repo>/src python swap_and_coverage.py OUT_JSON

Swap: score each arm's saved states with the other arm's five readout numbers (references and states unchanged). If
the self-prediction lead follows the states, it stays; if it follows the numbers, it moves.
Coverage / identity: the value is V = g_U + q (g - g_U), with q the forecast's probability of the other tries' answers
and g the expected grade given one of them; across a span, dV = (mean g - g_U) dq + (mean q) dg exactly. Each part is
ranked with the counted rule on the pair's shared problems.

Dimensions: N points, S spans, C candidate answers.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from credit import evaluate
from credit.data import score_points
from credit.estimator import Readout
from gain_split import READOUT0, Arm, per_problem, weighted

PAIRS = [('spr1_s1', 'adapted_s1', 'seed 1, fixed end weight'), ('spr', 'adapted', 'seed 0'),
         ('spr_s1', 'adapted_s1', 'seed 1, original end weight')]


def coverage_and_grade(arm, n):
    """(q, g) at row n under the arm's own readout: bank probability and expected grade given the bank."""
    centered_AD, categories_A, grades_A = arm.contexts[arm.context_N[n]]
    x_D = arm.own_ND[n] - arm.centre_ND[n]
    cosine_A = (centered_AD @ x_D) / (np.linalg.norm(centered_AD, axis=1) * np.linalg.norm(x_D) + 1e-9)
    cands = sorted(set(categories_A))
    scores_C = np.array([cosine_A[categories_A == c].mean() for c in cands])
    count_C = np.array([(categories_A == c).sum() for c in cands], float)
    grade_C = np.array([grades_A[categories_A == c].mean() for c in cands])
    unseen = None
    if arm.handle is not None:
        direction_D = np.asarray(arm.handle['direction'], np.float32)
        unseen = (np.asarray(arm.handle['unseen']),
                  float(x_D @ direction_D / (np.linalg.norm(x_D) * np.linalg.norm(direction_D) + 1e-9)))
    logits_C = Readout.numpy_logits(arm.q_Q, scores_C, count_C, np.log1p(arm.t_N[n] / 256), unseen)
    p_C = np.exp(logits_C - logits_C.max())
    p_C /= p_C.sum()
    q = 1 - p_C[-1]
    return q, float(p_C[:-1] @ grade_C) / q


def main():
    out_json = Path(sys.argv[1])
    points, meta = score_points('comp')
    readout = torch.load(READOUT0, weights_only=False)
    y_N, prob_N = points.v.values, points.prompt_id.values
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    unseen = float(readout['unm_grade'])
    out = {}
    for a, b, label in PAIRS:
        arms = {s: Arm(s, 'on', points, meta, readout) for s in (a, b)}
        q_of = {s: arms[s].q_Q.copy() for s in (a, b)}
        finite_N = np.isfinite(arms[a].values()) & np.isfinite(arms[b].values())
        _, span_label, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, 'comp'))
        mask_S = dict(bins)['before, ends > 1,024 tokens before']
        sa_S, sb_S = a_S[mask_S], b_S[mask_S]
        dy_S, prob_S = y_N[sb_S] - y_N[sa_S], prob_N[sa_S]
        reads = {}
        for states, numbers in ((a, a), (b, b), (a, b), (b, a)):
            arms[states].q_Q = q_of[numbers]
            v_N = arms[states].values()
            reads[f'{states} states, {numbers} numbers'] = evaluate.change_score(v_N, y_N, prob_N, sa_S, sb_S)[2]
            arms[states].q_Q = q_of[states]
        shared = set.intersection(*(set(per) for per in reads.values()))
        ranks = {k: weighted({p: per[p] for p in shared}, probs_P, draws_RP) for k, per in reads.items()}
        cell = {'spans': int(mask_S.sum()), 'shared problems': len(shared),
                'swap': {k: {'rank': round(r, 4), 'ci95': evaluate._q95(boot)} for k, (r, boot) in ranks.items()}}
        for x, y in ((f'{a} states, {a} numbers', f'{b} states, {b} numbers'),
                     (f'{a} states, {b} numbers', f'{b} states, {b} numbers'),
                     (f'{a} states, {a} numbers', f'{a} states, {b} numbers'),
                     (f'{b} states, {a} numbers', f'{b} states, {b} numbers')):
            cell['swap'][f'{x} minus {y}'] = {'mean': round(ranks[x][0] - ranks[y][0], 4),
                                             'ci95': evaluate._q95(ranks[x][1] - ranks[y][1])}
        parts, boots, point = {}, {}, {}
        for s in (a, b):
            qa, ga = map(np.array, zip(*(coverage_and_grade(arms[s], n) for n in sa_S)))
            qb, gb = map(np.array, zip(*(coverage_and_grade(arms[s], n) for n in sb_S)))
            total_S = (unseen + qb * (gb - unseen)) - (unseen + qa * (ga - unseen))
            coverage_S = ((ga + gb) / 2 - unseen) * (qb - qa)
            identity_S = (qa + qb) / 2 * (gb - ga)
            assert np.allclose(coverage_S + identity_S, total_S, atol=1e-9)
            for name, d_S in (('total', total_S), ('coverage', coverage_S), ('identity', identity_S)):
                per, _ = per_problem(d_S, dy_S, prob_S, shared)
                r, boots[s, name] = weighted(per, probs_P, draws_RP)
                point[s, name] = r
                parts[f'{s} {name}'] = {'rank': round(r, 4), 'ci95': evaluate._q95(boots[s, name]),
                                        'mean square': round(float((d_S ** 2).mean()), 7)}
        for name in ('total', 'coverage', 'identity'):
            delta_R = boots[a, name] - boots[b, name]
            parts[f'{name}: {a} minus {b}'] = {'mean': round(point[a, name] - point[b, name], 4),
                                               'ci95': evaluate._q95(delta_R)}
        cell['coverage and identity'] = parts
        out[label] = cell
        print(label, json.dumps(cell, indent=1), flush=True)
        out_json.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
