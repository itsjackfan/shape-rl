"""Rank far 1,024-token spans WITHIN each try (not across tries of a problem): which stretch of one try gets credit.

Usage: PYTHONPATH=<repo>/src python within_try.py OUT_JSON NAME=VALUES_NPZ[:KEY] ...

For each try with at least 3 far spans and varying measured change, the Spearman rank between predicted and measured
value change; problems weighted by their eligible spans, averaged over tries within a problem; problems resampled
(credit.evaluate._bootstrap draws). Paired differences against the first entry use the same draws.
Reference row: the same statistic for the changes measured by continuations 1-4 ranked against those of continuations
5-8 (the yardstick's own within-try agreement). This statistic was defined after the competition scores were seen.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from credit import evaluate
from credit.data import comp_points


def main():
    out_json, entries = Path(sys.argv[1]), [a.split('=', 1) for a in sys.argv[2:]]
    points = comp_points()
    y_N, prob_N, trace_N = points.v.values, points.prompt_id.values, points.trace_id.values
    values = {}
    for name, spec in entries:
        path, _, key = spec.partition(':')
        with np.load(path, allow_pickle=True) as z:
            assert (z['keys'].astype(str) == trace_N.astype(str)).all()
            values[name] = z[key or 'on'].astype(float)
    finite_N = np.all([np.isfinite(v) for v in values.values()], 0)
    _, _, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, 'comp'))
    mask_S = dict(bins)['before, ends > 1,024 tokens before']
    a_S, b_S = a_S[mask_S], b_S[mask_S]
    dy_S, try_S, prob_S = y_N[b_S] - y_N[a_S], trace_N[a_S], prob_N[a_S]
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    grades_NC = np.stack(points.v_out.values) == 1
    half_a_N, half_b_N = grades_NC[:, :4].mean(1), grades_NC[:, 4:].mean(1)
    out, boots = {}, {}
    reads = [(name, v_N[b_S] - v_N[a_S], dy_S) for name, v_N in values.items()]
    reads.append(('reference: continuations 1-4 against 5-8', half_a_N[b_S] - half_a_N[a_S], half_b_N[b_S] - half_b_N[a_S]))
    for name, dp_S, target_S in reads:
        per_problem = {}
        for t in np.unique(try_S):
            m = try_S == t
            if m.sum() >= 3 and np.ptp(target_S[m]) > 0 and np.ptp(dp_S[m]) > 0:
                per_problem.setdefault(prob_S[m][0], []).append((spearmanr(dp_S[m], target_S[m])[0], int(m.sum())))
        rho_P = np.array([np.mean([r for r, _ in per_problem[p]]) if p in per_problem else 0. for p in probs_P])
        n_P = np.array([sum(n for _, n in per_problem[p]) if p in per_problem else 0. for p in probs_P])
        boots[name] = (rho_P[draws_RP] * n_P[draws_RP]).sum(1) / np.maximum(n_P[draws_RP].sum(1), 1)
        point = float((rho_P * n_P).sum() / n_P.sum())
        out[name] = {'within-try rank': round(point, 4), 'ci95': evaluate._q95(boots[name]),
                     'tries': sum(len(v) for v in per_problem.values()), 'problems': len(per_problem)}
        boots[name] = (point, boots[name])
    first = entries[0][0]
    for name in values:
        if name != first and name in boots:
            out[f'{name} minus {first}'] = {'mean': round(boots[name][0] - boots[first][0], 4),
                                            'ci95': evaluate._q95(boots[name][1] - boots[first][1])}
    out_json.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
