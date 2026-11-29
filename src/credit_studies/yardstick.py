"""Rank predicted changes in value against changes measured from sampled continuations.
For a span from token positions a to b in one try (a sampled response), credit is V(b) - V(a).
The measured value at each endpoint is the fraction of continuations graded correct. All entries share finite endpoints.

For problem rank, rank predicted and measured changes separately within each eligible problem and correlate the ranks.
For within-try rank, compute one correlation per eligible try and average those correlations equally within the problem.
Both scores weight problems by their eligible span counts.
Tied changes receive average ranks. A constant prediction scores zero where the measured change varies.

Usage: python -m credit_studies.yardstick OUT_JSON {old,comp} [BASELINES] NAME=VALUES_NPZ[:KEY] ...
Use old for development problems or comp for competition problems. KEY defaults to on.
BASELINES lists comma-separated entry names and defaults to the first entry.
Old-set spans connect points four scored positions apart within a try. Comp spans pair rows one or four positions
apart in token order. These span 256 or 1,024 tokens on a complete grid. Missing grid points can make them longer.
Each distance band needs at least ten spans with shared finite endpoints. OUT_JSON reports ranks, counts and paired
differences by span group, including a cell pooling the eligible pre-answer bands.
The reference ranks changes from the first half of the continuations against changes from the second half. An empty
eligible set gives a null rank and interval. The 95% intervals resample whole problems.

Dimensions: N points, S spans, P problems, R resamples, C continuations.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from credit import evaluate
from credit.data import score_points

LEVELS = ('problem rank', 'within-try rank')


def per_problem(dp_S, dy_S, prob_S, try_S=None):
    """Return each problem's rank and eligible span count, averaging response ranks when try_S is supplied.
    Groups need at least three spans with varying measured changes. Constant predictions score zero.
    """
    per = {}
    for p in np.unique(prob_S):
        of_problem_S = prob_S == p
        groups = [of_problem_S] if try_S is None else [of_problem_S & (try_S == t) for t in np.unique(try_S[of_problem_S])]
        eligible = [g_S for g_S in groups if g_S.sum() >= 3 and np.ptp(dy_S[g_S]) > 0]
        ranks = [(spearmanr(dp_S[g_S], dy_S[g_S])[0] if np.ptp(dp_S[g_S]) > 0 else 0., int(g_S.sum()))
                 for g_S in eligible]
        if ranks:
            per[p] = (float(np.mean([rank for rank, _ in ranks])), sum(count for _, count in ranks))
    return per


def summary(per, probs_P, draws_RP):
    """Weight each problem's rank by its eligible span count. Resample the full problem panel for the 95% interval.
    A draw with no eligible spans scores zero. If the original group has no eligible problem, return null for both
    the rank and its interval.
    """
    if not per:
        return {'rank': None, 'ci95': None, 'problems': 0, 'spans': 0}
    rho_P = np.array([per.get(p, (0., 0))[0] for p in probs_P])
    count_P = np.array([per.get(p, (0., 0))[1] for p in probs_P], float)
    boot_R = (rho_P[draws_RP] * count_P[draws_RP]).sum(1) / np.maximum(count_P[draws_RP].sum(1), 1)
    return {'rank': round(float((rho_P * count_P).sum() / max(count_P.sum(), 1)), 4), 'ci95': evaluate._q95(boot_R),
            'problems': len(per), 'spans': int(count_P.sum())}


def cell_report(reads, baselines, prob_S, try_S, probs_P, draws_RP):
    """Compare each prediction with its baselines on shared problems, using the same problem resamples."""
    out = {}
    for level, tries in zip(LEVELS, (None, try_S)):
        per = {name: per_problem(dp_S, dy_S, prob_S, tries) for name, (dp_S, dy_S) in reads.items()}
        block = {name: summary(per[name], probs_P, draws_RP) for name in reads}
        pairs = [(name, base) for base in baselines for name in reads
                 if name != base and not name.startswith('reference') and per[name] and per[base]]
        for name, base in pairs:
            difference, delta_R, shared = evaluate.paired_shared(per[name], per[base], probs_P, draws_RP)
            block[f'{name} minus {base}'] = {'mean': round(difference, 4), 'ci95': evaluate._q95(delta_R),
                                             'shared problems': shared}
        out[level] = block
    return out


def saved_values(spec, keys_N, t_N):
    """Read KEY (default 'on') after checking that response IDs and token positions match in order."""
    path, _, key = spec.partition(':')
    with np.load(path, allow_pickle=True) as z:
        assert (z['keys'].astype(str) == keys_N).all()
        assert (z['t'] == t_N).all()
        return z[key or 'on'].astype(float)


def main():
    out_json, which = Path(sys.argv[1]), sys.argv[2]
    entries = [a.split('=', 1) for a in sys.argv[3:] if '=' in a]
    named = [a for a in sys.argv[3:] if '=' not in a]
    baselines = named[0].split(',') if named else [entries[0][0]]
    assert set(baselines) <= {name for name, _ in entries}, baselines
    points, _ = score_points(which)
    keys_N, t_N = points.trace_id.values.astype(str), points.t.values
    values = {name: saved_values(spec, keys_N, t_N) for name, spec in entries}
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    y_N, prob_N = points.v.values, points.prompt_id.values
    grades_NC = np.stack(points.v_out.values) == 1
    half = grades_NC.shape[1] // 2
    first_half_N, second_half_N = grades_NC[:, :half].mean(1), grades_NC[:, half:].mean(1)
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    out = {'set': which, 'points': int(len(points)), 'continuations per point': int(grades_NC.shape[1]),
           'baselines': baselines}
    for _, label, a_S, b_S, bins in evaluate._span_groups(points, finite_N, which):
        before_S = np.any([mask_S for cell, mask_S in bins if cell.startswith('before')], 0)
        for cell, mask_S in bins + [('before the answer, all distances', before_S)]:
            sa_S, sb_S = a_S[mask_S], b_S[mask_S]
            reads = {name: (v_N[sb_S] - v_N[sa_S], y_N[sb_S] - y_N[sa_S]) for name, v_N in values.items()}
            reads['reference: continuation halves'] = (first_half_N[sb_S] - first_half_N[sa_S],
                                                       second_half_N[sb_S] - second_half_N[sa_S])
            out[f'{label} | {cell}'] = {'spans': int(mask_S.sum()),
                                        **cell_report(reads, baselines, prob_N[sa_S], keys_N[sa_S], probs_P, draws_RP)}
    out_json.write_text(json.dumps(out, indent=1))
    print(table(out, [cell for cell in out if isinstance(out[cell], dict) and 'before the answer' in cell]))


def table(out, cells):
    """Format ranks and paired differences for each selected group of spans."""
    lines = []
    for cell in cells:
        for level in LEVELS:
            block = out[cell][level]
            first = next(iter(block.values()))
            lines += [f'\n{cell} | {level} | {first["spans"]} eligible spans of {out[cell]["spans"]}, '
                      f'{first["problems"]} problems', '| entry | rank | ' +
                      ' | '.join(f'minus {base}' for base in out['baselines']) + ' |', '|---' * (2 + len(out['baselines'])) + '|']
            for name in [key for key in block if ' minus ' not in key]:
                gaps = [block.get(f'{name} minus {base}') for base in out['baselines']]
                cells_ = ['' if gap is None else f"{gap['mean']:+.3f} ({gap['ci95'][0]:+.3f} to {gap['ci95'][1]:+.3f})"
                          for gap in gaps]
                rank = 'unavailable' if block[name]['rank'] is None else f"{block[name]['rank']:.3f}"
                lines.append(f'| {name} | {rank} | ' + ' | '.join(cells_) + ' |')
    return '\n'.join(lines)


if __name__ == '__main__':
    main()
