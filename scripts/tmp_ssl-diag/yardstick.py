"""Development yardstick: problem-level and within-try change ranks of saved values, with paired differences.

Usage: PYTHONPATH=<repo>/src python yardstick.py OUT_JSON {old,comp} [BASELINES] NAME=VALUES_NPZ[:KEY] ...

VALUES_NPZ is a score_<set>.values.npz of credit.evaluate (KEY defaults to "on"). For every span cell of
credit.evaluate, and for all spans:
    problem rank     within each problem, the Spearman rank between predicted and measured value changes over its
                     spans (the counted statistic, credit.evaluate.change_score);
    within-try rank  the same inside each try with at least 3 spans, averaged over the problem's tries: which stretch
                     of one try gets credit.
A problem (or try) is eligible when it has at least 3 spans and its MEASURED change varies; a prediction that is
constant there ranks 0 (no ordering), so every entry is ranked on the same tries and problems with the same weights
(Codex's review, 2026-11-26; credit.evaluate.change_score drops such problems instead, which differs only where a
prediction is constant). A cell without an eligible try reports no rank. Problems are weighted by their spans;
intervals resample problems (credit.evaluate._bootstrap). Every entry is compared with each baseline. BASELINES is a comma-separated list of entry names (default:
the first entry); list the same-seed comparator AND the best earlier run, so that a lead over a weak baseline is never
read as a gain (Kaden, 2026-11-26). One extra cell pools the three before-the-answer cells (no span
that contains or follows the answer). Reference row: the changes measured by the first half of the
sampled continuations ranked against the second half's (the yardstick's own agreement).
The old set is the tuning yardstick (decision of 2026-11-26); the competition set is scored once per tuned arm.

Dimensions: N points, S spans, P problems, R resamples.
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
    """{problem: (rank, spans)}; with try_S, the mean over the problem's tries of each try's own rank."""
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
    if not per:
        return {'rank': None, 'ci95': None, 'problems': 0, 'spans': 0}
    rho_P = np.array([per.get(p, (0., 0))[0] for p in probs_P])
    count_P = np.array([per.get(p, (0., 0))[1] for p in probs_P], float)
    boot_R = (rho_P[draws_RP] * count_P[draws_RP]).sum(1) / np.maximum(count_P[draws_RP].sum(1), 1)
    return {'rank': round(float((rho_P * count_P).sum() / max(count_P.sum(), 1)), 4), 'ci95': evaluate._q95(boot_R),
            'problems': len(per), 'spans': int(count_P.sum())}


def cell_report(reads, baselines, prob_S, try_S, probs_P, draws_RP):
    """reads: name -> (predicted change, measured change) per span; every read is paired with each baseline."""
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
    """The values of one VALUES_NPZ[:KEY] entry, checked against the order of the points."""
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
    """Markdown rows per entry: its rank and its difference from each baseline, for both levels of the given cells."""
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
