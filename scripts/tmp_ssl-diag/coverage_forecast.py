"""Forecast gain of the adapter, split by whether another try of the problem ends on the same answer. (CPU)

Usage: PYTHONPATH=<repo>/src python coverage_forecast.py OUT_JSON ADAPTER_ROOT RUN_FOLDER[=LABEL] ...

RUN_FOLDER (relative to ADAPTER_ROOT) holds points_{training,checking}_<update>.npz of credit.train: per evaluated
point its problem, its row in the training pool, its distance bin (credit.estimator.BINS) and the answer cross-entropy
with the adapter on and off. The forecast's target at a point is the try's own answer category when another kept try
of the problem ends on that answer ("shared"), and the single unseen slot otherwise ("unique";
credit.estimator.group_terms). Per evaluation and distance bin, with problems weighted equally (the mean over problems
of each problem's mean over its points in the bin):
    gain            adapter on minus off, nats (negative = the adapter forecasts better);
    from shared, from unique   the two parts of that gain: each problem's sum over its shared (unique) points divided
                    by ALL its points in the bin, so the two parts add to the gain;
    within shared, within unique   the mean gain inside each kind, over the problems that have points of that kind;
    unique share    the share of points whose target is the unseen slot.
A check of Codex's split of 2026-11-26 (reviews/audit_2026-11-26/codex_explore8.md), which found that the extension's
far gain on held-out problems was the sum of a gain on shared answers and a loss on unique ones.

Dimensions: N points of one evaluation file, J kept tries of one problem.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

from credit.data import A_ROOT, pool
from credit.estimator import BINS


def unique_tries(data):
    """{try: True when no other kept try of its problem ends on the same answer}."""
    category_J, out = data.meta.cat.values, {}
    for problem in data.problems.values():
        tries_J = problem.try_rows_J
        for j in tries_J:
            out[int(j)] = not ((category_J[tries_J] == category_J[j]) & (tries_J != j)).any()
    return out


def split(path, data, unique):
    """{bin label: the statistics of the module docstring} for one evaluation file."""
    with np.load(path) as z:
        prob_N, rows_N, bins_N, gain_N = z['prob'], z['rows'], z['bins'], z['on'] - z['off']
    unique_N = np.array([unique[int(j)] for j in data.tri_N[rows_N]])
    out = {}
    for label, in_bin_N in [('all', np.ones(len(prob_N), bool)), *((BINS[k], bins_N == k) for k in range(3))]:
        parts = {'gain': [], 'from shared': [], 'from unique': [], 'within shared': [], 'within unique': []}
        for p in np.unique(prob_N[in_bin_N]):
            of_N = in_bin_N & (prob_N == p)
            parts['gain'].append(gain_N[of_N].mean())
            for kind, kind_N in (('shared', of_N & ~unique_N), ('unique', of_N & unique_N)):
                parts[f'from {kind}'].append(gain_N[kind_N].sum() / of_N.sum())
                if kind_N.any():
                    parts[f'within {kind}'].append(gain_N[kind_N].mean())
        out[label] = {key: round(float(np.mean(values)), 4) if values else None for key, values in parts.items()}
        out[label].update({'unique share': round(float(unique_N[in_bin_N].mean()), 3), 'problems': len(parts['gain']),
                           'problems with both kinds': sum(
                               1 for p in np.unique(prob_N[in_bin_N])
                               if len(set(unique_N[in_bin_N & (prob_N == p)])) == 2)})
    return out


def main():
    out_json, root = Path(sys.argv[1]), Path(sys.argv[2])
    data = pool(A_ROOT / 'cache_cue')
    unique, report = unique_tries(data), {}
    labels = ('all', *BINS)
    print('| run | update | sample | ' + ' | '.join(f'{b}: gain = from shared + from unique (unique share)' for b in labels) + ' |')
    print('|---' * (3 + len(labels)) + '|')
    for spec in sys.argv[3:]:
        run, _, label = spec.partition('=')
        for path in sorted((root / run).glob('points_*.npz'), key=lambda f: (int(re.search(r'_(\d+)\.npz$', f.name).group(1)), f.name)):
            kind, update = path.stem.split('_')[1:]
            rows = split(path, data, unique)
            report[f'{label or run} | {update} | {kind}'] = rows
            cells = [f"{rows[b]['gain']:+.4f} = {rows[b]['from shared']:+.4f} {rows[b]['from unique']:+.4f} ({rows[b]['unique share']:.2f})"
                     for b in labels]
            print(f'| {label or run} | {update} | {kind} | ' + ' | '.join(cells) + ' |', flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
