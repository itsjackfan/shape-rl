"""Forecast gain of the adapter by distance to the answer, on training-sample and on held-out checking problems. (CPU)

Usage: python gain_by_distance.py ADAPTER_ROOT RUN_FOLDER[=LABEL] ...

RUN_FOLDER is relative to ADAPTER_ROOT (runs/spr, runs_night/night_spr1_s1, runs_iter/ext_spr_s1) and holds
points_{training,checking}_<update>.npz of credit.train: per evaluated point its problem, its distance bin (0: the
first answer starts within 256 tokens; 1: 257 to 1,024 tokens; 2: more than 1,024 tokens; credit.estimator.BINS) and
the answer cross-entropy with the adapter on and off. Per evaluation and bin the table gives the mean over problems of
each problem's mean (on minus off) over its points in that bin (nats; negative = the adapter forecasts better), so
problems count equally. "training" is the fixed sample of 100 TRAINING problems, "checking" the 200 held-out problems.
A gain that grows on the training sample but not on the checking problems may be specific to the trained problems;
a flat mean can also hide opposite changes on different kinds of point (coverage_forecast.py).

Dimensions: N points.
"""
import re
import sys
from pathlib import Path

import numpy as np

LABELS = ('all', '<=256', '257-1,024', '>1,024')


def gains(path):
    """[(equal-weight gain, problems)] for all points and for each distance bin."""
    with np.load(path) as z:
        prob_N, bins_N, gain_N = z['prob'], z['bins'], z['on'] - z['off']
    out = []
    for k in (None, 0, 1, 2):
        mask_N = np.ones(len(prob_N), bool) if k is None else bins_N == k
        per_problem = [gain_N[mask_N & (prob_N == p)].mean() for p in np.unique(prob_N[mask_N])]
        out.append((float(np.mean(per_problem)), len(per_problem)))
    return out


def update_of(path):
    return int(re.search(r'_(\d+)\.npz$', path.name).group(1))


def main():
    root = Path(sys.argv[1])
    header = ' | '.join(f'{kind}, {label}' for kind in ('training', 'checking') for label in LABELS)
    print(f'| run | update | {header} |\n' + '|---' * (2 + 2 * len(LABELS)) + '|')
    last = None
    for spec in sys.argv[2:]:
        run, _, label = spec.partition('=')
        for path in sorted((root / run).glob('points_training_*.npz'), key=update_of):
            last = path.with_name(path.name.replace('training', 'checking'))
            cells = [f'{gain:+.4f}' for file in (path, last) for gain, _ in gains(file)]
            print(f'| {label or run} | {update_of(path)} | ' + ' | '.join(cells) + ' |')
    if last is not None:
        counts = ', '.join(f'{label}: {n}' for label, (_, n) in zip(LABELS, gains(last)))
        print(f'\nchecking problems per bin in the last file ({counts})')


if __name__ == '__main__':
    main()
