"""Compare the training order and loss divisor with a reference implementation on the full and half training pools.
For two seeds, check the selected problem at every rank of 1,800 four-rank updates.

Usage: python -m credit_studies.reader_checks.order_check OLD_SRC OUT_JSON
OLD_SRC supplies the reference training module. The sibling .reference.json stores its schedules and normalizations.
OUT_JSON gives updates per pass and the minimum, 10th percentile, median, 90th percentile and maximum number of loss
points per update over the first 900 updates for each schedule.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from credit.data import A_ROOT, pool
from credit.train import _Order, parser

WORLD, UPDATES = 4, 1800
CASES = [(seed, fraction) for seed in (1, 2) for fraction in (1., .5)]


def arguments(seed, fraction):
    argv = ['train', 'cache', 'out', '--seed', str(seed), '--max-updates', str(UPDATES), '--train-fraction', str(fraction)]
    return parser().parse_args(argv)


def schedule(order):
    return [[order.problem(u, r) for r in range(WORLD)] for u in range(UPDATES)]


def dump(out_json):
    """Write the schedule and loss divisor computed by the training module on the current import path."""
    data, out = pool(A_ROOT / 'cache_cue'), {}
    for seed, fraction in CASES:
        order = _Order(data, arguments(seed, fraction), WORLD)
        out[f'{seed} {fraction}'] = {'schedule': schedule(order), 'norm': order.norm, 'per_pass': order.per_pass}
    Path(out_json).write_text(json.dumps(out))


def main():
    if sys.argv[1] == 'dump':
        return dump(sys.argv[2])
    old_src, out_json = sys.argv[1], Path(sys.argv[2])
    reference_json = out_json.with_suffix('.reference.json')
    subprocess.run([sys.executable, __file__, 'dump', str(reference_json)], check=True,
                   env={**os.environ, 'PYTHONPATH': old_src})
    reference = json.loads(reference_json.read_text())
    data, report = pool(A_ROOT / 'cache_cue'), {}
    points = {p: v.loss_points for p, v in data.problems.items()}
    for seed, fraction in CASES:
        before = reference[f'{seed} {fraction}']
        plain = before['schedule']
        default = _Order(data, arguments(seed, fraction), WORLD)
        assert schedule(default) == plain, 'the default schedule changed'
        assert default.per_pass == before['per_pass']
        assert default.norm == before['norm'], 'the default divisor changed'

        counts = [sum(points[p] for p in update) for update in plain[:900]]
        spread = {'default': [int(np.percentile(counts, q)) for q in (0, 10, 50, 90, 100)]}
        report[f'seed {seed}, fraction {fraction}'] = {
            'updates per pass': default.per_pass,
            'loss points per update in the first 900 (min, 10%, median, 90%, max)': spread}
        print(seed, fraction, spread, flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
