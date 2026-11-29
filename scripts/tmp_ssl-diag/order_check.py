"""Does the changed problem schedule of credit.train leave the default order untouched? (CPU; loads the training pool)

Usage: PYTHONPATH=<repo>/src python order_check.py OLD_SRC OUT_JSON

OLD_SRC is the src folder of a code snapshot from before the change (its credit.train gives the reference schedule).
For seeds 1 and 2, the full pool and half of it, 1,800 updates and four ranks:
    default      the new code without flags must give the same problem for every (update, rank) and the same divisor;
    mixed        with --mixed-lengths every pass must hold the same problems the same number of times as the default
                 pass (also the partial last pass), and the loss points per update are compared (min, median, max);
    loss power   with --loss-power 1 the divisor must equal the default one exactly; with 0 it is the problem's count.
"""
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from credit.data import A_ROOT, pool
from credit.train import _Order, parser

WORLD, UPDATES = 4, 1800
CASES = [(seed, fraction) for seed in (1, 2) for fraction in (1., .5)]


def arguments(seed, fraction, extra=()):
    argv = ['train', 'cache', 'out', '--seed', str(seed), '--max-updates', str(UPDATES), '--train-fraction', str(fraction), *extra]
    return parser().parse_args(argv)


def schedule(order):
    return [[order.problem(u, r) for r in range(WORLD)] for u in range(UPDATES)]


def dump(out_json):
    """The default schedule and divisor of whatever credit.train is on the path (run with the old source)."""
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
        assert all(default.divisor(p) == before['norm'] for update in plain[:50] for p in update), 'the default divisor changed'

        mixed = schedule(_Order(data, arguments(seed, fraction, ['--mixed-lengths']), WORLD))
        for start in range(0, UPDATES, default.per_pass):
            end = start + default.per_pass
            same = Counter(p for u in plain[start:end] for p in u) == Counter(p for u in mixed[start:end] for p in u)
            assert same, f'the pass that starts at update {start} holds other problems'
        one = _Order(data, arguments(seed, fraction, ['--loss-power', '1']), WORLD)
        zero = _Order(data, arguments(seed, fraction, ['--loss-power', '0']), WORLD)
        assert all(one.divisor(p) == before['norm'] for p in plain[0])
        assert all(np.isclose(zero.divisor(p), points[p]) for p in plain[0])
        spread = {name: [int(np.percentile([sum(points[p] for p in u) for u in rows[:900]], q)) for q in (0, 10, 50, 90, 100)]
                  for name, rows in (('default', plain), ('mixed', mixed))}
        report[f'seed {seed}, fraction {fraction}'] = {
            'updates per pass': default.per_pass,
            'loss points per update in the first 900 (min, 10%, median, 90%, max)': spread}
        print(seed, fraction, spread, flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
