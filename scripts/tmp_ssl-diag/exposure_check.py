"""Does the adapter's forecast gain on training problems depend on having trained on them? (CPU)

Usage: PYTHONPATH=<repo>/src python exposure_check.py OUT_JSON RUN_FOLDER [RUN_FOLDER ...]

Each run's log holds, at updates 250 / 500 / 750 / 900, the answer cross-entropy with the adapter on and off on a
fixed sample of 100 TRAINING problems (points_training_<update>.npz). One pass over the 2,181 training problems takes
546 updates of 4 problems, so at update 250 about half of that sample has not been trained on yet, and at update 500
a few have not. The problem order is rebuilt from the run's seed (credit.train._Order.problem). Per evaluation, the
sample's problems are grouped by the number of earlier updates that trained on them (0, 1, 2, ...); the gain is the
mean over a group's problems of each problem's mean (on minus off) over its points, with an interval from resampling
problems. A gain on never-trained problems equal to the gain on trained ones says the sample's gain is not
memorization; a gap says exposure matters. The held-out checking problems (never trained) are shown beside them,
weighted the same way (per problem); they differ from the training sample in their mix of sources.

Dimensions: P problems of one group, R resamples.
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from credit.data import A_ROOT, pool
from credit.train import _Order


def problem_gains(path):
    """{problem: mean (on - off) over its points} of one saved evaluation."""
    with np.load(path) as z:
        prob_N, gain_N = z['prob'], z['on'] - z['off']
    return {int(p): float(gain_N[prob_N == p].mean()) for p in np.unique(prob_N)}


def mean_ci(gain_P, rng):
    gain_P = np.asarray(gain_P)
    if len(gain_P) < 5:
        return {'problems': len(gain_P), 'gain': None if not len(gain_P) else round(float(gain_P.mean()), 4)}
    boot_R = gain_P[rng.integers(len(gain_P), size=(2000, len(gain_P)))].mean(1)
    return {'problems': len(gain_P), 'gain': round(float(gain_P.mean()), 4),
            'ci95': [round(float(np.percentile(boot_R, q)), 4) for q in (2.5, 97.5)]}


def main():
    out_json, runs = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    data, rng, report = pool(A_ROOT / 'cache_cue'), np.random.default_rng(0), {}
    for run in runs:
        saved = torch.load(run / 'checkpoint.pt', map_location='cpu', weights_only=False)['args']
        world = saved.get('world_size', 4)
        args = Namespace(seed=saved['seed'], eval_problems=saved['eval_problems'], fit_problems=saved['fit_problems'],
                         passes=saved['passes'], max_updates=saved['max_updates'], largest=saved.get('largest', False),
                         train_fraction=saved.get('train_fraction', 1.))
        order = _Order(data, args, world)
        visits = {}  # distinct updates: a short last group repeats a problem across ranks within one update
        for update in range(900):
            for problem in {order.problem(update, rank) for rank in range(world)}:
                visits.setdefault(problem, []).append(update)
        logged = json.loads((run / 'log.json').read_text())['updates'][:200]
        matches = 0
        for update, record in enumerate(logged):
            batch = [order.problem(update, rank) for rank in range(world)]
            matches += int(record['points']) == sum(data.problems[p].loss_points for p in batch)
        rows = {'order check: updates (of the first 200) whose logged point count equals the rebuilt one': matches}
        for update in (250, 500, 750, 900):
            path = run / f'points_training_{update}.npz'
            if not path.exists():
                continue
            gains, groups = problem_gains(path), {}
            for problem, gain in gains.items():
                groups.setdefault(sum(v < update for v in visits.get(problem, [])), []).append(gain)
            checking = problem_gains(run / f'points_checking_{update}.npz')
            rows[update] = {'training sample, by earlier updates on the problem':
                            {count: mean_ci(group, rng) for count, group in sorted(groups.items())},
                            'training sample, all': mean_ci(list(gains.values()), rng),
                            'checking problems (never trained)': mean_ci(list(checking.values()), rng)}
        report[run.name] = rows
        print(run.name, json.dumps(rows, indent=1), flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
