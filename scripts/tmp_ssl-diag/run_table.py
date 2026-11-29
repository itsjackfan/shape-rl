"""One table of training runs by evaluation: adapter size, forecast gains, and old-set credit where it is scored.

Usage: python run_table.py RUNS_ROOT [YARDSTICK_JSON] RUN[=LABEL] ...

RUNS_ROOT/RUN holds log.json and points_{training,checking}_<update>.npz of credit.train. Per evaluation the table
shows the logged size of the adapter's weight change (runs since 2026-11-26 16:00), and the adapter-on minus
adapter-off answer cross-entropy (nats; negative = better) with PROBLEMS WEIGHTED EQUALLY, on the 100-problem training
sample and on the 200 held-out checking problems (the per-point means of the log weight long problems more; the
equal-weight held-out gain tracked old-set credit at 0.84 across 19 checkpoints). With YARDSTICK_JSON (yardstick.py on
the old set, entries named RUN_u<update>, or RUN for the last update), the credit columns give problem rank /
within-try rank for all spans before the answer and for the near, mid and far distance cells; no cell is preferred.
"""
import json
import sys
from pathlib import Path

import numpy as np

PREFIX = 'spans of every fourth point | '
CELLS = {'pooled': 'before the answer, all distances', 'near': 'before, ends <= 256 tokens before',
         'mid': 'before, ends 257-1,024 tokens before', 'far': 'before, ends > 1,024 tokens before'}


def equal_weight_gain(path):
    if not path.exists():
        return None
    with np.load(path) as z:
        prob_N, gain_N = z['prob'], z['on'] - z['off']
    return float(np.mean([gain_N[prob_N == p].mean() for p in np.unique(prob_N)]))


def credit(scores, entry):
    """'problem / within-try' per cell for one yardstick entry, or blanks when it is not scored."""
    out = []
    for cell in CELLS.values():
        block = scores.get(PREFIX + cell, {}) if scores else {}
        ranks = [block.get(level, {}).get(entry, {}).get('rank') for level in ('problem rank', 'within-try rank')]
        out.append('' if ranks[0] is None else ' / '.join('n/a' if r is None else f'{r:.3f}' for r in ranks))
    return out


def main():
    root, rest = Path(sys.argv[1]), sys.argv[2:]
    scores = json.loads(Path(rest.pop(0)).read_text()) if rest and rest[0].endswith('.json') else None
    print('| run | update | adapter size | gain, training sample | gain, checking | ' + ' | '.join(CELLS) + ' |')
    print('|---' * (5 + len(CELLS)) + '|')
    for spec in rest:
        run, _, label = spec.partition('=')
        log = json.loads((root / run / 'log.json').read_text())
        last = max((e['update'] for e in log['evals']), default=0)
        for evaluation in log['evals']:
            update = evaluation['update']
            gains = [equal_weight_gain(root / run / f'points_{kind}_{update}.npz') for kind in ('training', 'checking')]
            entries = [f'{run}_u{update}'] + ([run] if update == last else [])
            cells = next((c for c in map(lambda e: credit(scores, e), entries) if any(c)), [''] * len(CELLS))
            shown = ['' if g is None else f'{g:+.4f}' for g in gains]
            print(f"| {label or run} | {update} | {evaluation.get('adapter size', '')} | {shown[0]} | {shown[1]} | "
                  + ' | '.join(cells) + ' |')


if __name__ == '__main__':
    main()
