"""Which training-log statistic tracks held-out credit? One row per scored checkpoint.

Usage: python gain_vs_credit.py YARDSTICK_JSON ADAPTER_ROOT OUT_JSON [SPAN_LABEL]

YARDSTICK_JSON is a yardstick.py output whose entries are named after their evaluation folders (eval/<run>,
eval/<run>_u900, eval_night/night_<run>, eval_iter/night_<run>_u900). SPAN_LABEL picks the span set: "spans of every
fourth point" (old set, the default), "1,024-token spans" or "256-token spans" (competition set). For every entry the
script takes the run's training log (ADAPTER_ROOT/runs/<run>/log.json or runs_night/<run>/log.json) at the scored
update: update 900 for a "_u900" entry, otherwise the evaluation with the lowest checking forecast loss (the rule
that chose best.pt). Log statistics, both "adapter on minus adapter off" of the answer cross-entropy (nats; negative
= better):
    fit gain        on a fixed sample of TRAINING problems ("training (fit check)");
    checking gain   on the held-out checking problems.
Credit scores, each given as problem rank, within-try rank and their mean ("composite"; None where a rank is
unavailable), for spans that end before the answer:
    pooled        all before-answer spans;
    near, mid, far   spans ending within 256 tokens, 257 to 1,024 tokens, more than 1,024 tokens before the answer;
    equal cells   the mean of the near, mid and far composites that are available.
Prints the table and, for every score, its correlation with each loss REDUCTION (off minus on, the gain with its
sign turned, so that a positive correlation means more reduction goes with more credit) across checkpoints;
checkpoints of one run are not independent. Nothing here selects a tuning rule: all cells are shown (Kaden, 2026-11-26).
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr

CELLS = {'near': 'before, ends <= 256 tokens before', 'mid': 'before, ends 257-1,024 tokens before',
         'far': 'before, ends > 1,024 tokens before', 'pooled': 'before the answer, all distances'}
LEVELS = ('problem rank', 'within-try rank')


def cell_scores(out, label, cell, name):
    """{'problem rank', 'within-try rank', 'composite'} of one entry in one cell; None where unavailable."""
    block = out[f'{label} | {CELLS[cell]}']
    ranks = {level: block[level][name]['rank'] for level in LEVELS}
    known = [rank for rank in ranks.values() if rank is not None]
    return {**ranks, 'composite': float(np.mean(known)) if len(known) == len(LEVELS) else None}


def scored_evaluation(root, name):
    """(update, fit gain, checking gain) of the log evaluation that the entry's checkpoint came from."""
    run = name.removesuffix('_u900')
    evals = json.loads((root / ('runs_night' if run.startswith('night') else 'runs') / run / 'log.json').read_text())['evals']
    last = name.endswith('_u900')
    chosen = next(e for e in evals if e['update'] == 900) if last else min(evals, key=lambda e: e['checking']['all']['on'])
    return chosen['update'], chosen['training (fit check)']['all']['on minus off'], chosen['checking']['all']['on minus off']


def relation(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if b is not None]
    if len(pairs) < 4:
        return None
    a, b = zip(*pairs)
    return {'pearson': round(float(pearsonr(a, b).statistic), 3), 'spearman': round(float(spearmanr(a, b).statistic), 3),
            'checkpoints': len(pairs)}


def main():
    out, root = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    label = sys.argv[4] if len(sys.argv) > 4 else 'spans of every fourth point'
    block = out[f'{label} | {CELLS["pooled"]}']['problem rank']
    names = [n for n in block if ' minus ' not in n and not n.startswith('reference') and n != 'adapter_off']
    rows = []
    for name in names:
        update, fit, checking = scored_evaluation(root, name)
        row = {'entry': name, 'update': update, 'fit gain': fit, 'checking gain': checking}
        for cell in CELLS:
            for kind, value in cell_scores(out, label, cell, name).items():
                row[f'{cell} {kind}'] = value
        composites = [row[f'{cell} composite'] for cell in ('near', 'mid', 'far') if row[f'{cell} composite'] is not None]
        row['equal cells composite'] = float(np.mean(composites)) if composites else None
        rows.append(row)
    scores = [key for key in rows[0] if key not in ('entry', 'update', 'fit gain', 'checking gain')]
    shown = ['pooled problem rank', 'pooled within-try rank', 'near problem rank', 'mid problem rank', 'far problem rank',
             'far within-try rank']
    print('| entry | update | fit gain | checking gain | ' + ' | '.join(shown) + ' |\n' + '|---' * (4 + len(shown)) + '|')
    for r in rows:
        cells = ' | '.join('n/a' if r[key] is None else f'{r[key]:.3f}' for key in shown)
        print(f"| {r['entry']} | {r['update']} | {r['fit gain']:+.4f} | {r['checking gain']:+.4f} | {cells} |")
    relations = {f'{score} vs {gain}': relation([-r[gain] for r in rows], [r[score] for r in rows])
                 for score in scores for gain in ('fit gain', 'checking gain')}
    print('\n| score | Pearson with the fit loss reduction | Pearson with the checking loss reduction | checkpoints |\n|---|---|---|---|')
    for score in scores:
        fit, checking = relations[f'{score} vs fit gain'], relations[f'{score} vs checking gain']
        if fit is not None:
            print(f"| {score} | {fit['pearson']:+.2f} | {checking['pearson']:+.2f} | {fit['checkpoints']} |")
    Path(sys.argv[3]).write_text(json.dumps({'span label': label, 'checkpoints': rows, 'relations': relations}, indent=1))


if __name__ == '__main__':
    main()
