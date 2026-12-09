"""Fold-held-out ridge on chunk-level feature sets other than endpoint states (same protocol as layer_map.py). E=chunks."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from layer_map import evaluate, fold_of, run_features
from osr_data import column, load_panel

STATS = ('n', 'sum_logp', 'sum_entropy', 'sum_ledger', 'sum_varentropy', 'min_logp', 'n_below_half', 'n_below_tenth',
         'n_below_hundredth', 'mean_pmax', 'max_entropy', 'n_not_top1', 'sum_ledger_sq')


def position_features(meta):
    """Inputs known when the chunk ends: its length and the solution tokens before it."""
    n = np.array([m['end'] - m['start'] for m in meta], np.float64)
    start = np.array([m['start'] for m in meta], np.float64)
    base = np.stack([np.log(n), np.log1p(start)], 1)
    return np.concatenate([base, base**2, base[:, :1] * base[:, 1:]], 1)


def stat_features(s_EK):
    s = dict(zip(STATS, s_EK.T.astype(np.float64)))
    n = s['n']
    cols = [s['sum_logp'] / n, s['sum_entropy'] / n, s['sum_ledger'], s['sum_ledger'] / np.sqrt(s['sum_varentropy'] + 1e-3), s['min_logp'],
            np.log1p(s['n_below_half']), np.log1p(s['n_below_tenth']), np.log1p(s['n_below_hundredth']), s['mean_pmax'], s['max_entropy'],
            np.log1p(s['n_not_top1']), np.log1p(s['sum_ledger_sq']), np.sign(s['sum_ledger']) * np.sqrt(np.abs(s['sum_ledger']))]
    x = np.stack(cols, 1)
    return np.concatenate([x, x**2], 1)


def main(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    index = json.loads((args.features/'index.json').read_text())
    crow = {m['key']: i for i, m in enumerate(index['chunk'])}
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    panel = load_panel()
    parts = dict(tr=[r for r in panel if r['split'] != 'development'], dev=[r for r in panel if r['split'] == 'development'])
    q = {s: column(rs, 'question') for s, rs in parts.items()}
    y_tr, y_dev = torch.tensor(column(parts['tr'], 'label'), device=dev), column(parts['dev'], 'label')
    fold = torch.tensor([fold_of(k) for k in q['tr']], device=dev)
    chunk = {s: np.array([crow[r['key']] for r in rs]) for s, rs in parts.items()}
    stats = np.load(args.features/'chunk_stats.npy')
    tok = np.load(args.features/'chunk_token_sums.npy', mmap_mode='r')
    P = np.load(args.features/'prefix_states.npy', mmap_mode='r')
    meta = json.loads((args.features/'chunk_token_sums.json').read_text())
    t = lambda x: torch.tensor(np.ascontiguousarray(x), device=dev, dtype=torch.float32)
    sets = {}
    for s, rs in parts.items():
        pos, st = position_features([index['chunk'][i] for i in chunk[s]]), stat_features(stats[chunk[s]])
        d24 = P[np.array([prow[r['after_id']] for r in rs]), 24] - P[np.array([prow[r['before_id']] for r in rs]), 24]
        sets[s] = {'position': t(pos), 'stats': t(st), 'position+stats': t(np.concatenate([pos, st], 1)), 'delta24': t(d24),
                   'delta24+position+stats': t(np.concatenate([d24, pos, st], 1))}
        for k, depth in enumerate(meta['depths']):
            for v, name in enumerate(meta['variants']):
                sets[s][f'tok{depth}/{name}'] = t(tok[chunk[s], k, v])
        sets[s]['delta24+tok24/ledger'] = torch.cat([sets[s]['delta24'], sets[s]['tok24/ledger']], 1)
        sets[s]['delta24+tok24/surprisal'] = torch.cat([sets[s]['delta24'], sets[s]['tok24/surprisal']], 1)
        sets[s]['tok24/all'] = torch.cat([sets[s][f'tok24/{name}'] for name in meta['variants']], 1)
    results, store = [], {}
    for name in sets['tr']:
        r = run_features(name, sets['tr'][name], y_tr, q['tr'], fold, sets['dev'][name], y_dev, q['dev'], store)
        results.append(r)
        print(json.dumps(dict(feature=name, penalty=r['penalty'], cv_skill=round(r['cv']['skill'], 4), cv_within=round(r['cv']['within_corr'], 3),
                              cv_gain=round(r['cv']['gain'], 1), cv_loss=round(r['cv']['loss'], 1), dev_skill=round(r['dev']['skill'], 4),
                              dev_within=round(r['dev']['within_corr'], 3))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'feature-eval.json').write_text(json.dumps(results, indent=1))
    np.savez_compressed(args.output/'feature-eval.npz', **store)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
