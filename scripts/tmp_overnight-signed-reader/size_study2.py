"""Second size study: token statistics, position, and the spent test split as a second development panel. E=chunks.

Size readers (target |credit|, whole transfer units held out on the fitting side, full fit elsewhere):
  ridge on the state change (plain states; judge-question states)
  ridge on surprise-weighted sums of token states inside the chunk (depth 24, four weightings)
  network on position and token statistics only (chunk length, start, surprisal and entropy counts): no hidden state
  stack: network on the held-out ridge reads plus position and token statistics
Each is scored through the smoother with the own-grade plan (smoother.py) on development and on the spent test split, with
question-level intervals for its difference from equal sizes on the two panels together.
  size_study2.py --output DIR
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from feature_eval import position_features, stat_features
from layer_map import FOLDS, GRID, fold_of, ridge_path
from scorecard import bootstrap, question_mean
from size_study import mlp_fit
from smoother import load, share
from target_test import RUN


def ridge_read(x, y, fold, q):
    """Held-out reads on the fitting side and full-fit reads on the other sides, at the penalty with the best held-out error."""
    yt = torch.tensor(y['fit'])
    oof = torch.zeros(len(GRID), len(yt), dtype=torch.float64)
    for f in range(FOLDS):
        oof[:, fold == f] = ridge_path(x['fit'][fold != f], yt[fold != f], x['fit'][fold == f])
    b = int(np.argmin([question_mean((o.numpy() - y['fit'])**2, q) for o in oof]))
    others = [s for s in x if s != 'fit']
    full = ridge_path(x['fit'], yt, torch.cat([x[s] for s in others]))[b].numpy()
    out, at = dict(fit=oof[b].numpy()), 0
    for s in others:
        out[s] = full[at:at + len(x[s])]
        at += len(x[s])
    return out


def mlp_read(x, y, fold):
    yt = torch.tensor(y['fit'], dtype=torch.float32)
    others = [s for s in x if s != 'fit']
    out, acc = dict(fit=np.zeros(len(yt))), {s: [] for s in others}
    for f in range(FOLDS):
        te, va = fold == f, fold == (f + 1) % FOLDS
        tr = ~te & ~va
        preds = mlp_fit(x['fit'][tr], yt[tr], x['fit'][va], yt[va], [x['fit'][te]] + [x[s] for s in others], seed=f)
        out['fit'][te.numpy()] = preds[0]
        for s, p in zip(others, preds[1:]):
            acc[s].append(p)
    out.update({s: np.mean(v, 0) for s, v in acc.items()})
    return out


def main(args):
    D = load(test=True)
    sides = list(D.side)
    q, size_y = D.q, {s: abs(D.y[s]) for s in sides}
    fold = torch.tensor([fold_of(x) for x in q['fit']])
    index = json.loads((RUN/'features/index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    crow = {m['key']: i for i, m in enumerate(index['chunk'])}
    jrow = {m['prefix_id']: i for i, m in enumerate(json.loads((RUN/'features-single/index.json').read_text())['prefix'])}
    D.side = {s: rs for s, rs in D.side.items()}
    missing = {s: sum(r['before_id'] not in prow or r['after_id'] not in prow or r['key'] not in crow or r['before_id'] not in jrow or r['after_id'] not in jrow for r in rs) for s, rs in D.side.items()}
    print(json.dumps(dict(chunks={s: len(rs) for s, rs in D.side.items()}, questions={s: len(set(q[s])) for s in sides}, chunks_without_features=missing,
                          signal_rms_points={s: 100 * D.signal[s]**.5 for s in sides})), flush=True)
    if any(missing.values()):
        raise ValueError('some chunks have no saved features')
    layer = lambda A, ks: torch.cat([torch.tensor(np.ascontiguousarray(A[:, k]), dtype=torch.float32) for k in ks], 1)
    Sp = layer(np.load(RUN/'features/prefix_states.npy', mmap_mode='r'), (16, 24, 32))
    Sj = layer(np.load(RUN/'features-single/probe_states_judge.npy', mmap_mode='r'), (16, 20, 24))
    tok = np.load(RUN/'features/chunk_token_sums.npy', mmap_mode='r')
    stats = np.load(RUN/'features/chunk_stats.npy')
    X = dict(plain={}, judge={}, tokens={}, scalars={})
    for s, rs in D.side.items():
        ci = np.array([crow[r['key']] for r in rs])
        X['plain'][s] = Sp[torch.tensor([prow[r['after_id']] for r in rs])] - Sp[torch.tensor([prow[r['before_id']] for r in rs])]
        X['judge'][s] = Sj[torch.tensor([jrow[r['after_id']] for r in rs])] - Sj[torch.tensor([jrow[r['before_id']] for r in rs])]
        X['tokens'][s] = torch.tensor(np.ascontiguousarray(tok[np.sort(ci), 1]), dtype=torch.float32)[torch.tensor(np.argsort(np.argsort(ci)))].flatten(1)
        X['scalars'][s] = np.concatenate([position_features([index['chunk'][i] for i in ci]), stat_features(stats[ci]), np.array([[r['edge_index'] or 0] for r in rs], float)], 1)
    m, sd = X['scalars']['fit'].mean(0), X['scalars']['fit'].std(0) + 1e-9
    Z = {s: torch.tensor(np.clip((v - m) / sd, -6, 6), dtype=torch.float32) for s, v in X['scalars'].items()}
    corr = lambda p: {s: float(np.corrcoef(abs(p[s]), size_y[s])[0, 1]) for s in sides}
    sizes, out = {}, dict(size_correlation={}, share={})
    sizes['ridge, plain states'] = ridge_read(X['plain'], size_y, fold, q['fit'])
    sizes['ridge, judge-question states'] = ridge_read(X['judge'], size_y, fold, q['fit'])
    sizes['ridge, surprise-weighted token states'] = ridge_read(X['tokens'], size_y, fold, q['fit'])
    sizes['network, position and token statistics (no hidden state)'] = mlp_read(Z, size_y, fold)
    reads = ['ridge, plain states', 'ridge, judge-question states', 'ridge, surprise-weighted token states']
    stack = {s: torch.cat([torch.tensor(np.stack([sizes[n][s] for n in reads], 1) / .1, dtype=torch.float32), Z[s]], 1) for s in sides}
    sizes['stack: ridge reads, position and token statistics'] = mlp_read(stack, size_y, fold)
    stack_plain = {s: torch.cat([torch.tensor(sizes['ridge, plain states'][s][:, None] / .1, dtype=torch.float32), Z[s]], 1) for s in sides}
    sizes['stack without the judge question (no extra forward pass)'] = mlp_read(stack_plain, size_y, fold)
    for n, p in sizes.items():
        out['size_correlation'][n] = corr(p)
        print(json.dumps({n: out['size_correlation'][n]}), flush=True)
    keep = {}
    res, keep['equal sizes'] = share(D, 'own')
    out['share']['equal sizes'] = res
    print(json.dumps({'equal sizes': res}, default=float), flush=True)
    for n, p in sizes.items():
        res, keep[n] = share(D, 'own', {s: np.clip(abs(p[s]), .003, None) for s in sides})
        out['share'][n] = res
        print(json.dumps({n: res}, default=float), flush=True)
    res, keep['true sizes (upper reference)'] = share(D, 'own', {s: size_y[s] + .003 for s in sides}, a_opts=(1.,))
    out['share']['true sizes (upper reference)'] = res
    others = [s for s in sides if s != 'fit']
    T, s32 = np.concatenate([D.T[s] for s in others]), np.concatenate([D.s32[s] for s in others])
    qq = np.concatenate([np.char.add(s + ':', q[s].astype(str)) for s in others])
    pooled = {n: np.concatenate([keep[n][s] for s in others]) for n in keep}
    names = list(pooled)
    def stat(i, rl):
        sig = question_mean(s32[i] * T[i], rl)
        sh = [(2 * question_mean(pooled[n][i] * T[i], rl) - question_mean(pooled[n][i]**2, rl)) / sig for n in names]
        return sh + [x - sh[0] for x in sh[1:]]
    point = stat(np.arange(len(T)), qq)
    lo, hi = bootstrap(stat, qq, 2000)
    out['development_and_test_together'] = {n: dict(value=float(v), low=float(a), high=float(b)) for n, v, a, b in zip(names + [n + ' minus equal sizes' for n in names[1:]], point, lo, hi)}
    print(json.dumps(out['development_and_test_together'], default=float), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'size-study2.json').write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(args.output/'size-study2.npz', **{f'size/{n}/{s}': p[s] for n, p in sizes.items() for s in sides}, **{f'credit/{n}/{s}': p[s] for n, p in keep.items() for s in others},
                        **{f'T/{s}': D.T[s] for s in others}, **{f's32/{s}': D.s32[s] for s in others}, **{f'question/{s}': q[s] for s in others})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
