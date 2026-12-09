"""Second pass on graded endings plus state-read sizes: richer size readers and a discrete smoother. E=chunks, J=endpoints, G=value grid.

Size readers: ridge on |credit| (held-out transfer units) from the state change, from the state before plus the change, and with the
chunk-mean state added. Smoothers, both fed k graded endings per endpoint:
  kalman  random walk with innovation variance from the size (hybrid_ceiling.py)
  grid    exact filter on a value grid: binomial likelihood of the k grades; per chunk the value keeps its place (small drift)
          or, with a probability set by the size, jumps to a Beta draw whose mean is the current value (the martingale property)
Parameters are fitted on the fitting side and reused on development. share(P) as in hybrid_ceiling.py.
Graded endings need the reference answer at inference: outside the handoff's reader rule, measured for a decision.
  hybrid2.py --output DIR
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from answer_shift import draws
from hybrid_ceiling import AS, CS, chains, smoothed
from layer_map import fold_of
from local_test import best, fit
from osr_data import column, load_panel
from scorecard import question_mean
from target_test import RUN

KS = (1, 2, 4, 8)
V_G = np.linspace(0, 1, 51)
VC_G = np.clip(V_G, .005, .995)


def beta_kernel(kappa):
    """Row-stochastic K[g, g']: from value v_g to a Beta with mean v_g and concentration kappa, on the grid."""
    a, b = kappa * VC_G[:, None], kappa * (1 - VC_G[:, None])
    logp = (a - 1) * np.log(VC_G[None]) + (b - 1) * np.log1p(-VC_G[None])
    k = np.exp(logp - logp.max(1, keepdims=True))
    return k / k.sum(1, keepdims=True)


def grid_posterior(like_JG, jump_I, prior_G, D, J):
    """Posterior over the value grid at every endpoint of one chain (forward-backward)."""
    n = len(like_JG)
    step = lambda x, p: (1 - p) * (x if D is None else x @ D) + p * (x @ J)
    back = lambda x, p: (1 - p) * (x if D is None else D @ x) + p * (J @ x)
    alpha = np.empty((n, len(V_G)))
    a = prior_G * like_JG[0]
    alpha[0] = a / a.sum()
    for j in range(1, n):
        a = step(alpha[j - 1], jump_I[j - 1]) * like_JG[j]
        alpha[j] = a / a.sum()
    gamma, b = alpha.copy(), np.ones(len(V_G))
    for j in range(n - 2, -1, -1):
        b = back(like_JG[j + 1] * b, jump_I[j])
        b = b / b.sum()
        g = alpha[j] * b
        gamma[j] = g / g.sum()
    return gamma


def grid_credit(like_JG, jump_I, prior_G, D, J):
    """Posterior-mean credit per chunk of one chain."""
    return np.diff(grid_posterior(like_JG, jump_I, prior_G, D, J) @ V_G)


def main(args):
    panel = [r for r in load_panel() if r['primary']]
    d = {**draws('train'), **draws('development')}
    panel = [r for r in panel if r['before_id'] in d and r['after_id'] in d]
    side = dict(fit=[r for r in panel if r['split'] != 'development'], development=[r for r in panel if r['split'] == 'development'])
    q = {s: column(rs, 'question') for s, rs in side.items()}
    y = {s: column(rs, 'label') for s, rs in side.items()}
    g = lambda rs, a, b: np.array([d[r['after_id']][1][a:b].mean() - d[r['before_id']][1][a:b].mean() for r in rs])
    T = {s: g(rs, 32, 64) for s, rs in side.items()}
    s32 = {s: g(rs, 0, 32) for s, rs in side.items()}
    signal = {s: question_mean(s32[s] * T[s], q[s]) for s in side}
    ch = {s: chains(rs) for s, rs in side.items()}
    ids = {s: [[side[s][seg[0]]['before_id']] + [side[s][i]['after_id'] for i in seg] for seg in ch[s]] for s in side}
    gain = lambda p, s: 2 * question_mean(p * T[s], q[s]) - question_mean(p**2, q[s])
    scale = lambda p, s: question_mean(p * T[s], q[s]) / question_mean(p**2, q[s])
    # size readers
    index = json.loads((RUN/'features/index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    crow = {m['key']: i for i, m in enumerate(index['chunk'])}
    layers = (16, 24, 32)
    load = lambda name: torch.cat([torch.tensor(np.ascontiguousarray(np.load(RUN/'features'/name, mmap_mode='r')[:, k]), dtype=torch.float32) for k in layers], 1)
    P, C = load('prefix_states.npy'), load('chunk_means.npy')
    fold = torch.tensor([fold_of(x) for x in q['fit']])
    X = {}
    for s, rs in side.items():
        b, a = P[torch.tensor([prow[r['before_id']] for r in rs])], P[torch.tensor([prow[r['after_id']] for r in rs])]
        c = C[torch.tensor([crow[r['key']] for r in rs])]
        X[s] = {'state change': a - b, 'state before and change': torch.cat([b, a - b], 1), 'state before, change and chunk mean': torch.cat([b, a - b, c - b], 1)}
    size, info = {}, {}
    for name in X['fit']:
        o, v, info[name] = best(*fit(X['fit'][name], abs(y['fit']), X['development'][name], fold), abs(y['fit']), abs(y['development']), q['fit'], q['development'], center=True)
        size[name] = dict(fit=np.clip(o, .003, None), development=np.clip(v, .003, None))
        print(json.dumps({name: info[name]}, default=float), flush=True)
    size['true size (upper reference)'] = {s: abs(y[s]) + .003 for s in side}
    base = float(np.mean(y['fit']**2))
    rel = {n: {s: size[n][s]**2 / np.mean(size[n]['fit']**2) for s in side} for n in size}   # squared size, mean 1 on the fitting side
    hist = np.bincount(np.round(np.concatenate([[d[i][1].mean() for i in c] for c in ids['fit']]) * 50).astype(int), minlength=51) + 1.
    prior = hist / hist.sum()
    kernels = {k: beta_kernel(k) for k in (1., 3., 10., 100.)}
    out, store = dict(size_readers=info, share={}), {}
    for k in KS:
        plain = {s: g(rs, 0, k) for s, rs in side.items()}
        s0 = scale(plain['fit'], 'fit')
        row = dict(plain=dict(fit=gain(s0 * plain['fit'], 'fit') / signal['fit'], development=gain(s0 * plain['development'], 'development') / signal['development']))
        store[f'{k}/plain'] = s0 * plain['development']
        like = {}
        for s in side:
            like[s] = []
            for c in ids[s]:
                n1 = np.array([d[i][1][:k].sum() for i in c])[:, None]
                like[s].append(VC_G[None]**n1 * (1 - VC_G[None])**(k - n1))

        def grid_pred(s, n, a, c, ks, kb):
            w = np.minimum(1., c * (a * rel[n][s] + 1 - a)) if n else np.full(len(y[s]), min(1., c))
            p = np.zeros(len(y[s]))
            for seg, lk in zip(ch[s], like[s]):
                p[seg] = grid_credit(lk, w[seg], prior, kernels.get(ks), kernels[kb])
            return p

        def kalman_pred(s, n, a, c):
            return smoothed(side[s], ch[s], d, k, c * base * (a * rel[n][s] + 1 - a) if n else np.full(len(y[s]), c * base))

        for n in [None] + list(size):
            a_opts = (0.,) if n is None else ((1.,) if n.startswith('true') else AS)
            for kind, pred, grid in (('kalman', kalman_pred, itertools.product(a_opts, CS)),
                                     ('grid', grid_pred, itertools.product(a_opts, (.03, .1, .2, .4, .8), (None, 100.), (1., 3., 10.)))):
                top = None
                for params in grid:
                    p = pred('fit', n, *params)
                    sc = scale(p, 'fit')
                    val = gain(sc * p, 'fit')
                    if top is None or val > top[0]:
                        top = (val, params, sc)
                val, params, sc = top
                pd = sc * pred('development', n, *params)
                name = f'{kind}: {n or "equal sizes"}'
                row[name] = dict(params=[x for x in params], shrink=sc, fit=val / signal['fit'], development=gain(pd, 'development') / signal['development'])
                store[f'{k}/{name}'] = pd
                print(json.dumps({k: {name: row[name]}}, default=float), flush=True)
        out['share'][k] = row
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'hybrid2.json').write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(args.output/'hybrid2-development.npz', T=T['development'], s32=s32['development'], question=q['development'],
                        group=column(side['development'], 'group'), **store)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
