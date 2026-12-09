"""Which read of the states gives the best chunk size (|credit|)? E=chunks, D=features.

Parts, all with whole transfer units held out on the fitting side and a full fit scored on development:
  layers   ridge on the state change at single depths
  curve    ridge at 1/8, 1/4, 1/2 and all transfer units
  targets  ridge trained on other size targets (answer movement without grades, |change in how settled|) and scored against |credit|
  mlp      a two-layer network on 256 principal components of the state before and the state change
  stack    a small network on held-out ridge predictions of several targets plus chunk length and position
Every candidate is then scored through the smoother (smoother.py) with the own-grade plan and with 8 graded endings per endpoint.
  size_study.py --output DIR
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from layer_map import FOLDS, _family, fold_of
from local_test import FRACTIONS, best, fit, mode
from smoother import load, share
from target_test import RUN


def extra_targets(rows, d):
    out = dict(tv=[], dtop=[], top_before=[], top_after=[], flip=[])
    for r in rows:
        ab, aa = d[r['before_id']][0], d[r['after_id']][0]
        (mb, nb), (ma, na) = mode(ab), mode(aa)
        fa, fb = Counter(aa), Counter(ab)
        out['tv'].append(sum(abs(fa[k] - fb[k]) for k in set(fa) | set(fb)) / 128)
        out['dtop'].append((na - nb) / 64)
        out['top_before'].append(nb / 64)
        out['top_after'].append(na / 64)
        out['flip'].append(float(ma != mb))
    return {k: np.array(v) for k, v in out.items()}


def mlp_fit(x_tr, y_tr, x_va, y_va, x_te, seed, epochs=300):
    """Two-layer network, squared error, early stopping on x_va. Returns predictions for each tensor in x_te at the best epoch."""
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Dropout(.2), torch.nn.Linear(x_tr.shape[1], 256), torch.nn.GELU(), torch.nn.Dropout(.2), torch.nn.Linear(256, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=.05)
    top, keep = np.inf, None
    for _ in range(epochs):
        net.train()
        loss = ((net(x_tr)[:, 0] - y_tr)**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            va = ((net(x_va)[:, 0] - y_va)**2).mean().item()
            if va < top:
                top, keep = va, [net(x)[:, 0].numpy().copy() for x in x_te]
    return keep


def mlp_oof(x_tr, y_tr, x_dv, fold):
    """Held-out predictions on the fitting side (fold f held out, fold f+1 for early stopping) and the mean of the five networks on development."""
    yt = torch.tensor(y_tr, dtype=torch.float32)
    oof, dev = np.zeros(len(y_tr)), []
    for f in range(FOLDS):
        te, va = fold == f, fold == (f + 1) % FOLDS
        tr = ~te & ~va
        a, b = mlp_fit(x_tr[tr], yt[tr], x_tr[va], yt[va], [x_tr[te], x_dv], seed=f)
        oof[te.numpy()] = a
        dev.append(b)
    return oof, np.mean(dev, 0)


def main(args):
    D = load()
    tr, dv = D.side['fit'], D.side['development']
    q_tr, q_dv, a_tr, a_dv = D.q['fit'], D.q['development'], abs(D.y['fit']), abs(D.y['development'])
    fold = torch.tensor([fold_of(x) for x in q_tr])
    ex_tr, ex_dv = extra_targets(tr, D.d), extra_targets(dv, D.d)
    index = json.loads((RUN/'features/index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    jrow = {m['prefix_id']: i for i, m in enumerate(json.loads((RUN/'features-single/index.json').read_text())['prefix'])}
    rows = lambda rs, k, m: torch.tensor([m[r[k + '_id']] for r in rs])
    P = np.load(RUN/'features/prefix_states.npy', mmap_mode='r')
    J = np.load(RUN/'features-single/probe_states_judge.npy', mmap_mode='r')
    layer = lambda A, k: torch.tensor(np.ascontiguousarray(A[:, k]), dtype=torch.float32)
    out, sizes = dict(layers={}, curve=[], targets={}), {}
    rec = lambda o, v: dict(held_out_corr=float(np.corrcoef(o, a_tr)[0, 1]), development_corr=float(np.corrcoef(v, a_dv)[0, 1]))

    def ridge(x_a, x_b, y_a, y_b, center=True, keep=None):
        return best(*fit(x_a, y_a, x_b, fold, keep), y_a, y_b, q_tr, q_dv, center=center)

    for k in (4, 8, 12, 16, 20, 24, 28, 32):
        S = layer(P, k)
        o, v, info = ridge(S[rows(tr, 'after', prow)] - S[rows(tr, 'before', prow)], S[rows(dv, 'after', prow)] - S[rows(dv, 'before', prow)], a_tr, a_dv)
        out['layers'][f'plain {k}'] = info
        if k in (16, 20, 24):
            S = layer(J, k)
            o, v, info = ridge(S[rows(tr, 'after', jrow)] - S[rows(tr, 'before', jrow)], S[rows(dv, 'after', jrow)] - S[rows(dv, 'before', jrow)], a_tr, a_dv)
            out['layers'][f'judge {k}'] = info
        print(json.dumps({k: {n: i for n, i in out['layers'].items() if n.endswith(f' {k}')}}, default=float), flush=True)
    Sp = torch.cat([layer(P, k) for k in (16, 24, 32)], 1)
    Sj = torch.cat([layer(J, k) for k in (16, 20, 24)], 1)
    X = {'plain': (Sp[rows(tr, 'before', prow)], Sp[rows(tr, 'after', prow)], Sp[rows(dv, 'before', prow)], Sp[rows(dv, 'after', prow)]),
         'judge': (Sj[rows(tr, 'before', jrow)], Sj[rows(tr, 'after', jrow)], Sj[rows(dv, 'before', jrow)], Sj[rows(dv, 'after', jrow)])}
    stage1 = {}
    for name, (bt, at, bd, ad) in X.items():
        xt, xd = at - bt, ad - bd
        o, v, info = ridge(xt, xd, a_tr, a_dv)
        sizes[f'ridge, {name} states'] = (o, v)
        out['targets'][f'{name}: |credit|'] = info
        for t in ('tv', 'dtop', 'flip'):
            o2, v2, i2 = ridge(xt, xd, ex_tr[t], ex_dv[t])
            stage1[f'{name}/{t}'] = (o2, v2)
            out['targets'][f'{name}: {t}'] = dict(i2, against_size=rec(abs(o2), abs(v2)))
        o2, v2, i2 = ridge(xt, xd, ex_tr['tv'] + 0 * a_tr, ex_dv['tv'])
        sizes[f'ridge on answer movement (no grades), {name} states'] = (o2, v2)
        for t, xa, xb in (('top_before', bt, bd), ('top_after', at, ad)):
            o2, v2, i2 = ridge(xa, xb, ex_tr[t], ex_dv[t])
            stage1[f'{name}/{t}'] = (o2, v2)
            out['targets'][f'{name}: {t}'] = i2
        stage1[f'{name}/size'] = sizes[f'ridge, {name} states']
        print(json.dumps({n: i for n, i in out['targets'].items() if n.startswith(name)}, default=float), flush=True)
        unit = np.array([_family()[x] for x in q_tr])
        order = sorted(set(unit), key=lambda u: hashlib.sha256(('osr-curve/' + u).encode()).hexdigest())
        for frac in FRACTIONS:
            kept = set(order[:max(2, round(frac * len(order)))])
            keep = torch.tensor([u in kept for u in unit])
            o2, v2, i2 = ridge(xt, xd, a_tr, a_dv, keep=keep)
            out['curve'].append(dict(states=name, fraction=frac, questions=len(set(q_tr[keep.numpy()])), **i2))
            print(json.dumps(out['curve'][-1], default=float), flush=True)
    # network on principal components of the state before and the state change (plain states)
    bt, at, bd, ad = X['plain']
    raw_t, raw_d = torch.cat([bt, at - bt], 1), torch.cat([bd, ad - bd], 1)
    mu, sd = raw_t.mean(0), raw_t.std(0).clamp_min(1e-6)
    _, _, V = torch.pca_lowrank((raw_t - mu) / sd, q=256, center=False, niter=4)
    zt, zd = (raw_t - mu) / sd @ V, (raw_d - mu) / sd @ V
    zs = zt.std(0)
    o, v = mlp_oof(zt / zs, a_tr, zd / zs, fold)
    sizes['network on 256 components, plain states'] = (o, v)
    out['mlp'] = rec(o, v)
    print(json.dumps(dict(mlp=out['mlp'])), flush=True)
    # stack: network on held-out ridge predictions and chunk geometry
    geo = lambda rs: np.stack([np.log1p(np.array([r['end'] - r['start'] for r in rs], float)), np.log1p(np.array([r['start'] for r in rs], float)),
                               np.array([r['edge_index'] or 0 for r in rs], float)], 1)
    st_t = np.concatenate([np.stack([p[0] for p in stage1.values()], 1), geo(tr)], 1)
    st_d = np.concatenate([np.stack([p[1] for p in stage1.values()], 1), geo(dv)], 1)
    m, s = st_t.mean(0), st_t.std(0) + 1e-9
    o, v = mlp_oof(torch.tensor((st_t - m) / s, dtype=torch.float32), a_tr, torch.tensor((st_d - m) / s, dtype=torch.float32), fold)
    sizes['stack of ridge reads'] = (o, v)
    out['stack'] = dict(rec(o, v), inputs=list(stage1) + ['log chunk tokens', 'log start token', 'chunk index'])
    print(json.dumps(dict(stack=out['stack'])), flush=True)
    out['share'] = {}
    store = {}
    for plan in ('own', 'eight'):
        res, _ = share(D, plan)
        out['share'][f'{plan}: equal sizes'] = res
        print(json.dumps({f'{plan}: equal sizes': res}, default=float), flush=True)
        for name, (o, v) in sizes.items():
            size = dict(fit=np.clip(abs(o), .003, None), development=np.clip(abs(v), .003, None))
            res, preds = share(D, plan, size)
            out['share'][f'{plan}: {name}'] = dict(res, **rec(abs(o), abs(v)))
            store[f'{plan}/{name}'] = preds['development']
            print(json.dumps({f'{plan}: {name}': out['share'][f'{plan}: {name}']}, default=float), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'size-study.json').write_text(json.dumps(out, indent=1, default=float))
    np.savez_compressed(args.output/'size-study.npz', **{f'{n}/fit': o for n, (o, v) in sizes.items()}, **{f'{n}/development': v for n, (o, v) in sizes.items()}, **store)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
