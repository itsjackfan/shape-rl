"""Question-held-out linear map of where signed chunk credit is readable. E=chunks, N=prefixes, D=features, Q=questions.

For each hidden-state layer and feature set, ridge regression predicts the measured credit of each chunk
from fitting-side questions only (five folds of whole questions). Reports out-of-fold skill
1 - MSE/MSE_zero (question-equal), direction recalls, and the development score at the fold-selected penalty.
"""
import argparse
import functools
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from osr_data import column, load_panel
from scorecard import question_mean, scores

GRID = (1e-3, 1e-2, .03, .1, .3, 1., 3., 10., 30., 100., 300., 1e3, 1e4)
FOLDS = 5


def transfer_unit(group):
    """Contests and declared sets stay whole; synthetic constructions are grouped by construction type, because
    development holds construction types (and contests) that fitting never saw."""
    p = group.split(':')
    return ':'.join(p[:2]) + ':' + p[2].split('__')[0] if p[0] == 'construction' and len(p) > 2 else group


@functools.lru_cache(None)
def _family():
    return {r['question']: transfer_unit(r['group']) for r in load_panel()}


def fold_summary():
    """Counts that identify the fold assignment: transfer units, and questions per fold, over all non-test questions."""
    f = _family()
    return dict(rule='sha256 of the transfer unit, modulo 5', transfer_units=len(set(f.values())), questions=len(f),
                questions_per_fold=[sum(fold_of(q) == k for q in f) for k in range(FOLDS)])


def fold_of(question, unit='family'):
    """Fold of a question. unit='family' holds out whole contests and whole construction types together (development
    questions come from contests and construction types absent from fitting); unit='question' is the earlier, easier split."""
    key = 'osr-fold/' + (question if unit == 'question' else 'family/' + _family().get(question, question))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % FOLDS


def ridge_path(x_tr, y_tr, x_te):
    """Predictions on x_te for every penalty in GRID; features standardized with training statistics."""
    mu, sd = x_tr.mean(0), x_tr.std(0).clamp_min(1e-6)
    a, b = ((x_tr - mu) / sd).double(), ((x_te - mu) / sd).double()
    y0 = y_tr.mean()
    n, d = a.shape
    if d <= n:
        s, v = torch.linalg.eigh(a.T @ a)
        proj = v.T @ (a.T @ (y_tr - y0))
        return torch.stack([b @ (v @ (proj / (s + c * n))) for c in GRID]) + y0
    s, u = torch.linalg.eigh(a @ a.T)
    proj = u.T @ (y_tr - y0)
    k = b @ a.T
    return torch.stack([k @ (u @ (proj / (s + c * n))) for c in GRID]) + y0


def evaluate(pred_GE, y, q):
    zero = question_mean(y**2, q)
    out = []
    for p in pred_GE:
        s = scores(p, y, q)
        centered = np.concatenate([(p[q == k] - p[q == k].mean()) for k in np.unique(q)])
        truth = np.concatenate([(y[q == k] - y[q == k].mean()) for k in np.unique(q)])
        out.append(dict(skill=1 - (s['rmse'] / 100)**2 / zero, rmse=s['rmse'], gain=s['gain_recall'], loss=s['loss_recall'],
                        balanced=s['balanced_accuracy'], within_corr=float(np.corrcoef(centered, truth)[0, 1]),
                        corr=float(np.corrcoef(p, y)[0, 1]), abs_pred=s['mean_abs_pred']))
    return out


def run_features(name, x_tr, y_tr, q_tr, fold, x_dev, y_dev, q_dev, store):
    oof = torch.zeros(len(GRID), len(y_tr), dtype=torch.float64, device=x_tr.device)
    for f in range(FOLDS):
        te = fold == f
        oof[:, te] = ridge_path(x_tr[~te], y_tr[~te], x_tr[te])
    cv = evaluate(oof.cpu().numpy(), y_tr.cpu().numpy(), q_tr)
    best = int(np.argmax([m['skill'] for m in cv]))
    dev_pred = ridge_path(x_tr, y_tr, x_dev)[best].cpu().numpy()
    dev = evaluate(dev_pred[None], y_dev, q_dev)[0]
    store[name + '/oof'] = oof[best].cpu().numpy().astype(np.float32)
    store[name + '/dev'] = dev_pred.astype(np.float32)
    return dict(feature=name, penalty=GRID[best], cv=cv[best], dev=dev, cv_skill_by_penalty=[round(m['skill'], 5) for m in cv])


def main(args):
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    index = json.loads((args.features/'index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    crow = {m['key']: i for i, m in enumerate(index['chunk'])}
    P = np.load(args.features/'prefix_states.npy', mmap_mode='r')
    C = np.load(args.features/'chunk_means.npy', mmap_mode='r')
    panel = load_panel()
    tr = [r for r in panel if r['split'] != 'development']
    dv = [r for r in panel if r['split'] == 'development']
    q_tr, q_dev = column(tr, 'question'), column(dv, 'question')
    fold = torch.tensor([fold_of(q) for q in q_tr], device=dev)
    y_tr, y_dev = torch.tensor(column(tr, 'label'), device=dev), column(dv, 'label')
    rows = {side: {s: np.array([prow[r[side + '_id']] for r in rs]) for s, rs in (('tr', tr), ('dev', dv))} for side in ('before', 'after')}
    chunk = {s: np.array([crow[r['key']] for r in rs]) for s, rs in (('tr', tr), ('dev', dv))}
    # value probe: unique fitting-side prefixes with their 64-draw success fraction
    value = {}
    for r in tr:
        value[r['before_id']] = (r['before_correct'] / 64, r['question'])
        value[r['after_id']] = (r['after_correct'] / 64, r['question'])
    vid = sorted(value)
    vrow = np.array([prow[i] for i in vid])
    v_y = torch.tensor([value[i][0] for i in vid], device=dev, dtype=torch.float64)
    v_fold = torch.tensor([fold_of(value[i][1]) for i in vid], device=dev)
    v_pos = {i: k for k, i in enumerate(vid)}
    vb, va = np.array([v_pos[r['before_id']] for r in tr]), np.array([v_pos[r['after_id']] for r in tr])
    results, store = [], {}
    const = torch.zeros(len(y_tr), dtype=torch.float64, device=dev)
    for f in range(FOLDS):
        const[fold == f] = y_tr[fold != f].mean()
    print(json.dumps(dict(feature='intercept only', cv=evaluate(const.cpu().numpy()[None], y_tr.cpu().numpy(), q_tr)[0]['skill'],
                          dev=evaluate(np.full((1, len(y_dev)), float(y_tr.mean())), y_dev, q_dev)[0]['skill'])), flush=True)
    for layer in args.layers:
        Pl = torch.tensor(np.ascontiguousarray(P[:, layer]), device=dev)
        Cl = torch.tensor(np.ascontiguousarray(C[:, layer]), device=dev)
        sets = {}
        for s in ('tr', 'dev'):
            b, a, c = Pl[rows['before'][s]], Pl[rows['after'][s]], Cl[chunk[s]]
            sets[s] = dict(delta=a - b, cat=torch.cat([b, a], 1), cmean=c, cmean_rel=c - b, delta_cmean=torch.cat([a - b, c - b], 1))
        for name in sets['tr']:
            r = run_features(f'L{layer}/{name}', sets['tr'][name], y_tr, q_tr, fold, sets['dev'][name], y_dev, q_dev, store)
            results.append(dict(r, layer=layer))
            print(json.dumps(dict(layer=layer, feature=name, penalty=r['penalty'], cv_skill=round(r['cv']['skill'], 4),
                                  cv_within=round(r['cv']['within_corr'], 3), cv_gain=round(r['cv']['gain'], 1),
                                  cv_loss=round(r['cv']['loss'], 1), dev_skill=round(r['dev']['skill'], 4),
                                  dev_within=round(r['dev']['within_corr'], 3))), flush=True)
        # value probe: ridge on the success fraction of each prefix; credit = difference of out-of-fold values
        xv = Pl[vrow]
        oof = torch.zeros(len(GRID), len(v_y), dtype=torch.float64, device=dev)
        for f in range(FOLDS):
            te = v_fold == f
            oof[:, te] = ridge_path(xv[~te], v_y[~te], xv[te])
        credit = (oof[:, va] - oof[:, vb]).cpu().numpy()
        cv = evaluate(credit, y_tr.cpu().numpy(), q_tr)
        best = int(np.argmax([m['skill'] for m in cv]))
        vq = np.array([value[i][1] for i in vid])
        vy, vp = v_y.cpu().numpy(), oof[best].cpu().numpy()
        cen = lambda z: np.concatenate([z[vq == k] - z[vq == k].mean() for k in np.unique(vq)])
        full = ridge_path(xv, v_y, Pl)[best]
        dev_credit = (full[rows['after']['dev']] - full[rows['before']['dev']]).cpu().numpy()
        r = dict(feature=f'L{layer}/value', layer=layer, penalty=GRID[best], cv=cv[best], dev=evaluate(dev_credit[None], y_dev, q_dev)[0],
                 value_r2=float(1 - ((vp - vy)**2).mean() / vy.var()), value_within_corr=float(np.corrcoef(cen(vp), cen(vy))[0, 1]),
                 cv_skill_by_penalty=[round(m['skill'], 5) for m in cv])
        store[f'L{layer}/value/oof'], store[f'L{layer}/value/dev'] = credit[best].astype(np.float32), dev_credit.astype(np.float32)
        results.append(r)
        print(json.dumps(dict(layer=layer, feature='value', penalty=r['penalty'], cv_skill=round(r['cv']['skill'], 4),
                              cv_within=round(r['cv']['within_corr'], 3), value_r2=round(r['value_r2'], 3),
                              value_within=round(r['value_within_corr'], 3), dev_skill=round(r['dev']['skill'], 4))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    tag = f'{args.layers[0]}-{args.layers[-1]}'
    (args.output/f'layer-map-{tag}.json').write_text(json.dumps(results, indent=1))
    np.savez_compressed(args.output/f'layer-map-{tag}.npz', **store)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--layers', type=int, nargs='+', default=list(range(33)))
    main(parser.parse_args())
