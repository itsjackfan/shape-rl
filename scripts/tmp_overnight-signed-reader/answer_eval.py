"""What a reader gains from being told the reference answer (states of extract_answer_judge.py). E=chunks, Z=fitting prefixes.

Per judge question, three credit reads; whole transfer units are held out on the fitting side, a full fit scores development and
the spent test split:
  yes      change in the reader's Yes probability, mapped to a value by a two-parameter logistic fit on fitting prefixes
  change   ridge on the change of the judge state across the chunk
  value    ridge on the 64-ending value of each prefix; credit = value after minus value before
Scores: skill = 1 - MSE/MSE_zero against the 64-ending credit; share of the true signal (smoother.gain; a one-ending sampler has
0.20 and eight endings 0.63 to 0.73 on the same scale); direction recalls; the two held-out panels together with a family bootstrap.
  answer_eval.py --reader DIR --output JSON
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from layer_map import FOLDS, GRID, fold_of, ridge_path
from scorecard import bootstrap, question_mean, scores
from size_study2 import ridge_read
from smoother import gain, load

DEPTHS = (1, 2, 3)   # saved depths 20, 24, 30 of 40
HELD = ('development', 'test')


def skill(p, y, q):
    return float(1 - question_mean((p - y)**2, q) / question_mean(y**2, q))


def held_out_share(D, p, minus=None):
    """[value, low, high] of the share of the true signal on the two held-out panels together, whole families resampled.
    With minus, the difference from that other prediction."""
    P, T, S, q = (np.concatenate([x[s] for s in HELD]) for x in (p, D.T, D.s32, D.q))
    M = None if minus is None else np.concatenate([minus[s] for s in HELD])
    g = np.array([r['group'] for s in HELD for r in D.side[s]])
    part = lambda X, i, rel: 2 * question_mean(X[i] * T[i], rel) - question_mean(X[i]**2, rel)
    stat = lambda i, rel: (part(P, i, rel) - (0 if M is None else part(M, i, rel))) / question_mean(S[i] * T[i], rel)
    lo, hi = bootstrap(stat, g, 1000, question_E=q)
    return [stat(np.arange(len(q)), np.unique(q, return_inverse=True)[1]), float(lo), float(hi)]


def card(D, p):
    """Scores of a credit prediction per side, and its share of the true signal on the two held-out panels together."""
    out = {}
    for s in p:
        sc = scores(p[s], D.y[s], D.q[s])
        out[s] = dict(skill=skill(p[s], D.y[s], D.q[s]), share=gain(D, p[s], s) / D.signal[s], corr=float(np.corrcoef(p[s], D.y[s])[0, 1]),
                      balanced=sc['balanced_accuracy'], gain_recall=sc['gain_recall'], loss_recall=sc['loss_recall'])
    out['held_out_share'] = held_out_share(D, p)
    return out


def logistic(z, v):
    """a, b of v = sigmoid(a z + b) by Newton steps on the cross-entropy with soft targets."""
    w, X = np.zeros(2), np.stack([z, np.ones_like(z)], 1)
    for _ in range(50):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(2), X.T @ (p - v))
    return w


def within(a, b, q):
    """Correlation after removing each question's mean."""
    c = lambda x: np.concatenate([x[q == k] - x[q == k].mean() for k in np.unique(q)])
    return float(np.corrcoef(c(a), c(b))[0, 1])


def main(args):
    D = load(test=True)
    sides = list(D.side)
    q, y = D.q, D.y
    fold = torch.tensor([fold_of(x) for x in q['fit']])
    rows = {}
    for f in sorted(args.reader.glob('part-*.pt')):
        part = torch.load(f)
        rows.update({r['prefix_id']: r for r in part['rows']})
    probes = list(part['probes'])
    missing = {s: sum(r['before_id'] not in rows or r['after_id'] not in rows for r in D.side[s]) for s in sides}
    print(json.dumps(dict(prefixes=len(rows), layers=part['layers'], probes=probes, chunks_without_states=missing)), flush=True)
    val = {r[k]: (D.d[r[k]][1].mean(), r['question']) for r in D.side['fit'] for k in ('before_id', 'after_id')}
    vid = sorted(val)
    v_Z, vq_Z = np.array([val[i][0] for i in vid]), np.array([val[i][1] for i in vid])
    v_fold, v_pos = torch.tensor([fold_of(x) for x in vq_Z]), {p: i for i, p in enumerate(vid)}
    place = {}   # where a fitting prefix sits on its path
    for c in D.ids['fit']:
        place.update({pid: 'interior' for pid in c[1:-1]})
        place[c[-1]] = 'last'
    for c in D.ids['fit']:
        place[c[0]] = 'question alone'
    place_Z = np.array([place[i] for i in vid])
    value_of = lambda s, k: np.array([D.d[r[k]][1].mean() for r in D.side[s]])
    scale = lambda p: {s: p[s] * question_mean(p['fit'] * y['fit'], q['fit']) / question_mean(p['fit']**2, q['fit']) for s in sides}
    out, state = {}, {}
    for name in probes:
        S = {pid: torch.cat([r['state'][name][k].float() for k in DEPTHS]) for pid, r in rows.items()}
        z = {pid: (-1 if name == 'mistake' else 1) * r['yes_minus_no'][name] for pid, r in rows.items()}
        b = {s: torch.stack([S[r['before_id']] for r in D.side[s]]) for s in sides}
        a = {s: torch.stack([S[r['after_id']] for r in D.side[s]]) for s in sides}
        state[name] = {s: a[s] - b[s] for s in sides}
        res = {}
        # the reader's own Yes probability
        z_Z = np.array([z[i] for i in vid])
        w = logistic(z_Z, v_Z)
        sig = lambda pid: 1 / (1 + np.exp(-(w[0] * z[pid] + w[1])))
        p_Z = np.array([sig(i) for i in vid])
        res['yes_level'] = dict(logistic=w.tolist(), corr=float(np.corrcoef(p_Z, v_Z)[0, 1]), within_question=within(p_Z, v_Z, vq_Z),
                                **{k: float(np.corrcoef(p_Z[place_Z == k], v_Z[place_Z == k])[0, 1]) for k in ('question alone', 'interior', 'last')},
                                held_out={s: float(np.corrcoef([sig(r['after_id']) for r in D.side[s]], value_of(s, 'after_id'))[0, 1]) for s in HELD})
        res['yes'] = card(D, scale({s: np.array([sig(r['after_id']) - sig(r['before_id']) for r in D.side[s]]) for s in sides}))
        res['change'] = card(D, ridge_read(state[name], y, fold, q['fit']))
        xv, vt = torch.stack([S[i] for i in vid]), torch.tensor(v_Z)
        oof = torch.zeros(len(GRID), len(vid), dtype=torch.float64)
        for f in range(FOLDS):
            oof[:, v_fold == f] = ridge_path(xv[v_fold != f], vt[v_fold != f], xv[v_fold == f])
        cr = np.stack([[o[v_pos[r['after_id']]] - o[v_pos[r['before_id']]] for r in D.side['fit']] for o in oof.numpy()])
        k = int(np.argmax([skill(c, y['fit'], q['fit']) for c in cr]))
        full = {s: ridge_path(xv, vt, torch.cat([a[s], b[s]]))[k].numpy() for s in HELD}
        res['value_level'] = dict(r2=float(1 - ((oof[k] - vt)**2).mean() / vt.var()), within_question=within(oof[k].numpy(), v_Z, vq_Z))
        res['value'] = card(D, dict(fit=cr[k], **{s: v[:len(v) // 2] - v[len(v) // 2:] for s, v in full.items()}))
        out[name] = res
        print(json.dumps({name: res}, default=float), flush=True)
    told = [n for n in probes if n != 'judge']
    out['change, the three answer-told questions together'] = card(D, ridge_read({s: torch.cat([state[n][s] for n in told], 1) for s in sides}, y, fold, q['fit']))
    print(json.dumps({'together': out['change, the three answer-told questions together']}, default=float), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
