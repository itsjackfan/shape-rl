"""Do the value reads of the answer-told reader add to what GRPO already has? E=chunks, J=endpoints of a path.

The reader's three Yes-against-No log-odds (extract_answer_judge.py) and the prefix length give a value read at each endpoint
after the question alone: a logistic fit to the 64-ending value, whole transfer units held out on the fitting side, separate
fits for interior and last endpoints. The reads enter the grid smoother (smoother.py) as Gaussian observations whose error sd is
the held-out error of fitting-side reads of a similar value. Outcome plans:
  own grade and group, with k graded endings per interior endpoint (k = 0 is what GRPO has for free)
  no outcome at all, and the group alone: the reads stand in for the own grade
Sizes are the token clock (square root of the chunk length). Reported per plan with and without the reads: the share of the true
signal per side, and on the two held-out panels together with its difference from GRPO's own per-token credit.
  answer_smooth.py --reader DIR --output JSON
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from answer_eval import held_out_share
from answer_shift import norm
from layer_map import FOLDS, fold_of
from scorecard import question_mean
from smoother import load, share
from token_clock import grpo_credit

EDGES = (.1, .3, .7, .9)
KS = (0, 1, 2, 4, 8)


def logistic(X, v, l2=1e-2):
    """Weights of v = sigmoid([X, 1] w): cross-entropy with soft targets, Newton steps."""
    X, w = np.column_stack([X, np.ones(len(X))]), np.zeros(X.shape[1] + 1)
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        w -= np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(len(w)), X.T @ (p - v) + l2 * w)
    return w


def sigmoid(X, w):
    return 1 / (1 + np.exp(-(np.column_stack([X, np.ones(len(X))]) @ w)))


def value_reads(D, z):
    """Value read and error sd per endpoint after the question alone. Returns levels for the smoother with and without the last
    endpoint (per side, a list over paths of (read with NaN where there is none, sd)) and the quality of the reads."""
    tab = {s: [(i, j, pid, j == len(c) - 1) for i, c in enumerate(D.ids[s]) for j, pid in enumerate(c) if j] for s in D.side}
    X = {s: np.array([z[pid] for _, _, pid, _ in t]) for s, t in tab.items()}
    last = {s: np.array([t_[3] for t_ in t]) for s, t in tab.items()}
    v = {s: np.array([D.d[pid][1].mean() for _, _, pid, _ in t]) for s, t in tab.items()}
    fold = np.array([fold_of(D.q['fit'][D.ch['fit'][i][0]]) for i, _, _, _ in tab['fit']])
    pred, sd, quality = {s: np.zeros(len(t)) for s, t in tab.items()}, {s: np.zeros(len(t)) for s, t in tab.items()}, {}
    for place, m in (('interior', {s: ~last[s] for s in tab}), ('last', last)):
        f = m['fit']
        w = logistic(X['fit'][f], v['fit'][f])
        pred['fit'][f] = sigmoid(X['fit'][f], w)   # stands when the fitting side is one fold; otherwise replaced out of fold
        for k in range(FOLDS) if len(set(fold)) > 1 else ():
            pred['fit'][f & (fold == k)] = sigmoid(X['fit'][f & (fold == k)], logistic(X['fit'][f & (fold != k)], v['fit'][f & (fold != k)]))
        bins = np.digitize(pred['fit'][f], EDGES)
        rms = np.array([np.sqrt(np.mean((pred['fit'][f] - v['fit'][f])[bins == b]**2)) if (bins == b).any() else .3 for b in range(len(EDGES) + 1)])
        for s in tab:
            if s != 'fit':
                pred[s][m[s]] = sigmoid(X[s][m[s]], w)
            sd[s][m[s]] = np.clip(rms[np.digitize(pred[s][m[s]], EDGES)], .03, None)
        quality[place] = dict(weights=w.tolist(), error_sd_by_read=rms.tolist(),
                              **{s: dict(endpoints=int(m[s].sum()), corr=float(np.corrcoef(pred[s][m[s]], v[s][m[s]])[0, 1]),
                                         r2=float(1 - np.mean((pred[s][m[s]] - v[s][m[s]])**2) / v[s][m[s]].var())) for s in tab})

    def level(keep_last):
        out = {}
        for s, t in tab.items():
            lv = [(np.full(len(c), np.nan), np.ones(len(c))) for c in D.ids[s]]
            for (i, j, _, is_last), p, e in zip(t, pred[s], sd[s]):
                if keep_last or not is_last:
                    lv[i][0][j], lv[i][1][j] = p, e
            out[s] = lv
        return out
    return level(True), level(False), quality


def evaluate(D, z, told=None):
    """Value reads from the features z[prefix id], then every outcome plan with and without them. told = the pseudo-answers the
    reader was given: then no plan uses a grade."""
    sides = list(D.side)
    with_last, interior, quality = value_reads(D, z)
    print(json.dumps(dict(value_reads=quality), default=float), flush=True)
    size = {s: np.sqrt(np.array([r['end'] - r['start'] for r in D.side[s]], float)) for s in sides}
    per_token = grpo_credit(D)[1]
    sc = question_mean(per_token['fit'] * D.T['fit'], D.q['fit']) / question_mean(per_token['fit']**2, D.q['fit'])
    grpo = {s: sc * per_token[s] for s in sides}
    out = dict(value_reads=quality, share={'GRPO credit, equal per token': dict(held_out=held_out_share(D, grpo))})
    plans = [(f'own grade and group, {k} endings per interior endpoint', (lambda n, k=k: [8] + [k] * (n - 2) + [1], True), interior) for k in KS]
    if told:   # no grade anywhere: the eight endings at the question alone count as right when they give the answer the reader was told
        D.d = dict(D.d)
        for s in sides:
            for seg, c in zip(D.ch[s], D.ids[s]):
                ans = D.d[c[0]][0]
                D.d[c[0]] = (ans, np.array([a == norm(told['answers'][D.q[s][seg[0]]]) for a in ans], float))
        plans = []
    plans += [('no outcome', (lambda n: [0] * n, False), with_last), ('group alone', (lambda n: [8] + [0] * (n - 1), False), with_last)]
    for name, plan, level in plans:
        rec, plain = share(D, plan, size)
        rec['held_out'], rec['held_out_minus_grpo'] = held_out_share(D, plain), held_out_share(D, plain, grpo)
        out['share'][name] = rec
        rec, p = share(D, plan, size, level=level)
        rec['held_out'], rec['held_out_minus_grpo'], rec['held_out_minus_no_reads'] = held_out_share(D, p), held_out_share(D, p, grpo), held_out_share(D, p, plain)
        out['share'][name + ', with the reads'] = rec
        print(json.dumps({k: out['share'][k] for k in (name, name + ', with the reads')}, default=float), flush=True)
    return out


def main(args):
    D = load(test=True)
    told = json.loads(args.answers.read_text()) if args.answers else None
    z = {}
    for f in sorted(args.reader.glob('part-*.pt')):
        for r in torch.load(f)['rows']:
            y = r['yes_minus_no']
            z[r['prefix_id']] = [y['on_track'] / 5, y['reached'] / 5, -y['mistake'] / 5, np.log1p(r['end']) / 10] + ([told['share'][r['prompt_id']]] if told else [])
    out = evaluate(D, z, told)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--answers', type=Path, help='JSON of pseudo_answers.py that the reader was told; then no plan uses a grade')
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
