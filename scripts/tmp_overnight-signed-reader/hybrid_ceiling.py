"""A few graded endings per endpoint, smoothed along the solution, with and without state-read movement sizes. E=chunks, J=endpoints.

A solution is a chain of measured endpoints and its value is a martingale along the chain, so a random-walk smoother is the linear
estimate: observation y_j = mean grade of k endings at endpoint j (variance p(1-p)/k), innovation variance q_i for chunk i,
credit = difference of smoothed values. Variants:
  plain    difference of the k-ending means with one shrink factor (the cost-matched sampler of the handoff)
  flat     q_i = c
  state    q_i = c (a m_i^2 + (1 - a) mean m^2), m_i = ridge prediction of |credit| from the state change (held-out transfer units)
  oracle   q_i = c credit_i^2 (64-draw label: an upper reference, not a reader)
Target T is the credit from draws 32-63, independent of draws 0..k-1 for k <= 32 and of the states.
share(P) = (2 mean(P T) - mean(P^2)) / mean(credit(draws 0-31) T), question-equal. c, a and one shrink factor are fitted on the fitting side.
The sampler uses the reference answer at inference, which the handoff's reader rule excludes: this file measures headroom only.
  hybrid_ceiling.py --output JSON
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from answer_shift import draws
from layer_map import fold_of
from local_test import best, fit
from osr_data import column, load_panel
from scorecard import bootstrap, question_mean
from target_test import RUN

KS = (1, 2, 4, 6, 8, 16)
CS = (.01, .03, .1, .3, 1., 3., 10., 30., 100.)
AS = (.5, .8, .95, 1.)


def chains(rows):
    """Lists of chunk indices that follow each other inside a question (after of one = before of the next)."""
    by_q = defaultdict(list)
    for i, r in enumerate(rows):
        by_q[r['question']].append(i)
    out = []
    for idx in by_q.values():
        nxt, ends = {rows[i]['before_id']: i for i in idx}, {rows[i]['after_id'] for i in idx}
        for s in (i for i in idx if rows[i]['before_id'] not in ends):
            seg = [s]
            while rows[seg[-1]]['after_id'] in nxt:
                seg.append(nxt[rows[seg[-1]]['after_id']])
            out.append(seg)
    return out


def smooth(y_J, r_J, q_I):
    n = len(y_J)
    mf, pf, mp, pp = np.empty(n), np.empty(n), np.empty(n), np.empty(n)
    m, p = .5, .25
    for j in range(n):
        if j:
            p = p + q_I[j - 1]
        mp[j], pp[j] = m, p
        k = p / (p + r_J[j])
        m, p = m + k * (y_J[j] - m), (1 - k) * p
        mf[j], pf[j] = m, p
    ms = mf.copy()
    for j in range(n - 2, -1, -1):
        ms[j] = mf[j] + pf[j] / pp[j + 1] * (ms[j + 1] - mp[j + 1])
    return np.diff(ms)


def smoothed(rows, ch, d, k, q_E):
    out = np.zeros(len(rows))
    for seg in ch:
        ids = [rows[seg[0]]['before_id']] + [rows[i]['after_id'] for i in seg]
        y = np.array([d[i][1][:k].mean() for i in ids])
        p = (k * y + 1) / (k + 2)
        out[seg] = smooth(y, p * (1 - p) / k, q_E[seg])
    return out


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
    gain = lambda p, s: 2 * question_mean(p * T[s], q[s]) - question_mean(p**2, q[s])
    scale = lambda p, s: question_mean(p * T[s], q[s]) / question_mean(p**2, q[s])
    out = dict(chunks={s: len(rs) for s, rs in side.items()}, chains={s: len(c) for s, c in ch.items()},
               chunks_in_chains={s: sum(len(c) for c in ch[s]) for s in side}, signal_rms_points={s: 100 * signal[s]**.5 for s in side},
               share_of_32_endings_raw={s: gain(s32[s], s) / signal[s] for s in side})
    # movement size from states
    index = json.loads((RUN/'features-single/index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    load = lambda path, layers: torch.cat([torch.tensor(np.ascontiguousarray(np.load(path, mmap_mode='r')[:, k]), dtype=torch.float32) for k in layers], 1)
    fold = torch.tensor([fold_of(x) for x in q['fit']])
    rowsof = lambda rs, k: torch.tensor([prow[r[k + '_id']] for r in rs])
    size, out['movement_size_from_states'] = {}, {}
    for fname, S in (('plain state, depths 16+24+32', load(RUN/'features/prefix_states.npy', (16, 24, 32))),
                     ('judge question state, depths 16+20+24', load(RUN/'features-single/probe_states_judge.npy', (16, 20, 24)))):
        xt = S[rowsof(side['fit'], 'after')] - S[rowsof(side['fit'], 'before')]
        xd = S[rowsof(side['development'], 'after')] - S[rowsof(side['development'], 'before')]
        a_tr, a_dv = abs(y['fit']), abs(y['development'])
        o, v, info = best(*fit(xt, a_tr, xd, fold), a_tr, a_dv, q['fit'], q['development'], center=True)
        size[fname] = dict(fit=np.clip(o, .003, None), development=np.clip(v, .003, None))
        out['movement_size_from_states'][fname] = info
    base = float(np.mean(y['fit']**2))
    print(json.dumps({k: v for k, v in out.items()}, default=float), flush=True)
    res = {}
    for k in KS:
        row = {}
        plain = {s: g(rs, 0, k) for s, rs in side.items()}
        s0 = scale(plain['fit'], 'fit')
        row['plain'] = dict(shrink=s0, fit=gain(s0 * plain['fit'], 'fit') / signal['fit'], development=gain(s0 * plain['development'], 'development') / signal['development'])
        variants = {'flat': [(None, 0.)], 'oracle': [(None, None)]}
        variants.update({'state: ' + n: [(n, a) for a in AS] for n in size})
        keep = {}
        for vname, options in variants.items():
            top = None
            for n, a in options:
                for c in CS:
                    qv = {}
                    for s in side:
                        if a is None:
                            qv[s] = c * (y[s]**2 + 1e-5)
                        elif n is None:
                            qv[s] = np.full(len(y[s]), c * base)
                        else:
                            m2 = size[n][s]**2 * base / np.mean(size[n]['fit']**2)
                            qv[s] = c * (a * m2 + (1 - a) * base)
                    p = smoothed(side['fit'], ch['fit'], d, k, qv['fit'])
                    sc = scale(p, 'fit')
                    val = gain(sc * p, 'fit')
                    if top is None or val > top[0]:
                        top = (val, c, a, sc, qv)
            val, c, a, sc, qv = top
            pd = sc * smoothed(side['development'], ch['development'], d, k, qv['development'])
            keep[vname] = pd
            row[vname] = dict(c=c, a=a, shrink=sc, fit=val / signal['fit'], development=gain(pd, 'development') / signal['development'])
        names = list(keep)
        def stat(i, rl):
            sig = question_mean(s32['development'][i] * T['development'][i], rl)
            f = lambda p: (2 * question_mean(p[i] * T['development'][i], rl) - question_mean(p[i]**2, rl)) / sig
            return [f(s0 * plain['development'])] + [f(keep[n]) for n in names]
        lo, hi = bootstrap(stat, q['development'], 1000)
        row['development_intervals'] = {n: [float(a), float(b)] for n, a, b in zip(['plain'] + names, lo, hi)}
        res[k] = row
        print(json.dumps({k: row}, default=float), flush=True)
    out['share_of_true_signal_by_endings_per_endpoint'] = res
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
