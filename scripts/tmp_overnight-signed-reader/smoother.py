"""Chunk credit from sparse outcomes and per-chunk sizes: data and scoring shared by the size studies. E=chunks, J=endpoints, G=value grid.

A solution is a chain of measured endpoints. The grid smoother (hybrid2.grid_credit) takes outcome counts at some endpoints and a
jump probability per chunk set by a size, and returns posterior-mean credit. Observation plans:
  own    8 endings at the question alone (the GRPO group) and the rollout's own grade as the exact last value; nothing in between
  eight  8 graded endings at every endpoint
The own grade is stood in for by draw 0 at the last endpoint, the group by draws 0-7 at the first. Target T: credit from draws 32-63.
share(P) = (2 mean(P T) - mean(P^2)) / mean(credit(draws 0-31) T), question-equal; smoother parameters are tuned on the fitting side.
"""
import itertools
from types import SimpleNamespace

import numpy as np

from answer_shift import draws
from hybrid2 import V_G, VC_G, beta_kernel, grid_credit
from hybrid_ceiling import AS, chains
import pyarrow.parquet as pq

from osr_data import CREDIT, DATA, GROUPS, column, load_panel
from scorecard import question_mean

PLANS = dict(own=(lambda n: [8] + [0] * (n - 2) + [1], True), eight=(lambda n: [8] * n, False))
C_GRID, DRIFT, JUMP, TAU = (.03, .1, .2, .4, .8), (None, 100.), (1., 3., 10.), (.7, 1., 1.5, 2.5, 4.)


def spent_test_rows():
    """Chunks of the test split, opened by the first reader on 2026-12-08 04:33 EST: a second development panel from then on."""
    groups = {r['before_id'] + '>' + r['after_id']: r for r in pq.read_table(DATA/'full/test/chunks.parquet', columns=GROUPS).to_pylist()}
    out = []
    for r in pq.read_table(DATA/'final-credit/test/chunks.parquet', columns=CREDIT).to_pylist():
        key = r['before_id'] + '>' + r['after_id']
        out.append(dict(key=key, split='test', question=r['prompt_id'], before_id=r['before_id'], after_id=r['after_id'], label=r['credit'],
                        start=r['start'], end=r['end'], edge_index=r['edge_index'], group=groups[key]['group_for_uncertainty'], primary=True))
    return out


def load(test=False):
    panel = [r for r in load_panel() if r['primary']]
    d = {**draws('train'), **draws('development'), **(draws('test') if test else {})}
    panel = [r for r in panel if r['before_id'] in d and r['after_id'] in d]
    side = dict(fit=[r for r in panel if r['split'] != 'development'], development=[r for r in panel if r['split'] == 'development'])
    if test:
        side['test'] = [r for r in spent_test_rows() if r['before_id'] in d and r['after_id'] in d]
    g = lambda rs, a, b: np.array([d[r['after_id']][1][a:b].mean() - d[r['before_id']][1][a:b].mean() for r in rs])
    D = SimpleNamespace(side=side, d=d, q={s: column(rs, 'question') for s, rs in side.items()}, y={s: column(rs, 'label') for s, rs in side.items()},
                        T={s: g(rs, 32, 64) for s, rs in side.items()}, s32={s: g(rs, 0, 32) for s, rs in side.items()}, ch={s: chains(rs) for s, rs in side.items()})
    D.signal = {s: question_mean(D.s32[s] * D.T[s], D.q[s]) for s in side}
    D.ids = {s: [[side[s][seg[0]]['before_id']] + [side[s][i]['after_id'] for i in seg] for seg in D.ch[s]] for s in side}
    hist = np.bincount(np.round(np.concatenate([[d[i][1].mean() for i in c] for c in D.ids['fit']]) * 50).astype(int), minlength=51) + 1.
    D.prior, D.kernels = hist / hist.sum(), {k: beta_kernel(k) for k in JUMP + (100.,)}
    return D


def gain(D, p, s):
    return 2 * question_mean(p * D.T[s], D.q[s]) - question_mean(p**2, D.q[s])


def likelihoods(D, s, plan):
    counts, exact = PLANS[plan] if isinstance(plan, str) else plan
    out = []
    for c in D.ids[s]:
        n_J = np.array(counts(len(c)))[:, None]
        s_J = np.array([D.d[i][1][:n].sum() for i, n in zip(c, n_J[:, 0])])[:, None]
        l = VC_G[None]**s_J * (1 - VC_G[None])**(n_J - s_J)
        if exact:
            l[-1] = VC_G**50 if D.d[c[-1]][1][0] else (1 - VC_G)**50
        out.append(l)
    return out


def share(D, plan, size=None, a_opts=AS, level=None):
    """Tune the smoother on the fitting side for one size reader (size[s] per chunk; None = equal sizes) and score both sides.
    level[s] = per chain (value read per endpoint with NaN where there is none, its error sd): a Gaussian observation of the value,
    its sd widened by a tuned factor. Returns the score record and the predictions of every side but the fitting side."""
    like = {s: likelihoods(D, s, plan) for s in D.side}
    rel = None if size is None else {s: size[s]**2 / np.mean(size['fit']**2) for s in D.side}

    def pred(s, a, c, ks, kb, tau=None):
        w = np.full(len(D.y[s]), min(1., c)) if rel is None else np.minimum(1., c * (a * rel[s] + 1 - a))
        p = np.zeros(len(D.y[s]))
        for i, (seg, lk) in enumerate(zip(D.ch[s], like[s])):
            if tau is not None:
                v_J, sd_J = level[s][i]
                z = np.where(np.isnan(v_J), 0., v_J)[:, None] - V_G[None]
                lk = lk * np.where(np.isnan(v_J)[:, None], 1., np.exp(-.5 * (z / (tau * sd_J[:, None]))**2))
            p[seg] = grid_credit(lk, w[seg], D.prior, D.kernels.get(ks), D.kernels[kb])
        return p

    top = None
    for params in itertools.product((0.,) if size is None else a_opts, C_GRID, DRIFT, JUMP, *([TAU] if level is not None else [])):
        p = pred('fit', *params)
        sc = question_mean(p * D.T['fit'], D.q['fit']) / question_mean(p**2, D.q['fit'])
        val = gain(D, sc * p, 'fit')
        if top is None or val > top[0]:
            top = (val, params, sc)
    val, params, sc = top
    preds = {s: sc * pred(s, *params) for s in D.side if s != 'fit'}
    return dict(params=list(params), shrink=sc, fit=val / D.signal['fit'], **{s: gain(D, p, s) / D.signal[s] for s, p in preds.items()}), preds
