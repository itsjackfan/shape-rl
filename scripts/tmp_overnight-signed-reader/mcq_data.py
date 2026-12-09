"""Measured chunk credit of the multiple-choice domain in the form the smoother and the scorers use (smoother.load's namespace).
E=chunks, J=endpoints of one measured rollout.

A measured rollout is a chain of endpoints: the question alone, every chunk end, and the whole rollout (value = its own grade).
Sides: 'fit', and two held-out panels of whole fields named as in the math domain ('development', 'test') so that its scorers
apply unchanged. T = credit from endings 32-63, s32 = credit from endings 0-31.
"""
import hashlib
import json
from types import SimpleNamespace

import numpy as np

from hybrid2 import beta_kernel
from scorecard import question_mean
from smoother import JUMP


def load(root):
    questions = {q['qid']: q for q in map(json.loads, (root/'questions.jsonl').open())}
    d = {}
    for r in map(json.loads, (root/'graded.jsonl').open()):
        gold = questions[r['pid'].split(':')[0]]['gold']
        d[r['pid']] = (np.array(list(r['letters'])), np.array([c == gold for c in r['letters']], float))
    side = dict(fit=[], development=[], test=[])
    panel = lambda q: 'fit' if q['side'] == 'fit' else ('development', 'test')[int(hashlib.sha256(('mcq-panel/' + q['field']).encode()).hexdigest()[:8], 16) % 2]
    for p in map(json.loads, (root/'paths.jsonl').open()):
        q = questions[p['qid']]
        ids = [p['qid']] + [f"{p['qid']}:{p['draw']}:{e}" for e in p['ends']] + [f"{p['qid']}:{p['draw']}:final"]
        marks = [0] + p['ends'] + [p['tokens']]
        if not all(i in d for i in ids):
            continue
        for j in range(len(ids) - 1):
            side[panel(q)].append(dict(
                question=p['qid'], group=q['field'], path=f"{p['qid']}:{p['draw']}", before_id=ids[j], after_id=ids[j + 1], start=marks[j], end=marks[j + 1]))
    col = lambda rs, k: np.array([r[k] for r in rs])
    g = lambda rs, a, b: np.array([d[r['after_id']][1][a:b].mean() - d[r['before_id']][1][a:b].mean() for r in rs])
    D = SimpleNamespace(side=side, d=d, questions=questions, q={s: col(rs, 'question') for s, rs in side.items()},
                        group={s: col(rs, 'group') for s, rs in side.items()}, y={s: g(rs, 0, 64) for s, rs in side.items()},
                        T={s: g(rs, 32, 64) for s, rs in side.items()}, s32={s: g(rs, 0, 32) for s, rs in side.items()})
    D.ch = {}
    for s, rs in side.items():
        path = col(rs, 'path')
        D.ch[s] = [list(np.flatnonzero(path == p)) for p in dict.fromkeys(path)]
    D.signal = {s: question_mean(D.s32[s] * D.T[s], D.q[s]) for s in side}
    D.ids = {s: [[side[s][seg[0]]['before_id']] + [side[s][i]['after_id'] for i in seg] for seg in D.ch[s]] for s in side}
    hist = np.bincount(np.round(np.concatenate([[d[i][1].mean() for i in c] for c in D.ids['fit']]) * 50).astype(int), minlength=51) + 1.
    D.prior, D.kernels = hist / hist.sum(), {k: beta_kernel(k) for k in JUMP + (100.,)}
    return D
