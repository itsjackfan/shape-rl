"""GRPO gives every token the same advantage, so a chunk's credit under GRPO is proportional to its length. This file scores that
baseline and the smoother with a token clock (jump probability proportional to chunk length) beside the learned sizes. E=chunks.
  token_clock.py --sizes size-study2.npz --output JSON
"""
import argparse
import json
from pathlib import Path

import numpy as np

from scorecard import bootstrap, question_mean
from smoother import load, share


def spread(D, w):
    """A rollout's advantage (own grade minus group mean) spread over its chunks in proportion to the weights w[side]."""
    out = {}
    for s in D.side:
        out[s] = np.zeros(len(w[s]))
        for seg, c in zip(D.ch[s], D.ids[s]):
            out[s][seg] = (D.d[c[-1]][1][0] - D.d[c[0]][1][:8].mean()) * w[s][seg] / w[s][seg].sum()
    return out


def grpo_credit(D):
    """GRPO's own chunk credit per side: the advantage spread equally per chunk, and equally per token."""
    n = {s: np.array([r['end'] - r['start'] for r in rs], float) for s, rs in D.side.items()}
    return spread(D, {s: np.ones(len(v)) for s, v in n.items()}), spread(D, n)


def main(args):
    D = load(test=True)
    sides, others = list(D.side), [s for s in D.side if s != 'fit']
    saved = np.load(args.sizes)
    n = {s: np.array([r['end'] - r['start'] for r in rs], float) for s, rs in D.side.items()}
    per_chunk, per_token = grpo_credit(D)
    keep = {}
    for name, p in (('GRPO credit, equal per chunk', per_chunk), ('GRPO credit, equal per token', per_token)):
        sc = question_mean(p['fit'] * D.T['fit'], D.q['fit']) / question_mean(p['fit']**2, D.q['fit'])
        keep[name] = np.concatenate([sc * p[s] for s in others])
    out = dict(mean_tokens_per_chunk={s: float(n[s].mean()) for s in sides}, corr_tokens_with_size={s: float(np.corrcoef(n[s], abs(D.y[s]))[0, 1]) for s in sides},
               corr_sqrt_tokens_with_size={s: float(np.corrcoef(np.sqrt(n[s]), abs(D.y[s]))[0, 1]) for s in sides}, share={})
    clip = lambda name: {s: np.clip(abs(saved[f'size/{name}/{s}']), .003, None) for s in sides}
    for name, size in (('smoother, equal sizes', None), ('smoother, token clock', {s: np.sqrt(n[s]) for s in sides}),
                       ('smoother, position and token statistics', clip('network, position and token statistics (no hidden state)')),
                       ('smoother, stack with plain states', clip('stack without the judge question (no extra forward pass)')),
                       ('smoother, ridge on plain states', clip('ridge, plain states'))):
        out['share'][name], p = share(D, 'own', size)
        keep[name] = np.concatenate([p[s] for s in others])
    T, s32 = np.concatenate([D.T[s] for s in others]), np.concatenate([D.s32[s] for s in others])
    qq = np.concatenate([np.char.add(s + ':', D.q[s].astype(str)) for s in others])
    names = list(keep)
    base = names.index('GRPO credit, equal per token')
    def stat(i, rl):
        sig = question_mean(s32[i] * T[i], rl)
        sh = [(2 * question_mean(keep[m][i] * T[i], rl) - question_mean(keep[m][i]**2, rl)) / sig for m in names]
        return sh + [x - sh[base] for x in sh]
    point = stat(np.arange(len(T)), qq)
    lo, hi = bootstrap(stat, qq, 2000)
    out['development_and_test_together'] = {m: dict(value=float(v), low=float(a), high=float(b)) for m, v, a, b in zip(names + [m + ' minus GRPO per token' for m in names], point, lo, hi)}
    print(json.dumps(out, indent=1, default=float))
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--sizes', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
