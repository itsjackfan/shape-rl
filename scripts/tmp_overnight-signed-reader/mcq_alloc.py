"""Where the sampled endings go: the filter of mcq_blend.py with endings placed by its own posterior. J=endpoints of a rollout,
G=value grid, A=further endings at one chunk end.

Uniform sampling spends k endings at every chunk end, also where the reader, the group and the own grade already pin the value
near 0 or 1. Here every chunk end first gets a pilot of k0 endings. Then, in each round, the filter gives the posterior of the
value at each chunk end from every ending drawn so far (variance s2, expected noise of one ending b2 = E[v (1 - v)]), and a chunk
end gets every further ending, up to the round's step, whose expected cut of that variance, s2 b2 / (b2 + a s2) from a - 1 to a
endings, exceeds one threshold. With --per-token the cut is divided by the ending's expected length (a line in the rollout's own
remaining tokens, fitted on the fitting side), so the rule buys variance per token. The threshold is set on the fitting side so
that the rule spends a mean budget there; on every other side the cost is what the rule spends. Cost is counted in new tokens:
spent = 64 x (tokens of the endings a plan reads) / (tokens of all 64 endings at the same chunk ends), so k endings everywhere
cost about k. The final filter reads all endings drawn. Endings are draws 0-31 in order, so at most 32 per chunk end. Arms: with
the reader (its credit moves the value and sets the jumps) and with no reader, each beside the uniform plan.
With --stop (forced-answer reads of mcq_cut.py) an ending stops at the first of --stop-at new tokens where the largest letter
probability of the read is at least --stop-confidence: its grade is then the read's letter against the reference, and it costs
the tokens to the read. Every ending that reaches a read pays the read's READ tokens. Dense sampling keeps its full cost.
  mcq_alloc.py --root DIR --reads DIR --readers DIR --name NAME --file PT --reader revealed --pilots 2 --steps 32 4,32 --budgets 6 7
               --output JSON [--save DIR] [--lengths JSONL ...] [--per-token]
"""
import os
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')

import json
import math
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from answer_eval import held_out_share
from hybrid2 import V_G, VC_G
from mcq_blend import MOVES, S, arguments, posterior, setup, tuned, uniform
from smoother import gain

CAP = 32   # draws 0-31 are the endings a plan may use; draws 32-63 measure the target
LETTERS, READ = 'ABCDEFGHIJ', 4   # a forced-answer read: three cue tokens and one new token


def likes(s, counts_s):
    """smoother.likelihoods with its own number of endings at every endpoint."""
    D, out = S['D'], []
    for c, n_J in zip(D.ids[s], counts_s):
        s_J = np.array([D.d[i][1][:n].sum() for i, n in zip(c, n_J)])
        l = VC_G[None]**s_J[:, None] * (1 - VC_G[None])**(n_J - s_J)[:, None]
        l[-1] = VC_G**50 if D.d[c[-1]][1][0] else (1 - VC_G)**50
        out.append(l)
    return out


def stops(args, length):
    """Tokens paid per ending of draws 0-31 under --stop, and the grades of stopped endings set to their read's (in D.d)."""
    D, paid, done = S['D'], {i: v[:CAP].astype(float) for i, v in length.items()}, set()
    interior = {i for s in D.side for ids in D.ids[s] for i in ids[1:-1]}   # the group's rollouts and the own grade are no endings of ours
    parts = [torch.load(f) for folder in args.stop for f in sorted(folder.glob('part-*.pt'))]
    for n, at in enumerate(sorted(args.stop_at)):
        for part in parts:
            for pid, d, cap, o, lp in zip(part['pid'], part['draw'], part['cap'], part['options'], part['logp_ZO']):
                if cap != at or pid not in interior or d >= CAP or (pid, d) in done:
                    continue
                p = torch.softmax(lp[:o].double(), -1)
                paid[pid][d] += READ
                if float(p.max()) >= args.stop_confidence:
                    done.add((pid, d))
                    paid[pid][d] = at + READ * (n + 1)
                    D.d[pid][1][d] = float(LETTERS[int(p.argmax())] == D.questions[pid.split(':')[0]]['gold'])
    return paid, len(done)


def costs(args):
    """Per side and chain, at interior endpoints: cumulative tokens of draws 0-31, tokens of all 64 draws, and the expected length
    of an ending relative to the fitting side's mean (a line in the rollout's own remaining tokens, fitted on the fitting side)."""
    D = S['D']
    length = {r['pid']: np.array(r['lengths']) for f in args.lengths or [args.root/'ending-lengths.jsonl'] for r in map(json.loads, f.open())}
    paid, stopped = stops(args, length) if args.stop else ({i: v[:CAP] for i, v in length.items()}, 0)
    cum = {s: [np.array([np.concatenate([[0], np.cumsum(paid[i])]) for i in ids[1:-1]]) for ids in D.ids[s]] for s in D.side}
    dense = {s: [np.array([length[i].sum() for i in ids[1:-1]]) for ids in D.ids[s]] for s in D.side}
    left = {s: [np.array([D.side[s][seg[-1]]['end'] - D.side[s][i]['end'] for i in seg[:-1]], float) for seg in D.ch[s]] for s in D.side}
    x, y = np.concatenate(left['fit']), np.concatenate(dense['fit']) / 64
    slope, start = np.polyfit(x, y, 1)
    S.update(cum=cum, dense=dense, weight={s: [y.mean() / np.maximum(start + slope * v, y.mean() / 10) for v in left[s]] for s in D.side})
    return dict(mean_ending_tokens=float(y.mean()), line=[float(start), float(slope)], correlation=float(np.corrcoef(x, y)[0, 1]), stopped_endings=stopped)


def further(g_JG, step, lam, weight=1.):
    """Endings one round adds at each interior endpoint: every one, up to step, whose expected cut of the value's posterior
    variance (times weight) exceeds lam. g_JG is the filter's posterior at the endpoints of one chain."""
    mean = g_JG @ V_G
    s2 = (g_JG @ V_G**2 - mean**2)[:, None]
    b2 = np.maximum(mean * (1 - mean) - s2[:, 0], 1e-6)[:, None]
    a_A = np.arange(1, step + 1)
    cut_JA = (s2**2 * b2 / ((b2 + (a_A - 1) * s2) * (b2 + a_A * s2)))[1:-1]
    return (cut_JA * weight > lam).sum(1)


def place(s, k0, lam, steps, rel, params, per_token):
    """Endings per endpoint of every chain of one side: the pilot, then per round every further ending worth more than lam."""
    D, read = S['D'], S['read']
    a, c, ks, kb, m = params
    w_E = np.minimum(1., c * (a * rel[s] + 1 - a))
    counts_s = [np.array([S['group']] + [k0] * (len(ids) - 2) + [1]) for ids in D.ids[s]]
    for step in steps:
        for seg, lk, n_J, weight in zip(D.ch[s], likes(s, counts_s), counts_s, S['weight'][s]):
            g_JG = posterior(lk, w_E[seg], m * read[s][seg], D.prior, D.kernels.get(ks), D.kernels[kb])
            n_J[1:-1] = np.minimum(n_J[1:-1] + further(g_JG, step, lam, weight[:, None] if per_token else 1.), CAP)
    return counts_s


def spent(s, counts_s):
    """Cost of a plan on one side in endings per chunk end, counted in tokens."""
    used = sum(cum[np.arange(len(cum)), n_J[1:-1]].sum() for cum, n_J in zip(S['cum'][s], counts_s))
    return float(64 * used / sum(d.sum() for d in S['dense'][s]))


def threshold(budget, *plan):
    """The smallest threshold (to bisection accuracy) at which the rule spends at most the budget per chunk end of the fitting side."""
    lo, hi = 1e-10, 1.
    for _ in range(50):
        lam = math.sqrt(lo * hi)
        lo, hi = (lam, hi) if spent('fit', place('fit', plan[0], lam, *plan[1:])) > budget else (lo, lam)
    return hi


def arm(task):
    """One (kind, reader, k0, steps, per_token, budgets) task: the uniform plan at each budget, or the placed plan with a pilot of k0."""
    kind, reader, k0, steps, per_token, budgets = task
    D = S['D']
    rel, moves = (S['rel'], MOVES) if reader else (S['by_tokens'], (0.,))
    out = []
    if kind == 'placed':
        params = tuned(uniform(k0), rel, moves)[0]['params']
    for b in budgets:
        if kind == 'uniform':
            maps, p = tuned(uniform(b), rel, moves)
            cs = {s: [np.array([S['group']] + [b] * (len(ids) - 2) + [1]) for ids in D.ids[s]] for s in D.side}
            rec = {}
        else:
            lam = threshold(b, k0, steps, rel, params, per_token)
            cs = {s: place(s, k0, lam, steps, rel, params, per_token) for s in D.side}
            maps, p = tuned({s: likes(s, cs[s]) for s in D.side}, rel, moves)
            rec = dict(pilot=k0, steps=list(steps), per_token=per_token, threshold=lam, pilot_params=list(params))
        held = [s for s in D.side if s != 'fit']
        n_Z = np.concatenate([n_J[1:-1] for s in held for n_J in cs[s]])
        used = sum(cum[np.arange(len(cum)), n_J[1:-1]].sum() for s in held for cum, n_J in zip(S['cum'][s], cs[s]))
        rec = dict(kind=kind, reader=reader, budget=b, **rec, **maps, fit=gain(D, p['fit'], 'fit') / D.signal['fit'],
                   spent=dict({s: spent(s, cs[s]) for s in D.side}, held_out=float(64 * used / sum(d.sum() for s in held for d in S['dense'][s]))),
                   endings_per_chunk_end=float(n_Z.mean()), chunk_ends_with_no_ending=float((n_Z == 0).mean()), chunk_ends_at_the_limit=float((n_Z == CAP).mean()),
                   counts={s: [n_J.tolist() for n_J in cs[s]] for s in D.side}, p={s: list(v) for s, v in p.items()})
        print(json.dumps({k: v for k, v in rec.items() if k not in ('p', 'counts')}, default=float), flush=True)
        out.append(rec)
    return out


def main(args):
    out = setup(args)
    out['ending_length'] = costs(args)
    D, bs = S['D'], args.budgets
    more = sorted(set(bs + [b + 1 for b in bs]))
    whole = sorted({math.ceil(b) for b in bs})
    tasks = ([('uniform', True, 0, None, None, [b]) for b in whole] + [('uniform', False, 0, None, None, [b]) for b in sorted(set(whole + [b + 1 for b in whole]))]
             + [('placed', r, k0, steps, args.per_token, [b for b in (bs if r else more) if b > k0]) for r in (True, False) for k0 in args.pilots for steps in args.steps])
    with Pool(min(len(tasks), os.cpu_count())) as pool:
        arms = [rec for recs in pool.map(arm, tasks, chunksize=1) for rec in recs]
    held = lambda rec: {s: np.array(v) for s, v in rec['p'].items() if s != 'fit'}
    find = lambda kind, reader, b, k0=None, steps=None: next((r for r in arms if (r['kind'], r['reader'], r['budget'], r.get('pilot'), r.get('steps')) == (kind, reader, b, k0, steps)), None)
    for rec in arms:
        rec['held_out'] = held_out_share(D, held(rec))
        if rec['kind'] == 'placed' and rec['reader']:
            b, k0, steps = rec['budget'], rec['pilot'], rec['steps']
            beside = {'uniform, reader': find('uniform', True, math.ceil(b)), 'uniform, no reader': find('uniform', False, math.ceil(b)),
                      'uniform, no reader, one more': find('uniform', False, math.ceil(b) + 1),
                      'placed, no reader': find('placed', False, b, k0, steps), 'placed, no reader, one more': find('placed', False, b + 1, k0, steps)}
            rec['minus'] = {name: held_out_share(D, held(rec), held(other)) for name, other in beside.items() if other}
            if args.save:
                args.save.mkdir(parents=True, exist_ok=True)
                maps = dict(params=rec['params'], shrink=rec['shrink'], reader=S['maps'], pilot=k0, steps=steps, pilot_params=rec['pilot_params'], threshold=rec['threshold'], budget=b,
                            per_token=rec['per_token'], ending_length=out['ending_length'], group=S['group'])
                name = f"pilot{k0}-steps{'-'.join(map(str, steps))}-budget{b:g}.json"
                plan = {i: int(n) for s in D.side if s != 'fit' for ids, n_J in zip(D.ids[s], rec['counts'][s]) for i, n in zip(ids[1:-1], n_J[1:-1])}
                (args.save/name).write_text(json.dumps(dict(maps=maps, **rec['p'], counts=rec['counts'], spent=rec['spent'], plan=plan,
                                                            beside={n: other['p'] for n, other in beside.items() if other}), default=float))
    out['arms'] = [{k: v for k, v in rec.items() if k not in ('p', 'counts')} for rec in arms]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--pilots', type=int, nargs='+', default=[2])
    parser.add_argument('--steps', type=lambda t: [int(x) for x in t.split(',')], nargs='+', default=[[CAP]], help="per plan, the most endings a round may add to a chunk end, e.g. 4,32")
    parser.add_argument('--budgets', type=float, nargs='+', default=[6., 7.])
    parser.add_argument('--lengths', type=Path, nargs='+', help='ending-lengths.jsonl of every cohort in --root (default: ROOT/ending-lengths.jsonl)')
    parser.add_argument('--per-token', action='store_true', help="divide an ending's expected cut by its expected length")
    parser.add_argument('--stop', type=Path, nargs='+', help='folders of forced-answer reads of the endings (mcq_cut.py), every cohort in --root')
    parser.add_argument('--stop-at', type=int, nargs='+', default=[512], help='new tokens at which an ending may stop')
    parser.add_argument('--stop-confidence', type=float, default=.9)
    main(parser.parse_args())
