"""Chunk credit at GRPO time: the reader's credit inside the filter that holds the rollout's own grade, its group and k graded
endings per endpoint. E=chunks, J=endpoints of a rollout, G=value grid.

The grid smoother (smoother.share) knows the rollout's own grade, its group of 8 and k graded endings per interior endpoint. It took
a reader's value as a level observation, which adds 0.005 to 0.009 at 8 endings on development: the reader's errors are shared
along a rollout, so its changes say more than its levels. Here the reader's credit moves the value between endpoints: before the
stay-or-jump step of chunk e the grid shifts by m x (reader's credit of e), and the reader's absolute credit (--size) sets, with
the chunk's length, where a jump is likely. Every parameter is tuned on the fitting side; the baseline is the same smoother with
no reader (length sets the jumps, no shift), at k and at k + 1 endings (the reader's pass costs less than one ending).
Readers (--reader):
  told      change of the value map of the reader's forecast of the reference letter
  own       no reference: change of the forecast of the letter the rollout itself ends with (the reader's self-supervised target),
            signed and scaled by the rollout's own grade
  revealed  what GRPO's rewards give: 'told' where a rollout of the group of 8 is right (its letter is then the reference),
            'own' elsewhere
  mcq_blend.py --root DIR --reads DIR --readers DIR --name NAME --file PT --reader revealed --ks 0 7 --output JSON [--save DIR]
"""
import os
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')   # one process per k; the arrays are 51 wide

import argparse
import itertools
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from answer_eval import held_out_share
from answer_smooth import logistic, sigmoid
from hybrid2 import V_G, VC_G
from hybrid_ceiling import AS
from mcq_data import load
from mcq_score import features
from scorecard import question_mean
from smoother import C_GRID, DRIFT, JUMP, gain, likelihoods

MOVES = (0., .5, 1., 1.5, 2., 3.)
TRUST = (.25, .5, 1.)   # with --trust the last parameter is the power on each move's evidence, not one move
LETTERS = 'ABCDEFGHIJ'


def told_read(D, z, odds=False):
    """The reader's credit with the reference letter: change of its value map, with one scale, both fitted on the fitting side.
    With odds, half the change of the map's log-odds with no fitted scale (the filter then moves the value's log-odds, see move)."""
    fit_ids = sorted({pid for c in D.ids['fit'] for pid in c})
    w = logistic(np.array([z[i] for i in fit_ids]), np.array([D.d[i][1].mean() for i in fit_ids]))
    value = (lambda x: (x @ w[:-1] + w[-1]) / 2) if odds else (lambda x: sigmoid(x, w))
    read = {s: np.zeros(len(D.y[s])) for s in D.side}
    for s in D.side:
        for seg, c in zip(D.ch[s], D.ids[s]):
            read[s][seg] = np.diff(value(np.array([z[i] for i in c])))
    sc = 1. if odds else question_mean(read['fit'] * D.T['fit'], D.q['fit']) / question_mean(read['fit']**2, D.q['fit'])
    return {s: sc * v for s, v in read.items()}, dict(value_map=list(w), scale=sc)


def own_read(D, z, saved, odds=False):
    """Credit read with no reference: the change of the reader's forecast of the letter this rollout itself ends with, signed and
    scaled by the rollout's own grade. The value map is fitted to the share of the fitting side's endings that give that letter;
    the two scales (right and wrong rollouts) are fitted on the fitting side. A rollout whose boxed answer is no option letter has
    no such forecast: its read is zero. With odds, half the change of the forecast's log-odds, with the same sign and the ratio of the two scales."""
    at, probs = {p: i for i, p in enumerate(saved['pid'])}, saved['probs'].numpy()
    logit = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))) / 4
    own = {s: [D.d[c[-1]][0][0] for c in D.ids[s]] for s in D.side}
    feats = {s: [np.array([[logit(probs[at[i], LETTERS.index(o)]), z[i][-1]] for i in c]) if o in LETTERS else None for c, o in zip(D.ids[s], own[s])] for s in D.side}
    w = logistic(np.concatenate(feats['fit']), np.concatenate([[(D.d[i][0] == o).mean() for i in c] for c, o in zip(D.ids['fit'], own['fit'])]))
    change, right, lift = ({s: np.zeros(len(D.y[s])) for s in D.side} for _ in range(3))
    for s in D.side:
        for seg, c, f in zip(D.ch[s], D.ids[s], feats[s]):
            change[s][seg], right[s][seg] = 0. if f is None else np.diff(sigmoid(f, w)), D.d[c[-1]][1][0]
            lift[s][seg] = 0. if f is None else np.diff(f @ w[:-1] + w[-1]) / 2
    keep = {s: right[s] > 0 for s in D.side}
    scale = [sign * question_mean(change['fit'] * D.T['fit'], D.q['fit'], k) / question_mean(change['fit']**2, D.q['fit'], k) for sign, k in ((1, keep['fit']), (-1, ~keep['fit']))]
    read = {s: np.where(keep[s], 1., -scale[1] / scale[0]) * lift[s] if odds else np.where(keep[s], scale[0], -scale[1]) * change[s] for s in D.side}
    return read, dict(value_map=list(w), scale_right=scale[0], scale_wrong=scale[1])


def move(d):
    """Where the grid points land after a shift of d: the lower neighbour and the weight of the upper one. With S['odds'], d
    shifts the log-odds of each grid value (ends held at .005 and .995), so the same read moves a value near 0 or 1 less."""
    if S.get('odds'):
        v = np.clip(V_G, .005, .995)
        d = 1 / (1 + np.exp(-(np.log(v / (1 - v)) + d))) - v
    t = np.clip(V_G + d, 0, 1) * (len(V_G) - 1)
    lo = np.minimum(t.astype(int), len(V_G) - 2)
    return lo, t - lo


def posterior(like_JG, jump_I, shift_I, prior_G, D, J, evidence=False):
    """Posterior of the value at every endpoint of one chain: hybrid2.grid_posterior with a shift of the value before each transition.
    With evidence, also the log probability of the chain's outcomes under these settings."""
    n, G = len(like_JG), len(V_G)
    step = lambda x, p: (1 - p) * (x if D is None else x @ D) + p * (x @ J)
    back = lambda x, p: (1 - p) * (x if D is None else D @ x) + p * (J @ x)
    mv = [move(d) for d in shift_I]
    alpha = np.empty((n, G))
    a = prior_G / prior_G.sum() * like_JG[0]
    alpha[0], log_z = a / a.sum(), np.log(a.sum())
    for j in range(1, n):
        lo, f = mv[j - 1]
        a = step(np.bincount(lo, alpha[j - 1] * (1 - f), G) + np.bincount(lo + 1, alpha[j - 1] * f, G), jump_I[j - 1]) * like_JG[j]
        alpha[j], log_z = a / a.sum(), log_z + np.log(a.sum())
    gamma, b = alpha.copy(), np.ones(G)
    for j in range(n - 2, -1, -1):
        lo, f = mv[j]
        b = back(like_JG[j + 1] * b, jump_I[j])
        b = b[lo] * (1 - f) + b[lo + 1] * f
        b = b / b.sum()
        g = alpha[j] * b
        gamma[j] = g / g.sum()
    return (gamma, log_z) if evidence else gamma


def credit(*chain):
    """Posterior-mean credit per chunk of one chain."""
    return np.diff(posterior(*chain) @ V_G)


def root_message(like_JG, jump_I, shift_I, D, J):
    """What the later endpoints of a chain say about the value at its first endpoint: the backward message of posterior()."""
    back = lambda x, p: (1 - p) * (x if D is None else D @ x) + p * (J @ x)
    b = np.ones(len(V_G))
    for j in range(len(like_JG) - 2, -1, -1):
        lo, f = move(shift_I[j])
        b = back(like_JG[j + 1] * b, jump_I[j])
        b = b[lo] * (1 - f) + b[lo + 1] * f
        b = b / b.sum()
    return b


def uniform(k):
    """Outcome likelihoods per side and chain: the group at the question alone, k endings per chunk end, the own grade at the end."""
    D = S['D']
    return {s: likelihoods(D, s, (lambda n: [S['group']] + [k] * (n - 2) + [1], True)) for s in D.side}


def tuned(like, rel, moves):
    """The filter on outcome likelihoods like[s], tuned on the fitting side: (parameters, shrink, prediction per side)."""
    D, read, trust = S['D'], S['read'], S.get('trust') and len(moves) > 1
    if S.get('leave_out'):   # the group's grades at the question alone, without the rollouts whose grade the filter holds as a last value
        like = {s: [np.vstack([S['others'][s][i][None], lk[1:]]) for i, lk in enumerate(like[s])] for s in D.side}

    def pred(s, a, c, ks, kb, m):
        w_E = np.minimum(1., c * (a * rel[s] + 1 - a))
        p, kernels = np.zeros(len(D.y[s])), (D.kernels.get(ks), D.kernels[kb])
        if S.get('tree'):   # the endings of the question's other measured rollouts also inform the value at the question alone
            flat = np.ones((1, len(V_G)))   # a sibling's own grade is left out here when the group's grades already hold it
            msg = [root_message(lk if S.get('leave_out') else np.vstack([lk[:-1], flat]), w_E[seg], (1. if trust else m) * read[s][seg], *kernels)
                   for seg, lk in zip(D.ch[s], like[s])]
        for i, (seg, lk) in enumerate(zip(D.ch[s], like[s])):
            prior = D.prior * np.prod([msg[b] for b in S['siblings'][s][i]], 0) if S.get('tree') else D.prior
            if trust:   # how far the reader's credit moves the value is weighed per rollout by what its outcomes say
                runs = [posterior(lk, w_E[seg], x * read[s][seg], prior, *kernels, evidence=True) for x in MOVES]
                weight = np.exp(m * (np.array([z for _, z in runs]) - max(z for _, z in runs)))
                p[seg] = sum(w * np.diff(g @ V_G) for w, (g, _) in zip(weight / weight.sum(), runs))
            else:
                p[seg] = credit(lk, w_E[seg], m * read[s][seg], prior, *kernels)
        return p
    top = None
    for params in itertools.product(AS, C_GRID, DRIFT, JUMP, TRUST if trust else moves):
        p = pred('fit', *params)
        sc = question_mean(p * D.T['fit'], D.q['fit']) / question_mean(p**2, D.q['fit'])
        val = gain(D, sc * p, 'fit')
        if top is None or val > top[0]:
            top = (val, params, sc)
    _, params, sc = top
    return dict(params=list(params), shrink=sc), {s: sc * pred(s, *params) for s in D.side}


def one(k):
    D = S['D']
    held = lambda p: {s: v for s, v in p.items() if s != 'fit'}
    arms = dict(filter=tuned(uniform(k), S['rel'], MOVES), **{f'no reader, {j} endings': tuned(uniform(j), S['by_tokens'], (0.,)) for j in (k, k + 1)})
    rec = dict(k=k, **{name: dict(maps, fit=gain(D, p['fit'], 'fit') / D.signal['fit'], held_out=held_out_share(D, held(p)),
                                  filter_minus_this=held_out_share(D, held(arms['filter'][1]), held(p))) for name, (maps, p) in arms.items()})
    print(json.dumps(rec, default=float), flush=True)
    if S['save']:
        (S['save']/f'k{k}.json').write_text(json.dumps(dict(maps=dict(arms['filter'][0], reader=S['maps'], k=k), **{s: list(v) for s, v in arms['filter'][1].items()},
                                                            beside={name: {s: list(v) for s, v in p.items()} for name, (_, p) in arms.items() if name != 'filter'}), default=float))
    return rec


def setup(args):
    """Load the data and the reader's credit into S; returns the header of the output record."""
    D = load(args.root)
    z = features(D, args.reads, args.readers)[args.name]
    read, maps = told_read(D, z, args.odds)
    if args.reader != 'told':
        own, own_maps = own_read(D, z, torch.load(args.file, weights_only=False), args.odds)
        revealed = {s: np.zeros(len(D.y[s]), bool) for s in D.side}
        for s in D.side:   # the reference is known at GRPO time when a rollout of the group of 8 is right
            for seg, c in zip(D.ch[s], D.ids[s]):
                revealed[s][seg] = args.reader == 'revealed' and D.d[c[0]][1][:8].any()
        read = {s: np.where(revealed[s], read[s], own[s]) for s in D.side}
        maps = dict(told=maps, own=own_maps, chunks_with_revealed_reference={s: float(v.mean()) for s, v in revealed.items()})
    tokens = {s: np.array([r['end'] - r['start'] for r in D.side[s]], float) for s in D.side}
    by_tokens, by_read = ({s: v[s] / v['fit'].mean() for s in D.side} for v in (tokens, {s: abs(v) for s, v in read.items()}))
    known = {s: abs(D.s32[s]) / abs(D.s32['fit']).mean() for s in D.side}   # a ceiling: the size of the credit measured by endings 0-31
    rel = dict(tokens=by_tokens, read=by_read, both={s: (by_tokens[s] + by_read[s]) / 2 for s in D.side}, known=known)[args.size]
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
    maps = dict(maps, size=args.size, prior=list(D.prior), mean_tokens=tokens['fit'].mean(), mean_abs_read=abs(read['fit']).mean())   # what mcq_credit.py needs
    question = {s: [D.side[s][seg[0]]['question'] for seg in D.ch[s]] for s in D.side}
    siblings = {s: [[b for b, q in enumerate(qs) if q == mine and b != i] for i, mine in enumerate(qs)] for s, qs in question.items()}
    others = {s: [] for s in D.side}
    for s in D.side:
        draw = [int(D.side[s][seg[0]]['path'].split(':')[1]) for seg in D.ch[s]]
        for i, ids in enumerate(D.ids[s]):
            held = {draw[i]} | ({draw[b] for b in siblings[s][i]} if args.tree else set())
            g = np.array([x for j, x in enumerate(D.d[ids[0]][1][:args.group]) if j not in held])
            others[s].append(VC_G**g.sum() * (1 - VC_G)**(len(g) - g.sum()))
    S.update(D=D, read=read, rel=rel, by_tokens=by_tokens, maps=maps, save=args.save, group=args.group, tree=args.tree, siblings=siblings,
             leave_out=args.leave_out, others=others, trust=args.trust, odds=args.odds)
    return dict(reader=args.reader, name=args.name, size=args.size, maps=maps, reader_alone=held_out_share(D, {s: read[s] for s in D.side if s != 'fit'}))


def main(args):
    out = setup(args)
    print(json.dumps(out, default=float), flush=True)
    with Pool(len(args.ks)) as pool:
        out['by_k'] = pool.map(one, args.ks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


def arguments(doc):
    parser = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('root', 'reads', 'readers', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--name', required=True, help='name of the reader among mcq_score.features')
    parser.add_argument('--file', type=Path, help="the reader's file (own, revealed)")
    parser.add_argument('--reader', choices=('told', 'own', 'revealed'), default='told')
    parser.add_argument('--size', choices=('tokens', 'read', 'both', 'known'), default='both',
                        help="what sets a chunk's chance of a jump: its length, the reader's absolute credit, their mean, or (a ceiling) the measured size of its credit")
    parser.add_argument('--group', type=int, default=8, help='rollouts from the question alone that the filter sees (8 = the GRPO group; more is an upper reference)')
    parser.add_argument('--save', type=Path, help='folder for the per-chunk predictions (mcq_confirm.py --predictions)')
    parser.add_argument('--tree', action='store_true', help="the endings of a question's other measured rollouts also inform the value at the question alone")
    parser.add_argument('--trust', action='store_true', help="average over how far the reader's credit moves the value, each move weighed per rollout by the evidence of its outcomes")
    parser.add_argument('--odds', action='store_true', help="the reader's credit moves the log-odds of the value, not the value")
    parser.add_argument('--leave-out', action='store_true', help="the group's grades at the question alone leave out the rollouts whose own grade the filter holds as a last value")
    return parser


S = {}
if __name__ == '__main__':
    parser = arguments(__doc__)
    parser.add_argument('--ks', type=int, nargs='+', default=[0, 1, 2, 4, 6, 8])
    main(parser.parse_args())
