"""Does the credit read add to what GRPO has for free, and to a few sampled endings, in a plain least-squares stack? E=chunks.

Columns: the reader's credit (change of its value); the same with the value at the question alone replaced by a fitted blend of
the group of 8 rollouts and the read, and the value of the whole rollout by its own grade; GRPO's own per-token credit; the
difference of k sampled endings. Coefficients are fitted on the fitting side against the credit of endings 32-63, each question
weighing the same. Shares are of the true credit signal on the held-out side, whole fields resampled.
  mcq_stack.py --root DIR --reads DIR --readers DIR --reader NAME --output JSON
"""
import argparse
import json
from pathlib import Path

import numpy as np

from answer_eval import card, held_out_share
from answer_smooth import logistic, sigmoid
from mcq_data import load
from mcq_eval import HELD
from mcq_score import features
from token_clock import grpo_credit

KS = (1, 2, 4, 8)


def main(args):
    D = load(args.root)
    z = features(D, args.reads, args.readers)[args.reader]
    fit_ids = sorted({pid for c in D.ids['fit'] for pid in c})
    w = logistic(np.array([z[i] for i in fit_ids]), np.array([D.d[i][1].mean() for i in fit_ids]))
    value = lambda ids: sigmoid(np.array([z[i] for i in ids]), w)
    group = lambda c: D.d[c[0]][1][:8].mean()
    first = list({c[0]: c for c in D.ids['fit']}.values())   # one path per fitting question
    blend = np.linalg.lstsq(np.array([[1., group(c), value(c[:1])[0]] for c in first]), np.array([D.d[c[0]][1][32:].mean() for c in first]), rcond=None)[0]

    def change(s, anchored):
        p = np.zeros(len(D.y[s]))
        for seg, c in zip(D.ch[s], D.ids[s]):
            v = value(c)
            if anchored:
                v[0], v[-1] = np.clip(blend @ [1., group(c), v[0]], 0, 1), D.d[c[-1]][1][0]
            p[seg] = np.diff(v)
        return p
    cols = {'reader': {s: change(s, False) for s in D.side}, 'anchored reader': {s: change(s, True) for s in D.side}, 'GRPO': grpo_credit(D)[1]}
    for k in KS:
        cols[f'{k} endings'] = {s: np.array([D.d[r['after_id']][1][:k].mean() - D.d[r['before_id']][1][:k].mean() for r in rs]) for s, rs in D.side.items()}
    _, inverse, count = np.unique(D.q['fit'], return_inverse=True, return_counts=True)
    weight = 1 / count[inverse]

    def stack(names):
        X = np.stack([cols[n]['fit'] for n in names], 1)
        coef = np.linalg.solve((X * weight[:, None]).T @ X, (X * weight[:, None]).T @ D.T['fit'])
        return {s: np.stack([cols[n][s] for n in names], 1) @ coef for s in D.side}, coef
    grpo, out = stack(['GRPO'])[0], {}
    sets = [['GRPO'], ['reader'], ['anchored reader'], ['reader', 'GRPO'], ['anchored reader', 'GRPO']]
    for k in KS:
        sets += [[f'{k} endings'], [f'{k} endings', 'GRPO'], [f'{k} endings', 'GRPO', 'reader'], [f'{k} endings', 'GRPO', 'anchored reader']]
    for names in sets:
        p, coef = stack(names)
        c = card(D, p)
        out[' + '.join(names)] = dict(held_out_share=c['held_out_share'], minus_grpo=held_out_share(D, p, grpo), balanced={s: c[s]['balanced'] for s in HELD}, coef=list(coef))
        print(json.dumps({' + '.join(names): out[' + '.join(names)]}, default=float), flush=True)
    out['blend_at_the_question_alone'] = list(blend)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('root', 'reads', 'readers', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reader', required=True)
    main(parser.parse_args())
