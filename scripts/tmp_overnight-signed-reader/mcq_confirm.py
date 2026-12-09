"""Scorecard of one locked credit reader on held-out questions of the multiple-choice domain. E=held-out chunks.

Every map (the reader's value map and scale, its two sizes, the samplers' shrinkage) is fitted on the fitting side. Scores are on
the held-out questions, each question weighing the same, against the credit measured by endings 32-63; the samplers draw from
endings 0-31, so no predictor shares an ending with its target. Intervals: 95%, whole fields resampled, paired for differences.
  share      of the true credit signal: (2 mean(P T) - mean(P^2)) / mean(S T), S = the credit measured by endings 0-31
  of dense   share / share of the 64-ending credit (1 - its sampling variance / mean(S T)): the handoff's
             (MSE_zero - MSE_reader) / (MSE_zero - MSE_dense64) with the noise of the target removed
  direction  recall of measured gains and of measured losses (a predicted zero is a miss), and their mean
  size       root-mean-square error over all chunks, beside zero, the reader's own signs with two fitted sizes, and the samplers
On the merged folder of mcq_apply.py the held-out questions are the fresh cohort.
  mcq_confirm.py --root DIR --reads DIR --readers DIR --reader NAME --output DIR [--predictions JSON]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mcq_data import load
from mcq_eval import HELD, direct_pred
from mcq_score import features
from scorecard import bootstrap, question_mean, scores, two_size

KS = (1, 2, 4, 8)


def main(args):
    D = load(args.root)
    if args.predictions:   # a credit estimate made elsewhere (mcq_blend.py --save), per side in the order of D.side
        saved = json.loads(args.predictions.read_text())
        p, maps = {s: np.array(saved[s]) for s in D.side}, saved['maps']
    else:
        p, maps = direct_pred(D, features(D, args.reads, args.readers)[args.reader])
    cat = lambda x: np.concatenate([x[s] for s in HELD])
    rows = [r for s in HELD for r in D.side[s]]
    T, S, Y, q, g = cat(D.T), cat(D.s32), cat(D.y), cat(D.q), cat(D.group)
    P = {'reader': cat(p), 'zero': np.zeros(len(T))}
    P['reader signs, two sizes'], maps['two_sizes'] = two_size(P['reader'], p['fit'], D.y['fit'], D.q['fit'])
    if args.predictions:
        P.update({name: cat({s: np.array(v[s]) for s in HELD}) for name, v in saved['beside'].items()})
    for k in KS:
        draw = lambda rs: np.array([D.d[r['after_id']][1][:k].mean() - D.d[r['before_id']][1][:k].mean() for r in rs])
        fit = draw(D.side['fit'])
        maps[f'shrink of {k} sampled endings'] = question_mean(fit * D.T['fit'], D.q['fit']) / question_mean(fit**2, D.q['fit'])
        P[f'{k} sampled endings'] = maps[f'shrink of {k} sampled endings'] * draw(rows)
    spread = lambda i: D.d[i][1].mean() * (1 - D.d[i][1].mean()) / 63   # sampling variance of a 64-ending value
    noise = np.array([spread(r['after_id']) + spread(r['before_id']) for r in rows])

    whole = (np.arange(len(q)), np.unique(q, return_inverse=True)[1])
    ci = lambda f: [float(f(*whole)), *map(float, bootstrap(f, g, 1000, question_E=q))]
    signal = lambda i, rel: question_mean(S[i] * T[i], rel)
    dense = lambda i, rel: 1 - question_mean(noise[i], rel) / signal(i, rel)
    share = lambda X: lambda i, rel: (2 * question_mean(X[i] * T[i], rel) - question_mean(X[i]**2, rel)) / signal(i, rel)
    mse = lambda X: lambda i, rel: question_mean((X[i] - T[i])**2, rel)
    side = lambda X, key: lambda i, rel: scores(X[i], T[i], rel)[key]
    minus = lambda f, h: lambda i, rel: f(i, rel) - h(i, rel)
    R = P['reader']
    out = dict(reader=args.reader, maps=maps, share_of_dense_64_endings=ci(dense), predictors={},
               data=dict(chunks=len(T), questions=len(set(q)), fields=len(set(g)), rollouts=sum(len(D.ch[s]) for s in HELD),
                         measured_gains=int((T > 0).sum()), measured_losses=int((T < 0).sum()), measured_ties=int((T == 0).sum())))
    for name, X in P.items():
        c = dict(rmse=ci(lambda i, rel: 100 * np.sqrt(mse(X)(i, rel))), mse_reader_minus_this=ci(minus(mse(R), mse(X))))
        if name != 'zero':
            c.update(share=ci(share(X)), share_of_dense=ci(lambda i, rel: share(X)(i, rel) / dense(i, rel)), balanced=ci(side(X, 'balanced_accuracy')),
                     gain_recall=ci(side(X, 'gain_recall')), loss_recall=ci(side(X, 'loss_recall')), share_reader_minus_this=ci(minus(share(R), share(X))),
                     balanced_reader_minus_this=ci(minus(side(R, 'balanced_accuracy'), side(X, 'balanced_accuracy'))))
        out['predictors'][name] = c
        print(json.dumps({name: c}), flush=True)

    def calibration(m):   # three bins of equal count by predicted size; the measured credit is that of all 64 endings
        cuts = np.quantile(abs(R[m]), [1 / 3, 2 / 3])
        b = np.searchsorted(cuts, abs(R[m]))
        return [dict(chunks=int((b == k).sum()), predicted=float(R[m][b == k].mean()), measured=float(Y[m][b == k].mean())) for k in range(3)]
    out['calibration'] = dict(predicted_gains=calibration(R > 0), predicted_losses=calibration(R < 0))
    print(json.dumps(dict(calibration=out['calibration'], data=out['data'], dense=out['share_of_dense_64_endings'], maps=maps), default=float), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'scorecard.json').write_text(json.dumps(out, indent=1, default=float))
    with (args.output/'chunks.jsonl').open('w') as f:
        for e, r in enumerate(rows):
            f.write(json.dumps(dict(r, measured_credit_64_endings=Y[e], measured_credit_endings_32_63=T[e], **{k: v[e] for k, v in P.items()}), default=float) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('root', 'reads', 'readers', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reader', required=True)
    parser.add_argument('--predictions', type=Path, help='per-chunk credit of an estimator made elsewhere, scored in place of the reader named by --reader')
    main(parser.parse_args())
