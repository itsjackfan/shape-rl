"""A saved credit estimate against its comparison arms over several cohorts together. E=held-out chunks of all cohorts.

Each merged folder (mcq_apply.py) scores one cohort; its saved predictions (mcq_alloc.py --save, mcq_blend.py --save) hold the
estimate and the arms beside it, with every map fitted on the fitting side only. Here the held-out chunks of all folders are one
panel: share of the true credit signal as in answer_eval.held_out_share, each question weighing the same, whole fields resampled
(a field holds questions of every cohort).
  mcq_pooled.py --roots DIR DIR --predictions JSON JSON --output JSON
"""
import argparse
import json
from pathlib import Path

import numpy as np

from mcq_data import load
from mcq_eval import HELD
from scorecard import bootstrap, question_mean


def main(args):
    cols, beside = dict(P=[], T=[], S=[], q=[], g=[]), {}
    for root, f in zip(args.roots, args.predictions):
        D, saved = load(root), json.loads(f.read_text())
        for s in HELD:
            for k, v in dict(P=np.array(saved[s]), T=D.T[s], S=D.s32[s], q=D.q[s], g=D.group[s]).items():
                cols[k].append(v)
            for name, v in saved['beside'].items():
                beside.setdefault(name, []).append(np.array(v[s]))
    P, T, S, q, g = (np.concatenate(cols[k]) for k in 'PTSqg')
    part = lambda X, i, rel: 2 * question_mean(X[i] * T[i], rel) - question_mean(X[i]**2, rel)

    def share(X, minus=None):
        stat = lambda i, rel: (part(X, i, rel) - (0 if minus is None else part(minus, i, rel))) / question_mean(S[i] * T[i], rel)
        lo, hi = bootstrap(stat, g, 1000, question_E=q)
        return [stat(np.arange(len(q)), np.unique(q, return_inverse=True)[1]), float(lo), float(hi)]
    out = dict(questions=len(set(q)), fields=len(set(g)), chunks=len(q), estimator=share(P), sampler_endings_0_to_31=share(S),
               beside={name: dict(share=share(np.concatenate(v)), estimator_minus_this=share(P, np.concatenate(v))) for name, v in beside.items()})
    print(json.dumps(out, default=float), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--roots', type=Path, nargs='+', required=True)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
