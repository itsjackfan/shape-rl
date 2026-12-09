"""Is the policy's own answer distribution easier to read from its states than signed credit? E=chunks, Z=prefixes, D=features.

Targets per measured prefix, from its 64 saved endings (answers only, no reference, except the first):
  value      share of endings graded correct (needs the reference)
  consensus  share of endings whose answer is the most common answer of the endings from the question alone
  top        share of the prefix's own most common answer
Ridge on frozen states with whole transfer units held out (layer_map folds) predicts each target's change across a chunk
and its level at a prefix. The predicted change in consensus is then scored against signed credit: on all questions, on
questions whose consensus answer is right or wrong, and with the sign set by that (unavailable) fact.
  target_test.py --output JSON
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from answer_shift import draws, roots
from layer_map import FOLDS, GRID, evaluate, fold_of, ridge_path
from osr_data import column, load_panel
from scorecard import question_mean

RUN = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/runs/overnight-signed-reader-20261208')


def prefix_targets(rows, d, root):
    out, right = {}, {}
    for r in rows:
        ar, gr = d[root[r['question']]]
        top = Counter(a for a in ar if a is not None).most_common(1)
        top = top[0][0] if top else None
        g_top = [g for a, g in zip(ar, gr) if a == top]
        right[r['question']] = bool(g_top) and float(np.mean(g_top)) > .5
        for pid in (r['before_id'], r['after_id']):
            ans, g = d[pid]
            own = Counter(a for a in ans if a is not None).most_common(1)
            out[pid] = dict(value=g.mean(), consensus=np.mean([a == top for a in ans]) if top is not None else 0.,
                            top=own[0][1] / 64 if own else 0.)
    return out, right


def scaled_skill(p, y, q):
    """Skill against zero after one scale factor (fitted on the same rows: a ceiling for the scale), and the correlation."""
    s = question_mean(p * y, q) / question_mean(p**2, q)
    return dict(skill=1 - question_mean((s * p - y)**2, q) / question_mean(y**2, q), scale=s, corr=float(np.corrcoef(p, y)[0, 1]),
                chunks=len(y), questions=len(set(q)))


def main(args):
    panel = [r for r in load_panel() if r['primary']]
    d = {**draws('train'), **draws('development')}
    root = {**roots('train'), **roots('development')}
    tr, dv = [r for r in panel if r['split'] != 'development'], [r for r in panel if r['split'] == 'development']
    tg, right = prefix_targets(tr + dv, d, root)
    index = json.loads((RUN/'features-single/index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    load = lambda path, layers: torch.cat([torch.tensor(np.ascontiguousarray(np.load(path, mmap_mode='r')[:, k]), dtype=torch.float32) for k in layers], 1)
    feats = {'judge question state, depths 16+20+24': load(RUN/'features-single/probe_states_judge.npy', (16, 20, 24)),
             'plain state, depth 24': load(RUN/'features/prefix_states.npy', (24,)),
             'plain state, depths 16+24+32': load(RUN/'features/prefix_states.npy', (16, 24, 32))}
    q_tr, q_dv = column(tr, 'question'), column(dv, 'question')
    fold = torch.tensor([fold_of(q) for q in q_tr])
    side = lambda rs, k: torch.tensor([prow[r[k + '_id']] for r in rs])
    delta = lambda rs, name: np.array([tg[r['after_id']][name] - tg[r['before_id']][name] for r in rs])
    r_tr, r_dv = np.array([right[q] for q in q_tr]), np.array([right[q] for q in q_dv])
    out = dict(chunks=dict(fit=len(tr), development=len(dv)), questions_with_right_consensus=dict(fit=int(sum(right[q] for q in set(q_tr))), fit_all=len(set(q_tr)),
                                                                                                   development=int(sum(right[q] for q in set(q_dv))), development_all=len(set(q_dv))),
               max_abs_value_delta_minus_label=float(abs(delta(tr, 'value') - column(tr, 'label')).max()), features={})
    for fname, S in feats.items():
        xb, xd = S[side(tr, 'after')] - S[side(tr, 'before')], S[side(dv, 'after')] - S[side(dv, 'before')]
        res = {}
        for name in ('value', 'consensus', 'top'):
            y_tr, y_dv = delta(tr, name), delta(dv, name)
            yt = torch.tensor(y_tr)
            oof = torch.zeros(len(GRID), len(yt), dtype=torch.float64)
            for f in range(FOLDS):
                oof[:, fold == f] = ridge_path(xb[fold != f], yt[fold != f], xb[fold == f])
            cv = evaluate(oof.numpy(), y_tr, q_tr)
            best = int(np.argmax([c['skill'] for c in cv]))
            dev_pred = ridge_path(xb, yt, xd)[best].numpy()
            res[name] = dict(penalty=GRID[best], held_out=cv[best], development=evaluate(dev_pred[None], y_dv, q_dv)[0],
                             target_rms_points=dict(fit=100 * question_mean(y_tr**2, q_tr)**.5, development=100 * question_mean(y_dv**2, q_dv)**.5))
            if name == 'consensus':
                p, c_tr, c_dv = oof[best].numpy(), column(tr, 'label'), column(dv, 'label')
                sign_tr, sign_dv = np.where(r_tr, 1., -1.), np.where(r_dv, 1., -1.)
                res['consensus_prediction_scored_on_signed_credit'] = dict(
                    held_out=dict(all=scaled_skill(p, c_tr, q_tr), right_consensus=scaled_skill(p[r_tr], c_tr[r_tr], q_tr[r_tr]),
                                  wrong_consensus=scaled_skill(p[~r_tr], c_tr[~r_tr], q_tr[~r_tr]), sign_known=scaled_skill(sign_tr * p, c_tr, q_tr)),
                    development=dict(all=scaled_skill(dev_pred, c_dv, q_dv), right_consensus=scaled_skill(dev_pred[r_dv], c_dv[r_dv], q_dv[r_dv]),
                                     wrong_consensus=scaled_skill(dev_pred[~r_dv], c_dv[~r_dv], q_dv[~r_dv]), sign_known=scaled_skill(sign_dv * dev_pred, c_dv, q_dv)))
            if name == 'value':
                p, c_tr = oof[best].numpy(), column(tr, 'label')
                res['value_prediction_by_consensus'] = dict(right_consensus=scaled_skill(p[r_tr], c_tr[r_tr], q_tr[r_tr]), wrong_consensus=scaled_skill(p[~r_tr], c_tr[~r_tr], q_tr[~r_tr]))
        # levels: one row per fitting-side prefix
        ids = sorted({r[k + '_id'] for r in tr for k in ('before', 'after')})
        qz = {r[k + '_id']: r['question'] for r in tr for k in ('before', 'after')}
        xz, fz = S[torch.tensor([prow[i] for i in ids])], torch.tensor([fold_of(qz[i]) for i in ids])
        qa = np.array([qz[i] for i in ids])
        cen = lambda z: np.concatenate([z[qa == k] - z[qa == k].mean() for k in np.unique(qa)])
        for name in ('value', 'consensus', 'top'):
            v = torch.tensor([tg[i][name] for i in ids], dtype=torch.float64)
            oof = torch.zeros(len(GRID), len(v), dtype=torch.float64)
            for f in range(FOLDS):
                oof[:, fz == f] = ridge_path(xz[fz != f], v[fz != f], xz[fz == f])
            r2 = [float(1 - ((o - v)**2).mean() / v.var()) for o in oof]
            b = int(np.argmax(r2))
            res[name]['level'] = dict(r2=r2[b], penalty=GRID[b], within_question_corr=float(np.corrcoef(cen(oof[b].numpy()), cen(v.numpy()))[0, 1]), prefixes=len(ids))
        out['features'][fname] = res
        print(json.dumps({fname: res}, default=float), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
