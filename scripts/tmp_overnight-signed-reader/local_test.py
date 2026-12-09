"""Local answer shift and breadth: two cheap reads on saved states. E=chunks, D=features.

local  change, across a chunk, in the share of endings that give the answer that led before the chunk (answers only, no grades)
top    change in the share of the prefix's own leading answer (how settled the answer is)
right  whether the answer that led before the chunk is right (needs grades; the supervised part of a sign)
Part 1 reads each target with ridge on frozen states (whole transfer units held out) and scores products of a shift and a sign
against signed credit, each with one scale factor fitted on the fitting side. Rows with a true shift share draws with the label
and are upper references. Part 2 refits with 1/8, 1/4, 1/2 and all of the transfer units to show how skill grows with questions.
  local_test.py --output JSON
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from answer_shift import draws
from layer_map import FOLDS, GRID, _family, fold_of, ridge_path
from osr_data import column, load_panel
from scorecard import question_mean
from target_test import RUN

FRACTIONS = (.125, .25, .5, 1.)


def mode(ans):
    c = Counter(a for a in ans if a is not None).most_common(1)
    return c[0] if c else (None, 0)


def chunk_targets(rows, d):
    out = dict(local=[], top=[], flip=[], right=[])
    for r in rows:
        (ab, gb), (aa, ga) = d[r['before_id']], d[r['after_id']]
        (mb, nb), (ma, na) = mode(ab), mode(aa)
        out['local'].append((sum(a == mb for a in aa) - nb) / 64 if mb is not None else 0.)
        out['top'].append((na - nb) / 64)
        out['flip'].append(float(ma != mb))
        g = [x for a, x in zip(ab + aa, np.concatenate([gb, ga])) if a == mb]
        out['right'].append(float(np.mean(g) > .5) if mb is not None else 0.)
    return {k: np.array(v) for k, v in out.items()}


def fit(x_tr, y_tr, x_dv, fold, keep=None):
    """Out-of-fold predictions on the fitting side and full-fit predictions on development, one row per penalty."""
    yt = torch.tensor(y_tr)
    keep = torch.ones(len(yt), dtype=torch.bool) if keep is None else keep
    oof = torch.zeros(len(GRID), len(yt), dtype=torch.float64)
    for f in range(FOLDS):
        tr = (fold != f) & keep
        oof[:, fold == f] = ridge_path(x_tr[tr], yt[tr], x_tr[fold == f])
    return oof.numpy(), ridge_path(x_tr[keep], yt[keep], x_dv).numpy()


def r2(p, y, q, center=False):
    base = y - y.mean() if center else y
    return 1 - question_mean((p - y)**2, q) / question_mean(base**2, q)


def best(oof, dev, y_tr, y_dv, q_tr, q_dv, center=False):
    k = int(np.argmax([r2(p, y_tr, q_tr, center) for p in oof]))
    return oof[k], dev[k], dict(penalty=GRID[k], held_out=r2(oof[k], y_tr, q_tr, center), development=r2(dev[k], y_dv, q_dv, center),
                                held_out_corr=float(np.corrcoef(oof[k], y_tr)[0, 1]), development_corr=float(np.corrcoef(dev[k], y_dv)[0, 1]))


def credit_score(p_tr, p_dv, y_tr, y_dv, q_tr, q_dv):
    s = question_mean(p_tr * y_tr, q_tr) / question_mean(p_tr**2, q_tr)
    return dict(scale=s, held_out=r2(s * p_tr, y_tr, q_tr), development=r2(s * p_dv, y_dv, q_dv),
                held_out_corr=float(np.corrcoef(p_tr, y_tr)[0, 1]), development_corr=float(np.corrcoef(p_dv, y_dv)[0, 1]))


def main(args):
    panel = [r for r in load_panel() if r['primary']]
    d = {**draws('train'), **draws('development')}
    panel = [r for r in panel if r['before_id'] in d and r['after_id'] in d]
    tr, dv = [r for r in panel if r['split'] != 'development'], [r for r in panel if r['split'] == 'development']
    t_tr, t_dv = chunk_targets(tr, d), chunk_targets(dv, d)
    y_tr, y_dv, q_tr, q_dv = column(tr, 'label'), column(dv, 'label'), column(tr, 'question'), column(dv, 'question')
    fold = torch.tensor([fold_of(q) for q in q_tr])
    unit = np.array([_family()[q] for q in q_tr])
    order = sorted(set(unit), key=lambda u: hashlib.sha256(('osr-curve/' + u).encode()).hexdigest())
    index = json.loads((RUN/'features-single/index.json').read_text())
    prow = {m['prefix_id']: i for i, m in enumerate(index['prefix'])}
    load = lambda path, layers: torch.cat([torch.tensor(np.ascontiguousarray(np.load(path, mmap_mode='r')[:, k]), dtype=torch.float32) for k in layers], 1)
    feats = {'judge question state, depths 16+20+24': load(RUN/'features-single/probe_states_judge.npy', (16, 20, 24)),
             'plain state, depths 16+24+32': load(RUN/'features/prefix_states.npy', (16, 24, 32))}
    side = lambda rs, k: torch.tensor([prow[r[k + '_id']] for r in rs])
    sign_tr, sign_dv = 2 * t_tr['right'] - 1, 2 * t_dv['right'] - 1
    out = dict(chunks=dict(fit=len(tr), development=len(dv)), questions=dict(fit=len(set(q_tr)), development=len(set(q_dv))), transfer_units=len(order),
               share_of_chunks_where_the_leading_answer_changes=dict(fit=float(t_tr['flip'].mean()), development=float(t_dv['flip'].mean())),
               share_of_chunks_where_the_leading_answer_is_right=dict(fit=float(t_tr['right'].mean()), development=float(t_dv['right'].mean())),
               features={})
    for fname, S in feats.items():
        bt, bd = S[side(tr, 'before')], S[side(dv, 'before')]
        xt, xd = S[side(tr, 'after')] - bt, S[side(dv, 'after')] - bd
        res, P = dict(targets={}), {}
        for name, y_a, y_b in (('credit', y_tr, y_dv), ('local', t_tr['local'], t_dv['local']), ('top', t_tr['top'], t_dv['top']), ('flip', t_tr['flip'], t_dv['flip'])):
            P[name] = best(*fit(xt, y_a, xd, fold), y_a, y_b, q_tr, q_dv, center=name == 'flip')
            res['targets'][name] = P[name][2]
        P['local_with_before'] = best(*fit(torch.cat([bt, xt], 1), t_tr['local'], torch.cat([bd, xd], 1), fold), t_tr['local'], t_dv['local'], q_tr, q_dv)
        res['targets']['local, before state added'] = P['local_with_before'][2]
        P['right'] = best(*fit(bt, t_tr['right'], bd, fold), t_tr['right'], t_dv['right'], q_tr, q_dv, center=True)
        res['targets']['right (from the state before the chunk)'] = P['right'][2]
        w_tr, w_dv = 2 * np.clip(P['right'][0], 0, 1) - 1, 2 * np.clip(P['right'][1], 0, 1) - 1
        L_tr, L_dv = P['local'][0], P['local'][1]
        combos = {'direct ridge on credit': (P['credit'][0], P['credit'][1]),
                  'predicted local shift': (L_tr, L_dv),
                  'predicted local shift, predicted sign': (L_tr * w_tr, L_dv * w_dv),
                  'predicted local shift, true sign': (L_tr * sign_tr, L_dv * sign_dv),
                  'predicted change in how settled': (P['top'][0], P['top'][1]),
                  'true local shift (shares draws with the label)': (t_tr['local'], t_dv['local']),
                  'true local shift, predicted sign': (t_tr['local'] * w_tr, t_dv['local'] * w_dv),
                  'true local shift, true sign': (t_tr['local'] * sign_tr, t_dv['local'] * sign_dv)}
        res['scored_on_signed_credit'] = {k: credit_score(a, b, y_tr, y_dv, q_tr, q_dv) for k, (a, b) in combos.items()}
        print(json.dumps({fname: res}, default=float), flush=True)
        curve = []
        for frac in FRACTIONS:
            kept = set(order[:max(2, round(frac * len(order)))])
            keep = torch.tensor([u in kept for u in unit])
            row = dict(fraction=frac, transfer_units=len(kept), questions=len(set(q_tr[keep.numpy()])), chunks=int(keep.sum()))
            for name, y_a, y_b in (('credit', y_tr, y_dv), ('local', t_tr['local'], t_dv['local']), ('top', t_tr['top'], t_dv['top'])):
                row[name] = best(*fit(xt, y_a, xd, fold, keep), y_a, y_b, q_tr, q_dv)[2]
            curve.append(row)
            print(json.dumps(row, default=float), flush=True)
        res['skill_by_number_of_fitting_questions'] = curve
        out['features'][fname] = res
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=1, default=float))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
