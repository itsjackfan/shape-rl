"""Can the cue state tell that a try is heading to an answer no other try shares, and would credit rise if the
forecast's unseen slot read it? (CPU)

Usage: PYTHONPATH=<repo>/src python unseen_probe.py OUT_JSON NAME=STATES_FOLDER,CHECKPOINT_PT [NAME=STATES_FOLDER,off] ...

Background (coverage_credit.py, 2026-11-26): the forecast gives a try whose answer no other try shares ("unique") one
unseen slot with a constant logit; its probability stays near 0.2 everywhere and is no higher on unique tries, while
those tries carry the strongest measured credit signal. Per read (old set, points up to the first answer, shared and
unique tries only):
  1. READABILITY. A logistic probe on the centred cue state predicts "unique", fitted on four fifths of the PROBLEMS
     and scored on the rest (five folds), for each strength in STRENGTHS (all are reported; none is chosen). Beside
     it: two numbers the forecast already has (the best mean cosine with any other answer; the size of the centred
     state) and a probe on the answer counts alone (how many answers the other tries give, the largest share). Area
     under the ROC curve over all points and its mean inside problems that have both kinds of try, by distance to
     the answer. CAUTION (Codex's review, 2026-11-26): the counts and the best cosine LEAK the label inside a
     problem, because leaving out a unique try removes one answer from the others and leaving out a shared try does
     not; only the cue-state probe is free of that. fixed_bank_test.py is the clean test.
  2. CREDIT IF THE UNSEEN SLOT READ IT. Value = (1 - p) * (value without the unseen slot) + p * (grade of unmatched
     answers), with p the held-out probe probability. Ranks per kind of try and distance cell from
     coverage_credit.credit_table, beside the counted value and the continuation-halves reference.
The probe's label is the forecast's own target (does the try's final answer match another try's), so it uses no
grade. It is fitted on old-set problems, which the adapter and readout never trained on: a positive control for the
lever, not an estimator.

Dimensions: N points, M probed points, D features.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from coverage_credit import centred_points, credit_table, kinds_of_tries, open_read, point_forecasts
from credit.data import A_ROOT, score_points

STRENGTHS = (0.0003, 0.003, 0.03)  # inverse L2 penalty of the cue-state probe
GAPS = {'all': (-1, np.inf), '<=256': (-1, 256), '257-1,024': (256, 1024), '>1,024': (1024, np.inf)}


def features(points, meta, states, mode, readout0):
    """(point indices, centred cue states, {scalar name: values}) of the valued points."""
    rows, states_MD, best, size, answers, top = [], [], [], [], [], []
    for row, x_D, centred_AD, categories_A, _, _, _ in centred_points(points, meta, states, mode, readout0):
        cosine_A = (centred_AD @ x_D) / (np.linalg.norm(centred_AD, axis=1) * np.linalg.norm(x_D) + 1e-9)
        counts = np.unique(categories_A, return_counts=True)[1]
        rows.append(row)
        states_MD.append(x_D)
        best.append(max(cosine_A[categories_A == c].mean() for c in np.unique(categories_A)))
        size.append(np.linalg.norm(x_D))
        answers.append(len(counts))
        top.append(counts.max() / counts.sum())
    scalars = {'best mean cosine with another answer': np.array(best), 'size of the centred state': np.array(size),
               'answer counts': np.column_stack([answers, top])}
    return np.array(rows), np.stack(states_MD), scalars


def held_out(x_MD, y_M, groups_M, strength):
    """Probability of "unique" for every point from a probe fitted on the other folds' problems."""
    out_M = np.full(len(y_M), np.nan)
    for train, test in GroupKFold(5).split(x_MD, y_M, groups_M):
        probe = make_pipeline(StandardScaler(), LogisticRegression(C=strength, max_iter=300))
        out_M[test] = probe.fit(x_MD[train], y_M[train]).predict_proba(x_MD[test])[:, 1]
    return out_M


def areas(score_M, y_M, groups_M, gap_M):
    """{gap: [area over all points, mean area inside problems with both kinds, such problems]}."""
    out = {}
    for label, (low, high) in GAPS.items():
        in_M = (gap_M > low) & (gap_M <= high)
        inside = [roc_auc_score(y_M[in_M & (groups_M == g)], score_M[in_M & (groups_M == g)])
                  for g in np.unique(groups_M[in_M]) if len(set(y_M[in_M & (groups_M == g)])) == 2]
        out[label] = [round(float(roc_auc_score(y_M[in_M], score_M[in_M])), 3),
                      round(float(np.mean(inside)), 3) if inside else None, len(inside)]
    return out


def probe_read(points, meta, source, readout0):
    """The report of one read: readability of "unique" and credit with a probed unseen slot."""
    states, mode, q_Q, handle = open_read(source, readout0)
    kinds = kinds_of_tries(points, meta, states)
    fields = point_forecasts(points, meta, states, mode, q_Q, readout0, handle)
    rows_M, states_MD, scalars = features(points, meta, states, mode, readout0)

    gap_M = (points['first'].values - points.t.values)[rows_M]
    keep_M = (gap_M >= 0) & (kinds['shared'] | kinds['unique'])[rows_M]
    rows_M, states_MD, gap_M = rows_M[keep_M], states_MD[keep_M], gap_M[keep_M]
    y_M, groups_M = kinds['unique'][rows_M].astype(int), points.prompt_id.values[rows_M]

    scores = {f'cue state, strength {c}': held_out(states_MD, y_M, groups_M, c) for c in STRENGTHS}
    scores['answer counts'] = held_out(scalars['answer counts'][keep_M], y_M, groups_M, 1.)
    scores['best mean cosine with another answer (reversed)'] = -scalars['best mean cosine with another answer'][keep_M]
    scores['size of the centred state'] = scalars['size of the centred state'][keep_M]
    scores["the forecast's own unseen probability"] = fields['unseen probability'][rows_M]
    readable = {key: areas(score_M, y_M, groups_M, gap_M) for key, score_M in scores.items()}

    peers_N, unm = fields['value without the unseen slot'], float(readout0['unm_grade'])
    values = {'counted': fields['value'], 'no unseen slot': peers_N}
    for key in [k for k in scores if k.startswith('cue state') or k == 'answer counts']:
        probed_N = np.full(len(points), np.nan)
        probed_N[rows_M] = (1 - scores[key]) * peers_N[rows_M] + scores[key] * unm
        values[f'unseen slot from the probe on {key}'] = probed_N
    return {'probed points': int(len(y_M)), 'unique share': round(float(y_M.mean()), 3), 'readability': readable,
            'credit': credit_table(points, kinds, values, ['counted'])}


def main():
    out_json, specs = Path(sys.argv[1]), [arg.partition('=') for arg in sys.argv[2:]]
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    report = {}
    for name, _, source in specs:
        report[name] = probe_read(points, meta, source, readout0)
        print(f"\n{name}: {report[name]['probed points']} points, unique share {report[name]['unique share']}", flush=True)
        for key, block in report[name]['readability'].items():
            cells = ' | '.join(f'{gap} {a} (inside problems {b}, {n})' for gap, (a, b, n) in block.items())
            print(f'  {key}: {cells}', flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
