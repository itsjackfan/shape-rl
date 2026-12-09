"""Canonical chunk panels for the signed-credit reader. E=chunks, Q=questions.

Fit, tuning and development chunks and the frozen comparator's predictions come from its archived
chunks.parquet. The held-out test panel is loaded only by final_eval.py.
"""
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path('/n/holylabs/LABS/kempner_krajan_lab/Lab/kzheng/durable/shape-rl')
DATA = ROOT/'fresh-signed-credit-20261207/dataset'
BASE = ROOT/'frozen-dictionary-credit-20261207/coactivation/fits/temporal/gain_4'
CREDIT = ['prompt_id', 'solution_id', 'source', 'stage', 'before_id', 'after_id', 'start', 'end', 'edge_index',
          'before_correct', 'after_correct', 'credit']
GROUPS = ['before_id', 'after_id', 'family', 'group_for_uncertainty', 'chunk_count']


def _meta_rows(splits=('train', 'development')):
    rows = {}
    for split in splits:
        groups = {r['before_id'] + '>' + r['after_id']: r
                  for r in pq.read_table(DATA/'full'/split/'chunks.parquet', columns=GROUPS).to_pylist()}
        for r in pq.read_table(DATA/'final-credit'/split/'chunks.parquet', columns=CREDIT).to_pylist():
            key = r['before_id'] + '>' + r['after_id']
            rows[key] = dict(groups[key], **r, primary=True)
    if 'train' in splits:
        for r in pq.read_table(DATA/'same-prefix-credit/chunks.parquet').to_pylist():
            rows.setdefault(r['before_id'] + '>' + r['after_id'], dict(r, primary=False))
    return rows


def load_panel():
    """One record per canonical chunk: split in fit / validation / development, label, frozen prediction, metadata."""
    base = pq.read_table(BASE/'chunks.parquet').to_pylist()
    meta = _meta_rows()
    group = {}   # primary chunks name the uncertainty group group_for_uncertainty, alternative chunks name it group
    for m in meta.values():
        g = m.get('group_for_uncertainty') or m.get('group')
        if g and group.setdefault(m['prompt_id'], g) != g:
            raise ValueError(f"question {m['prompt_id']} has two uncertainty groups")
    out = []
    for r in base:
        if r['split'] == 'repeat':
            continue
        key = r['before_id'] + '>' + r['after_id']
        m = meta[key]
        if abs(m['credit'] - r['label']) > 1e-12 or m['prompt_id'] != r['question_id']:
            raise ValueError('comparator label or question differs from the credit table')
        out.append(dict(key=key, split=r['split'], question=r['question_id'], before_id=r['before_id'], after_id=r['after_id'],
                        label=r['label'], frozen=r['prediction'], before_correct=m['before_correct'],
                        after_correct=m['after_correct'], primary=m['primary'], start=m.get('start'), end=m.get('end'),
                        edge_index=m.get('edge_index'), chunk_count=m.get('chunk_count'), stage=m.get('stage'),
                        source=m.get('source'), group=group[r['question_id']]))
    counts = {s: (sum(r['split'] == s for r in out), len({r['question'] for r in out if r['split'] == s}))
              for s in ('fit', 'validation', 'development')}
    if counts != dict(fit=(4742, 261), validation=(509, 31), development=(692, 53)):
        raise ValueError(f'unexpected canonical inventory {counts}')
    return out


def load_repeats(panel, split='development'):
    """Credit from draws 64-127 (final-answer grades) for panel chunks with both endpoints remeasured."""
    value = {r['prefix_id']: r['correct'] / r['n'] for r in
             pq.read_table(DATA/'repeats-final-answers'/split/'prefix-values.parquet').to_pylist()
             if r['first_draw'] == 64 and r['n'] == 64 and r['graded'] == 64}
    out = {r['key']: value[r['after_id']] - value[r['before_id']] for r in panel
           if r['before_id'] in value and r['after_id'] in value}
    for r in pq.read_table(DATA/'replicated-steps'/split/'chunks.parquet',
                           columns=['before_id', 'after_id', 'repeat_credit']).to_pylist():
        if abs(out[r['before_id'] + '>' + r['after_id']] - r['repeat_credit']) > 1e-12:
            raise ValueError('repeat credit differs from the replicated-steps table')
    return out


def column(panel, name, dtype=None):
    return np.array([r[name] for r in panel], dtype=dtype)


def save_predictions(path, panel, pred, name):
    rows = [dict(split=r['split'], question_id=r['question'], before_id=r['before_id'], after_id=r['after_id'],
                 label=r['label'], frozen=r['frozen'], prediction=float(p), reader=name) for r, p in zip(panel, pred)]
    pq.write_table(pa.Table.from_pylist(rows), path)
