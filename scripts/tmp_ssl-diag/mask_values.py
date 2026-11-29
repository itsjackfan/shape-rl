"""Leave named problems out of a ranking: copy saved values with those problems' points set to NaN. (CPU)

Usage: PYTHONPATH=<repo>/src python mask_values.py OUT_NPZ {old,comp} PROMPT_ID[,PROMPT_ID...] NAME=VALUES_NPZ[:KEY] ...

yardstick.py and outcome_aware_credit.py rank only the points that every entry values, so an entry whose values are
NaN on a problem removes that problem from every row of the table. OUT_NPZ has the layout of score_<set>.values.npz
with one key per NAME. Used to re-rank without the old-set problems that have a near-duplicate in the reader's
training set (old_set_duplicates.py).

Use @AUDIT_JSON for the exclusions in a completed copy audit. N counts points.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from credit.data import score_points
from peer_box_check import competition_point_metadata
from yardstick import saved_values

COMPETITION_AUDIT_SHA256 = '36acd54709a0e441d759adea33544d155a3e1d7350d2d1b1de1222b6b948e27f'


def retained_points(points, audit_json):
    """Keep problems left by the reviewed competition copy audit."""
    content = Path(audit_json).read_bytes()
    if hashlib.sha256(content).hexdigest() != COMPETITION_AUDIT_SHA256:
        raise ValueError('Competition copy audit differs from the reviewed bytes.')
    audit = json.loads(content)
    if audit['set'] != 'comp' or audit['text review complete'] is not True:
        raise ValueError('Competition scoring requires the completed competition copy audit.')
    return ~drop_mask(points, set(audit['excluded prompt ids']))


def drop_mask(points, dropped):
    prompts = points.prompt_id.astype(str)
    if dropped - set(prompts):
        raise ValueError('An excluded problem is absent from the requested set.')
    return prompts.isin(dropped).values


def main():
    out_npz, which, exclusions = sys.argv[1:4]
    points = competition_point_metadata() if which == 'comp' else score_points(which)[0]
    keys_N, t_N = points.trace_id.values.astype(str), points.t.values
    if exclusions.startswith('@') and which == 'comp':
        dropped_N = ~retained_points(points, exclusions[1:])
    else:
        dropped_N = drop_mask(points, set(filter(None, exclusions.split(','))))
    values = {}
    for name, spec in (arg.split('=', 1) for arg in sys.argv[4:]):
        values[name] = np.where(dropped_N, np.nan, saved_values(spec, keys_N, t_N))
    np.savez(out_npz, keys=np.asarray(points.trace_id.values, dtype=object), t=t_N.astype(int), **values)
    count = points.prompt_id[dropped_N].nunique()
    print(f'{count} problems and {int(dropped_N.sum())} points masked in {len(values)} entries')


if __name__ == '__main__':
    main()
