"""Is the credit of the own-ending read more than the try's own grade plus closeness to its own end? (CPU)

Usage: PYTHONPATH=<repo>/src python own_ending_floor.py OUT_JSON NAME=STATES_FOLDER,CHECKPOINT_PT [NAME=STATES_FOLDER,off] ...

The own-ending read (coverage_credit.py --own-reference) puts a finished try's OWN answer-end state among the
references. It then uses two things that no counted read has: the try's own grade, and how close a point is to the
try's own end (the own reference shares its prefix with every point of the try). Measured value also converges to the
own grade as the try ends, so a read with NO state could score the same. Per read, old set, beside the counted read:
    own ending          the own-ending read with the readout as trained;
    floor, width W      (1 - w) * (counts-and-position value) + w * (own grade), w = exp(-(tokens to the try's end) / W),
                        for every W in WIDTHS: the same two inputs and no state;
    floor, share done   the same with w = the share of the try's tokens already written;
    even spread         the mean grade of the other tries + (share done) * (own grade - that mean): the try's
                        first-answer advantage allocated by span length. Plain group-relative credit gives every
                        token the same advantage; this row also divides by the try's length (Codex, 2026-11-26).
Endpoints at or after the try's own reference position (its end) are dropped from every read, so that no span ends on
the reference state itself. Ranks come from coverage_credit.credit_table (problem rank and within-try rank, every
distance cell, every kind of try). The paired difference "own ending minus floor" is given for EVERY floor; the
largest floor of a cell is the one to beat. The problem rank can come from knowing which tries end wrong; the
within-try rank cannot.

Known limit (Codex's review, 2026-11-26): every row here is a value per point, differenced over spans, so equal
allocations of the even-spread row can differ by rounding and lose their ties (pooled 0.3083 / 0.0735 here against
0.3086 / 0.0737 computed per span); outcome_aware_credit.py computes that row per span.

Dimensions: N points.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from coverage_credit import credit_table, kinds_of_tries, open_read, point_forecasts
from credit.data import A_ROOT, score_points

WIDTHS = (128, 256, 512, 1024, 2048, 4096)


def own_and_peer_grades(points, meta):
    """(own grade, mean grade of the other answered tries) per point."""
    grade_of = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
    with_answer = meta[meta.cat >= 0]
    answered = with_answer.groupby('prompt_id').y1.agg(['sum', 'count'])
    answered_keys = set(zip(with_answer.prompt_id, with_answer.g.astype(int)))
    keys = list(zip(points.prompt_id.values, points.g.values.astype(int)))
    own_N = np.array([grade_of[key] for key in keys])
    answered_N = np.array([key in answered_keys for key in keys])
    total_N, count_N = (answered[column].reindex(points.prompt_id.values).values for column in ('sum', 'count'))
    return own_N, (total_N - own_N * answered_N) / np.maximum(count_N - answered_N, 1)


def read_values(points, meta, source, readout0):
    """{read name: value per point} of one read: counted, own ending, and the state-free floors."""
    states, mode, q_Q, handle = open_read(source, readout0)
    unscaled_Q = q_Q * np.r_[0., 0., np.ones(len(q_Q) - 2)]
    counted_N = point_forecasts(points, meta, states, mode, q_Q, readout0, handle)['value']
    own_ending_N = point_forecasts(points, meta, states, mode, q_Q, readout0, handle, own_reference=True)['value']
    position_N = point_forecasts(points, meta, states, mode, unscaled_Q, readout0)['value']  # no handle: state-free

    own_N, peers_N = own_and_peer_grades(points, meta)
    to_end_N = points.T1.values - points.t.values
    done_N = points.t.values / points.T1.values
    values = {'counted': counted_N, 'own ending': own_ending_N, 'counts and position only': position_N,
              'floor, share done': (1 - done_N) * position_N + done_N * own_N,
              'even spread': peers_N + done_N * (own_N - peers_N)}
    for width in WIDTHS:
        weight_N = np.exp(-np.maximum(to_end_N, 0) / width)
        values[f'floor, width {width}'] = (1 - weight_N) * position_N + weight_N * own_N
    at_end_N = to_end_N <= 0
    return {name: np.where(at_end_N, np.nan, v_N) for name, v_N in values.items()}, kinds_of_tries(points, meta, states)


def main():
    out_json, specs = Path(sys.argv[1]), [arg.partition('=') for arg in sys.argv[2:]]
    points, meta = score_points('old')
    readout0 = torch.load(A_ROOT / 'adapter/v2/readout0.pt', weights_only=False)
    report = {}
    for name, _, source in specs:
        values, kinds = read_values(points, meta, source, readout0)
        floors = [key for key in values if key.startswith(('floor', 'even', 'counts and position'))]
        report[name] = credit_table(points, kinds, values, ['counted', *floors])
        print(f'{name}: done', flush=True)
    out_json.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
