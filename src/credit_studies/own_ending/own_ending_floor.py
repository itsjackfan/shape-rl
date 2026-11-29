"""Compare hindsight credit from a try's own ending with state-free rules on the old set (development problems).
Adding the own ending to the peer bank reveals the try's grade and gives it a reference that shares its prefix.
Let R be the try's grade, B the mean grade of its answered peers, and T the token position of its ending reference.
At t < T, the counts-and-position value C(t) uses peer answers with both cosine coefficients zero and no unseen
state term. Each floor gives (1-w)*C(t) + w*R, with w = t/T or w = exp(-(T-t)/W) for every token width in WIDTHS.
Even spread gives B + (t/T)*(R-B). All rows exclude endpoints at or beyond the ending reference.

Usage: python -m credit_studies.own_ending.own_ending_floor OUT_JSON ENTRY ...
ENTRY is NAME=STATES_FOLDER,CHECKPOINT_PT or NAME=STATES_FOLDER,off for adapter off. OUT_JSON compares each read
with every floor by answer overlap and distance on the same spans. The within-try rank measures placement inside a
single try, where R is fixed. Differencing rounded floating-point endpoint values can break exact ties in even spread.

Dimensions: N points, Q readout coefficients.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

from credit_studies.peer_readout.coverage_credit import credit_table, kinds_of_tries, open_read, point_forecasts
from credit.data import A_ROOT, score_points

WIDTHS = (128, 256, 512, 1024, 2048, 4096)


def own_and_peer_grades(points, meta):
    """Return each point's response grade and the mean grade of the other answered responses to the same problem."""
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
    """Return values strictly before the ending reference. The state-free rules approach the response's grade
    with weight t/T or exp(-(T-t)/width), where T is the ending position.
    """
    states, mode, q_Q, handle = open_read(source, readout0)
    unscaled_Q = q_Q * np.r_[0., 0., np.ones(len(q_Q) - 2)]
    counted_N = point_forecasts(points, meta, states, mode, q_Q, readout0, handle)['value']
    own_ending_N = point_forecasts(points, meta, states, mode, q_Q, readout0, handle, own_reference=True)['value']
    position_N = point_forecasts(points, meta, states, mode, unscaled_Q, readout0)['value']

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
