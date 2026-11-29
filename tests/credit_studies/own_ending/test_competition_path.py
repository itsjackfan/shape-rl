"""Test answer forecasts from peers, the other sampled responses to a problem, at the same token position.
Rank predicted changes in the chance of a correct answer against measured changes across each span of tokens.

N scored endpoints, S spans, P problems, R bootstrap draws, Q readout coefficients."""
import numpy as np
import pandas as pd

from credit_studies.own_ending import outcome_aware_credit as outcome
from credit_studies.peer_readout.peer_box_check import competition_values


# Each problem has two long responses. The third already shows its answer at its first measured position.
# The fourth supplies an answer reference without any scored positions.
LENGTH = {'A': 14, 'B': 11, 'copy': 14}
FIRST_HALF = (0, 4, 2, 4, 0, 2, 4, 0, 0, 4, 2, 0, 4, 2)
LAST_HALF = (0, 3, 2, 4, 1, 2, 4, 1, 0, 4, 3, 0, 3, 1)
READERS = ('extension', 'original', 'frozen')


def fixture():
    rows, meta = [], []
    for problem, n in LENGTH.items():
        for g, grade in enumerate((1, 0, 1, 0)):
            meta.append((problem, g, grade, grade))
        first_positions = ((n + 4) * 256, (n - 2) * 256, 256)
        for g, length in enumerate((n, n - 2, n - 1)):
            for i in range(length):
                left, right = FIRST_HALF[i], LAST_HALF[i]
                if g == 1:
                    left, right = (0, 0) if problem == 'B' else (4 - left, 4 - right)
                draws = [1] * left + [0] * (4 - left) + [1] * right + [0] * (4 - right)
                rows.append((problem, f'{problem}-{g}', g, (i + 1) * 256,
                             first_positions[g], draws, (left + right) / 8))
    columns = ('prompt_id', 'trace_id', 'g', 't', 'first', 'v_out', 'v')
    return pd.DataFrame(rows, columns=columns), pd.DataFrame(meta, columns=('prompt_id', 'g', 'cat', 'y1'))


def signs(reader, problem, i):
    # The first two responses have opposite states. The third has the same state at every position.
    s = 1 if FIRST_HALF[i] >= 2 else -1
    if (reader == 'original' and problem == 'B') or (reader == 'frozen' and problem != 'B'):
        s = -s
    h = {'extension': 0, 'original': 4, 'frozen': -4}[reader]
    return s, h


def state_column(points, reader):
    values = []
    for p in points.itertuples():
        s, h = signs(reader, p.prompt_id, p.t // 256 - 1)
        values.append((s, -s, h)[p.g])
    return np.array(values, dtype=np.float32)[:, None]


def forecasts(points, meta):
    anchors = (meta.y1.to_numpy(dtype=np.float32) * 2 - 1)[:, None]
    frozen = np.array([np.log(2), 0, 1, 0, 0, 1])
    adapted = np.array([np.log(2), 0, 0, 0, 0, 0])
    readout = dict(params=frozen, unm_grade=0.5, xmu=0., amu=0., xsd=1., asd=1.)
    # Reflecting both vectors preserves their cosine. Reflecting just the point or just the reference reverses its sign.
    states = dict(keys=points.trace_id.to_numpy(), ts=points.t.to_numpy(), aon=anchors, aoff=-anchors,
                  akeys_p=meta.prompt_id.to_numpy(), akeys_g=meta.g.to_numpy(), off=-state_column(points, 'frozen'))
    values = {}
    for name in READERS:
        states['on'] = state_column(points, name if name != 'frozen' else 'extension')
        off = name == 'frozen'
        read = competition_values(points, meta, states, 'off' if off else 'on',
                                  frozen if off else adapted, readout, counts=off)
        values.update({name + suffix: v_N for suffix, v_N in read.items()})
    return values


def test_coverage_only_below_ten_common_spans():
    points, meta = fixture()
    points = points.loc[points.prompt_id == 'B'].reset_index(drop=True)
    meta = meta.loc[meta.prompt_id == 'B']
    table = outcome.far_table(points, meta, forecasts(points, meta), np.ones(len(points), bool))
    wide, narrow = table['1,024-token spans'], table['256-token spans']
    assert wide['coverage']['common'] == {'spans': 4, 'tries': 1, 'problems': 1}
    assert wide.keys() == {'coverage', 'ranks', 'reason'}
    assert wide['ranks'] is None
    assert narrow['coverage']['common'] == {'spans': 10, 'tries': 2, 'problems': 1}
    assert narrow['saved']['problem rank']['extension']['spans'] == 10
