"""Test answer forecasts from peers, the other sampled responses to a problem, at the same token position.
Rank predicted changes in the chance of a correct answer against measured changes across each span of tokens.

N scored endpoints, S spans, P problems, R bootstrap draws, Q readout coefficients."""
import struct
import zipfile

import numpy as np
import pandas as pd
import torch

from credit_studies.own_ending import outcome_aware_credit as outcome
from credit_studies import yardstick
from credit_studies.peer_readout.coverage_credit import point_forecasts
from credit import evaluate
from credit.data import A_ROOT, score_points
from credit_studies.own_ending.own_ending_floor import own_and_peer_grades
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


def expected_endpoint(name, strict, problem, g, i):
    n = LENGTH[problem]
    # The longest response has no peer at its final position. At the two preceding positions, all available peers
    # have reached their first written answer, so the strict rule excludes them.
    if g == 0 and (i == n - 1 or (strict and i >= n - 3)):
        return np.nan
    reader = 'frozen' if name == 'frozen_counts' else name
    s, h = signs(reader, problem, i)
    state = (s, -s, h)[g]
    if g == 2:
        alone_with_first = i >= n - 2 or (strict and i == n - 3)
        peer_mean = s if alone_with_first else 0
    elif strict:
        peer_mean = -state
    elif i == n - 2:
        peer_mean = h
    else:
        peer_mean = (h - state) / 2
    direction = np.sign(state - peer_mean)

    # The one-dimensional references give cosines of +direction and -direction.
    # For a positive direction the correct, wrong and unseen answers have weights 2, 1/2 and 1, giving value 5/7.
    if reader != 'frozen':
        return {1: 5 / 7, 0: 1 / 2, -1: 2 / 7}[direction]
    if name == 'frozen_counts':
        direction = 0
    # The answer bank excludes the response being scored and includes the response that has no scored points.
    # The unseen answer has grade 1/2 and weight 1 + t/256 at token position t.
    good, bad = (2, 1) if g == 1 else (1, 2)
    correct, wrong, unseen = good * 2. ** direction, bad * 2. ** -direction, i + 2
    return (correct + unseen / 2) / (correct + wrong + unseen)


def test_coincident_peer_values():
    points, meta = fixture()
    points = points[points.prompt_id != 'copy']
    values = forecasts(points, meta[meta.prompt_id != 'copy'])
    expected = {}
    for name in (*READERS, 'frozen_counts'):
        for suffix in ('', '_strict'):
            expected[name + suffix] = [expected_endpoint(name, bool(suffix), p.prompt_id, p.g, p.t // 256 - 1)
                                       for p in points.itertuples()]
    assert values.keys() == expected.keys()
    for name, v_N in values.items():
        np.testing.assert_allclose(v_N, expected[name], rtol=0, atol=1e-7, err_msg=name)


# Each triple gives a problem, a response index and its last eligible endpoint index (inclusive).
# Response 1 of B has no eligible 1,024-token span. Its 256-token spans have constant measured change,
# so they contribute to the problem rank but have no within-response rank.
COMMON_ENDS = [('A', 0, 10), ('A', 1, 6), ('B', 0, 7), ('B', 1, 3)]


def common_keys(step):
    return [(p, g, end - step, end) for p, g, last in COMMON_ENDS for end in range(step, last + 1)]


def expected_changes(keys, strict):
    rows = []
    for p, g, a, b in keys:
        # The response grade minus the mean peer grade is ±2/3. Both lengths in the allocation use 256-token units.
        first = LENGTH[p] + (4 if g == 0 else -2)
        allocation = (b - a) / first * (2 / 3 if g == 0 else -2 / 3)
        left, right = FIRST_HALF[b] - FIRST_HALF[a], LAST_HALF[b] - LAST_HALF[a]
        if g == 1:
            left, right = (0, 0) if p == 'B' else (-left, -right)
        row = {'p': p, 'g': g, 'length allocation': allocation,
               'continuation halves': left / 4, 'second half': right / 4, 'measured': (left + right) / 8}
        for name in (*READERS, 'frozen_counts'):
            difference = expected_endpoint(name, strict, p, g, b) - expected_endpoint(name, strict, p, g, a)
            if name == 'frozen_counts':
                row['counts and position'] = difference
            else:
                row[name] = difference
                row[name + ' plus allocation'] = difference + allocation
        rows.append(row)
    return pd.DataFrame(rows)


def midpoint_ranks(values):
    # Tied observations share their average rank. Subtracting half the sample size centers the ranks here
    # because the count below each value starts at zero and the tie count includes the value itself.
    x = np.asarray(values)
    return (x[:, None] > x).sum(1) + (x[:, None] == x).sum(1) / 2 - len(x) / 2


def hand_rank(group, name):
    target = 'second half' if name == 'continuation halves' else 'measured'
    x, y = midpoint_ranks(group[name]), midpoint_ranks(group[target])
    norm = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / norm) if norm else 0.


def expected_summary(per, counts):
    # Resampling two problems gives interval extremes when both draws select A or both select B.
    # For a paired interval, each problem contributes its difference between forecasts.
    return round(float(np.average(per, weights=counts)), 4), sorted(round(x, 4) for x in per)


def expected_ranks(changes, within):
    names = [key for key in changes if key not in ('p', 'g', 'second half', 'measured')]
    groups = [[g] for _, g in changes.groupby('p')]
    if within:
        groups = [[try_rows for g, try_rows in group[0].groupby('g') if not (p == 'B' and g == 1)]
                  for p, group in zip(('A', 'B'), groups)]
    counts = [sum(map(len, parts)) for parts in groups]
    tries = sum(g.g.nunique() for parts in groups for g in parts)
    per = {name: np.array([np.mean([hand_rank(g, name) for g in parts]) for parts in groups]) for name in names}
    rows = {}
    for name, ranks in per.items():
        rank, ci = expected_summary(ranks, counts)
        rows[name] = dict(rank=rank, ci95=ci, problems=2, spans=sum(counts), tries=tries)

    pairs = [('extension', 'frozen'), ('original', 'frozen'), ('extension', 'original')]
    contrasts = [(a + suffix, b + suffix) for a, b in pairs for suffix in ('', ' plus allocation')]
    contrasts += [(name + ' plus allocation', 'length allocation') for name in READERS]
    for a, b in contrasts:
        gap, ci = expected_summary(per[a] - per[b], counts)
        rows[a + ' minus ' + b] = {'difference': gap, 'ci95': ci, 'shared problems': 2}
    return rows


def expected_coverage(step):
    if step == 4:
        before, after, common = (30, 5, 3), (18, 3, 2), (14, 3, 2)
    else:
        before, after, common = (48, 6, 3), (30, 4, 2), (26, 4, 2)
    counts = {'before exclusions': before, 'after exclusions': after, 'saved': after, 'strict': common, 'common': common}
    for name in (*READERS, 'frozen_counts'):
        counts[name], counts[name + '_strict'] = after, common
    return {key: dict(zip(('spans', 'tries', 'problems'), row)) for key, row in counts.items()}


def test_far_table_on_known_peers(monkeypatch):
    points, meta = fixture()
    retained_N = (points.prompt_id != 'copy').to_numpy()
    values = forecasts(points, meta)
    observed_keys = {}
    far_reads = outcome.far_reads
    rank_rows = outcome.rank_rows

    def check_draws(reads, contrasts, prob_S, try_S, probs_P, draws_RP):
        np.testing.assert_array_equal(probs_P, ['A', 'B'])
        expected_draws = np.random.default_rng(0).integers(2, size=(1000, 2))
        np.testing.assert_array_equal(draws_RP, expected_draws)
        return rank_rows(reads, contrasts, prob_S, try_S, probs_P, draws_RP)

    def record(points, values, suffix, a_S, b_S, allocation_S, halves):
        starts, ends = points.iloc[a_S], points.iloc[b_S]
        step = (ends.t.iloc[0] - starts.t.iloc[0]) // 256
        keys = list(zip(starts.prompt_id, starts.g, starts.t // 256 - 1, ends.t // 256 - 1))
        observed_keys[step, suffix] = keys
        expected = expected_changes(keys, bool(suffix))
        reads = far_reads(points, values, suffix, a_S, b_S, allocation_S, halves)
        for name, (prediction_S, target_S) in reads.items():
            target = 'second half' if name == 'continuation halves' else 'measured'
            np.testing.assert_allclose(prediction_S, expected[name], atol=1e-7, rtol=0, err_msg=name)
            np.testing.assert_array_equal(target_S, expected[target])
        return reads

    monkeypatch.setattr(outcome, 'far_reads', record)
    monkeypatch.setattr(outcome, 'rank_rows', check_draws)
    table = outcome.far_table(points, meta, values, retained_N)
    assert list(table) == ['1,024-token spans', '256-token spans']
    for step, block in zip((4, 1), table.values()):
        keys = common_keys(step)
        assert block['coverage'] == expected_coverage(step)
        for rule, suffix in [('saved', ''), ('strict', '_strict')]:
            assert sorted(observed_keys[step, suffix]) == sorted(keys)
            changes = expected_changes(keys, bool(suffix))
            for level in ('problem rank', 'within-try rank'):
                assert block[rule][level] == expected_ranks(changes, level == 'within-try rank')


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


def _stored_rows(path, archive, field, rows):
    """Read selected rows of an uncompressed NumPy array without loading the full shard."""
    member = archive.getinfo(field + '.npy')
    assert member.compress_type == zipfile.ZIP_STORED
    with path.open('rb') as stream:
        stream.seek(member.header_offset + 26)
        name_size, extra_size = struct.unpack('<HH', stream.read(4))
        stream.seek(name_size + extra_size, 1)
        assert np.lib.format.read_magic(stream) == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        assert not fortran
        matrix = np.memmap(stream, dtype=dtype, mode='r', shape=shape, offset=stream.tell())
        return matrix[rows]


def _old_states(folder, selected, mode):
    coordinates = set(zip(selected.trace_id, selected.t))
    problems = selected.prompt_id.unique()
    fields = ('keys', 'ts', mode, 'akeys_p', 'akeys_g', 'a' + mode)
    pieces = {k: [] for k in fields}
    for path in sorted(folder.glob('states_old_*.npz')):
        with np.load(path, allow_pickle=True) as data, zipfile.ZipFile(path) as archive:
            keys, times, problems_A, tries_A = (data[k] for k in ('keys', 'ts', 'akeys_p', 'akeys_g'))
            rows = [i for i, key in enumerate(zip(keys, times)) if key in coordinates]
            anchors = np.flatnonzero(np.isin(problems_A, problems))
            arrays = (keys[rows], times[rows], _stored_rows(path, archive, mode, rows),
                      problems_A[anchors], tries_A[anchors], _stored_rows(path, archive, 'a' + mode, anchors))
            for key, array in zip(fields, arrays):
                pieces[key].append(array)
    return {key: np.concatenate(arrays) for key, arrays in pieces.items()}


def _ordinal_grid(points):
    """Map each response to a 256-token grid. Preserve which points precede the first written answer
    and which fall at or before the reference endpoint T1."""
    grid = points.sort_values(['trace_id', 't']).reset_index(drop=True)
    ordinal = 256 * (1 + grid.groupby('trace_id').cumcount())
    position = dict(zip(zip(grid.trace_id, grid.t), ordinal))
    grid['first'] = 256 * (1 + (grid.t < grid['first']).groupby(grid.trace_id).transform('sum'))
    grid['T1'] = 256 * (grid.t <= grid.T1).groupby(grid.trace_id).transform('sum')
    grid['t'] = ordinal
    return grid, position


def _native_replay(native, meta, states, mode, q_Q, fixed, handle, folder):
    got = competition_values(native, meta, states, mode, q_Q, fixed, handle)
    with np.load(folder / 'score_old.values.npz', allow_pickle=True) as saved:
        archived = dict(zip(zip(saved['keys'], saved['t']), saved[mode]))
    reference = np.array([archived[k] for k in zip(native.trace_id, native.t)])
    assert len(reference) == 5 and np.isfinite(reference).all()
    np.testing.assert_allclose(got[''], reference, rtol=0, atol=1e-6)
    reference[native.prompt_id == 'dbbce256393a3bcd'] = np.nan
    np.testing.assert_allclose(got['_strict'], reference, rtol=0, atol=1e-6)


def _grid_replay(grid, meta, states, mode, q_Q, fixed, handle, reader):
    frozen = reader == 'frozen'
    got = competition_values(grid, meta, states, mode, q_Q, fixed, handle, counts=frozen)
    pre = (grid.t < grid['first']).to_numpy()
    expected = {}
    for suffix in got:
        strict = suffix.endswith('_strict')
        counts = suffix.startswith('_counts')
        coefficients = np.copy(q_Q)
        if counts:
            coefficients[:2] = 0
        old = point_forecasts(grid, meta, states, mode, coefficients, fixed, None if counts else handle,
                              peer_ok_N=pre if strict else None)['value']
        np.testing.assert_allclose(got[suffix], old, rtol=0, atol=1e-6, err_msg=reader + suffix)
        expected[reader + suffix] = old
    return {reader + suffix: val for suffix, val in got.items()}, expected


def _old_far_spans(grid, common_N, width):
    if width == 1024:
        _, _, a_S, b_S, bins = next(evaluate._span_groups(grid, common_N, 'old'))
        far = dict(bins)['before, ends > 1,024 tokens before']
        return a_S[far], b_S[far]
    # On this grid, adjacent scored positions form 256-token spans.
    by_time = dict(zip(zip(grid.trace_id, grid.t), grid.index))
    pairs = []
    for row in grid.itertuples():
        end = by_time.get((row.trace_id, row.t + width))
        if end is not None and row.first - (row.t + width) > 1024 and common_N[row.Index] and common_N[end]:
            pairs.append((row.Index, end))
    return np.asarray(pairs, int).T


def _old_yardstick(grid, meta, expected, suffix, a_S, b_S):
    own, peer = own_and_peer_grades(grid, meta)
    fraction = (grid.t.values[b_S] - grid.t.values[a_S]) / grid['first'].values[a_S]
    allocation = fraction * (own[a_S] - peer[a_S])
    measured = grid.v.values[b_S] - grid.v.values[a_S]
    halves = np.stack(grid.v_out.values) == 1
    left, right = halves[:, :4].mean(1), halves[:, 4:].mean(1)
    reads = {'length allocation': (allocation, measured),
             'continuation halves': (left[b_S] - left[a_S], right[b_S] - right[a_S])}
    for name in (*READERS, 'frozen_counts'):
        values = expected[name + suffix]
        delta = values[b_S] - values[a_S]
        if name == 'frozen_counts':
            reads['counts and position'] = (delta, measured)
        else:
            reads[name] = (delta, measured)
            reads[name + ' plus allocation'] = (allocation + delta, measured)
    probs = np.unique(grid.prompt_id)
    draws = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
    return yardstick.cell_report(reads, list(reads), grid.prompt_id.values[a_S], grid.trace_id.values[a_S], probs, draws)


def _rank_parity(block, archive):
    for level in yardstick.LEVELS:
        for name, row in block[level].items():
            old = archive[level][name]
            if 'difference' in row:
                assert (row['difference'], row['ci95'], row['shared problems']) == (
                    old['mean'], old['ci95'], old['shared problems'])
            else:
                assert {key: row[key] for key in old} == old


def _check_width(grid, meta, expected, width, block, n_spans):
    common = np.all([np.isfinite(v) for v in expected.values()], axis=0)
    a_S, b_S = _old_far_spans(grid, common, width)
    assert len(a_S) == n_spans == block['coverage']['common']['spans']
    for rule, suffix in (('saved', ''), ('strict', '_strict')):
        archive = _old_yardstick(grid, meta, expected, suffix, a_S, b_S)
        _rank_parity(block[rule], archive)


def test_old_set_rehearsal():
    """Compare saved and computed values at recorded development positions. Check both span widths on a uniform grid."""
    adapter = A_ROOT / 'adapter'
    fixed = torch.load(adapter / 'v2/readout0.pt', weights_only=False, map_location='cpu')
    folders = (adapter / 'eval_iter/ext_spr_s1', adapter / 'eval/spr1_s1_u900', adapter / 'eval_iter/ext_spr_s1')
    checkpoints = (adapter / 'runs_iter/ext_spr_s1/update_1800.pt', adapter / 'runs/spr1_s1/checkpoint.pt', None)
    points, meta = score_points('old')
    native_times = {'dfad31238bc20463': 273, 'dbbce256393a3bcd': 1520}
    native = points[points.t == points.prompt_id.map(native_times)].reset_index(drop=True)
    subset = points[points.prompt_id.isin(['003ffe667e953384', '00d4a658592d4608'])]
    selected = pd.concat([native, subset])
    grid, ordinal = _ordinal_grid(subset)

    actual, expected = {}, {}
    for reader, folder, checkpoint in zip(READERS, folders, checkpoints):
        mode, q_Q, handle = 'off', np.asarray(fixed['params']), None
        if checkpoint:
            saved = torch.load(checkpoint, weights_only=False, map_location='cpu', mmap=True)
            mode, q_Q, handle = 'on', saved['readout'].numpy(), saved.get('handle')
        states = _old_states(folder, selected, mode)
        _native_replay(native, meta, states, mode, q_Q, fixed, handle, folder)
        states['ts'] = np.array([ordinal.get((k, t), t) for k, t in zip(states['keys'], states['ts'])])
        new, old = _grid_replay(grid, meta, states, mode, q_Q, fixed, handle, reader)
        actual.update(new)
        expected.update(old)

    table = outcome.far_table(grid, meta, actual, np.ones(len(grid), bool))
    _check_width(grid, meta, expected, 1024, table['1,024-token spans'], 30)
    _check_width(grid, meta, expected, 256, table['256-token spans'], 50)
