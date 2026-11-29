"""Test how including a sampled response's own ending in the reference bank changes its predicted chance of success.
The bank holds answer categories and hidden states from responses to the same problem.

N points, A answer references, D hidden features, Q readout coefficients.
"""
import numpy as np
import pandas as pd

from credit_studies.peer_readout.coverage_credit import point_forecasts
from credit_studies.own_ending.own_ending_controls import _endpoints, _rank_block, rank_report


def bank():
    # Responses 0 and 2 match in both answer and grade. Response 1 matches their answer only.
    categories = [3, 3, 3, 4]
    meta = pd.DataFrame(dict(prompt_id='p', g=range(4), cat=categories, y1=[0., 1., 0., 1.]))
    points = pd.DataFrame([(f't{g}', g, t) for g in meta.g for t in (2, 6, 10)],
                          columns=['trace_id', 'g', 't'])
    points = points.assign(prompt_id='p', T1=10, first=12)
    rng = np.random.default_rng(8)
    states = dict(keys=points.trace_id.to_numpy(), ts=points.t.to_numpy(), akeys_p=np.array(['p'] * 4),
                  akeys_g=np.array([3, 1, 0, 2]), aon=rng.normal(size=(4, 5)), on=rng.normal(size=(12, 5)))
    readout = dict(xmu=0., xsd=1., amu=0., asd=1., unm_grade=0.3)
    q_Q = np.array([3., -0.1, 2., 0.5, -0.2])
    handle = dict(kind='match', unseen=np.array([0.7, 0.1]), point_centre=np.ones(5),
                  reference_centre=-np.ones(5))
    return points, meta, readout, states, q_Q, handle


def test_ordinary_and_own_reproduce_the_original_reader_before_the_reference():
    points, meta, readout, states, q_Q, handle = bank()
    values = _endpoints(points, meta, readout, states, 'on', q_Q, handle)
    before = points.t < points.T1
    for name, own in [('ordinary', False), ('own', True)]:
        expected = point_forecasts(points, meta, states, 'on', q_Q, readout, handle, own)['value']
        np.testing.assert_array_equal(values[name][before], expected[before])
        assert np.isnan(values[name][~before]).all()


def test_donor_replaces_only_the_try_vector_and_rebuilds_the_whole_forecast():
    points, meta, readout, states, q_Q, handle = bank()
    values = _endpoints(points, meta, readout, states, 'on', q_Q, handle)
    row = (points.g == 0) & (points.t < points.T1)
    anchors_AD = states['aon'].copy()
    anchors_AD[states['akeys_g'] == 0] = anchors_AD[states['akeys_g'] == 2]
    expected = point_forecasts(points, meta, dict(states, aon=anchors_AD), 'on', q_Q,
                               readout, handle, True)['value']
    np.testing.assert_array_equal(values['donor'][row], expected[row])
    assert np.any(values['donor'][row] != values['own'][row])
    for g in (1, 3):
        no_match = (points.g == g) & (points.t < points.T1)
        assert np.isnan(values['donor'][no_match]).all()
        assert np.isfinite(values['neutral'][no_match]).all()


def test_neutral_slot_keeps_the_grade_and_discards_the_own_vector():
    points, meta, readout, states, q_Q, handle = bank()
    row = (points.g == 3) & (points.t < points.T1)

    def neutral():
        return _endpoints(points, meta, readout, states, 'on', q_Q, handle)['neutral'][row]

    original = neutral()
    states['aon'][states['akeys_g'] == 3] += 1000
    np.testing.assert_array_equal(neutral(), original)
    meta.loc[meta.g == 3, 'y1'] = 0.
    assert np.all(neutral() < original)


def test_identical_spans_keep_equal_allocations_tied_and_donor_denominators_separate():
    points, meta, _, _, _, _ = bank()
    points = pd.DataFrame([(g, t) for g in meta.g for t in range(1, 12)], columns=['g', 't'])
    points = points.assign(prompt_id='p', trace_id=points.g.astype(str), first=12, T1=12,
                           v=np.sin(points.t + points.g))
    ordinary_N = points.v.to_numpy()
    donor_N = points.g.isin([0, 2]).to_numpy()
    values = dict(ordinary=ordinary_N, own=-ordinary_N, donor=np.where(donor_N, 0., np.nan),
                  neutral=np.where(donor_N, np.nan, 0.))
    frozen = dict(values, own=ordinary_N.copy())
    frozen['own'][0] = np.nan
    rows = rank_report(points, meta, {'trained': values, 'off': frozen}, 'off')['trained']
    all_rows = rows['all tries | all']
    # Each of four responses has seven spans with endpoints four indices apart. One missing endpoint leaves 27.
    assert all_rows['coverage']['eligible']['spans'] == 27
    assert all_rows['coverage']['with donor']['spans'] == 13
    assert rows['unique | all']['coverage']['with donor']['spans'] == 0
    assert rows['shared | all']['coverage']['without donor']['tries'] == 1
    within = all_rows['all eligible']['within-try rank']
    assert within['allocation']['rank'] == 0.
    assert within['own minus ordinary, trained minus off']['difference'] == -2.


def test_trained_minus_off_interval_pairs_the_four_ranks_within_each_draw():
    target = np.tile([0., 1., 2.], 2)
    problems = np.repeat(['p', 'q'], 3)
    left = target * np.repeat([1., -1.], 3)
    reads = {'a': left, 'b': -left, 'c': -left, 'd': left}
    draws = np.array([[0, 0], [0, 1], [1, 1]])
    rows = _rank_block(reads, {'gap': tuple(reads)}, target, problems, problems, np.unique(problems), draws)
    for block in rows.values():
        assert block['gap']['difference'] == 0.
        np.testing.assert_allclose(block['gap']['ci95'], [-3.8, 3.8])
