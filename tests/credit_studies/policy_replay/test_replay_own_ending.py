"""Test how credit from a response's own ending changes policy-gradient weights while preserving its mean token weight.
Credit is the change in the predicted chance of a correct answer between scored positions.

I sampled responses, K stored segments, P problems, D gradient sketch buckets.
"""
import numpy as np
import pandas as pd
import torch

from credit_studies.policy_replay import replay_credit as replay
from credit_studies.policy_replay.replay_own_ending import align_readers, credit_rows, report_panel


def example(values=(0.1, 0.3, 0.2, 0.4), donor=(0.3, 0.2, 0.4, 0.1)):
    trace = pd.DataFrame(dict(g=[0] * 4, t=[2, 4, 6, 8], T1=[9] * 4,
                              first=[9] * 4, own_grade=[1.] * 4, peer_grade=[0.] * 4))
    for name, array in [('ordinary', values), ('own', values), ('donor', donor)]:
        trace['reader:' + name] = array
    spans = replay.Segments(np.array([0, 2, 4, 6, 8, 10]), 9, 10,
                            np.arange(5), np.full(5, 2), np.full(5, 2),
                            np.array([False, False, True, True, True]))
    return trace, spans, np.array([1., 0., 1., 0., 1., 0., 1., 0.])


def test_ordinary_conserves_credit_in_whole_and_late_windows():
    trace, spans, _ = example()
    first_I = np.array([1., 0.])
    scale = 1 / (np.sqrt(.5) + 1e-4)
    # Changes of 0.2, -0.1 and 0.2 over two tokens give densities 0.1, -0.05 and 0.1 before centering.
    for late, coefficients, support in (
        (False, [.02, .12, -.03, .12, .02], 6),
        (True, [.05, .05, -1 / 60, 2 / 15, 1 / 30], 4),
    ):
        rows = {row.name: row for row in credit_rows(trace, spans, first_I, False, late)}
        np.testing.assert_allclose(rows['ordinary'].first_K / scale, coefficients, atol=1e-14)
        assert rows['ordinary'].support == support


def test_allocation_uses_equal_span_credit_and_preserves_try_mean():
    trace, spans, first_I = example(values=(.2, .2, .2, .2))
    rows = {row.name: row for row in credit_rows(trace, spans, first_I, False, False)}
    coefficients_K = rows['allocation_own'].first_K
    assert coefficients_K[1] == coefficients_K[2] == coefficients_K[3]
    np.testing.assert_allclose(np.diff(spans.edges) @ coefficients_K,
                               np.diff(spans.edges) @ rows['plain'].first_K, atol=1e-14)
    assert coefficients_K[1] > coefficients_K[0]


def test_reference_endpoint_and_later_points_do_not_supply_credit():
    trace, spans, first_I = example(values=(.2, .3, 200., -300.))
    trace['T1'] = 6
    trace['first'] = 7
    rows = {row.name: row for row in credit_rows(trace, spans, first_I, False, False)}
    assert rows['ordinary'].support == 2
    trace.loc[2:, 'reader:ordinary'] = np.nan
    changed = {row.name: row for row in credit_rows(trace, spans, first_I, False, False)}
    np.testing.assert_array_equal(rows['ordinary'].first_K, changed['ordinary'].first_K)


def test_missing_donor_gives_plain_credit_to_every_common_support_row():
    trace, spans, first_I = example(donor=(np.nan,) * 4)
    rows = credit_rows(trace, spans, first_I, True, False)
    for row in rows[1:]:
        assert row.support == 0
        np.testing.assert_array_equal(row.first_K, rows[0].first_K)


def test_readers_share_endpoint_support_and_keep_replay_order():
    saved = {
        'first': dict(ordinary=np.array([1., 2., 3.]), own=np.array([4., 5., 6.]),
                  donor=np.array([7., 8., np.nan])),
        'second': dict(ordinary=np.array([11., np.nan, 13.]), own=np.array([14., 15., 16.]),
                  donor=np.array([17., 18., 19.])),
    }
    readers = align_readers(saved, np.array([2, 0, 1]))
    np.testing.assert_equal(readers['first']['ordinary'], [3., 1., np.nan])
    np.testing.assert_equal(readers['first']['own'], [6., 4., np.nan])
    np.testing.assert_equal(readers['first']['donor'], [np.nan, 7., np.nan])
    np.testing.assert_equal(readers['second']['donor'], [19., 17., np.nan])


def test_partial_loss_segment_is_projected_with_original_loss_division():
    trace, _, first_I = example(values=(.2, .2, .2, .2))
    spans = replay.Segments(np.array([0, 2, 4, 6, 8, 10]), 8, 9,
                            np.array([0, 1, 2, 3, 4, 4]), np.array([2, 2, 2, 2, 1, 1]),
                            np.array([2, 2, 2, 2, 1, 0]), np.array([True] * 4 + [False] * 2))
    row = credit_rows(trace, spans, first_I, False, False)[0]
    plain = .5 / (first_I.std(ddof=1) + 1e-4)
    np.testing.assert_allclose(row.first_K, plain / 9 * np.array([1., 1., 1., 1., .5]))


def test_problem_intervals_keep_negative_signal_visible():
    totals = {}
    for name, sign in [('plain', 1.), ('ordinary', -1.), ('own', 1.),
                       ('allocation_ordinary', -1.), ('allocation_own', 1.)]:
        row = replay.Rule(name, 'rules', np.ones(2))
        total = replay.ProblemTotals(row, 4, 2)
        total.first_PD = sign * torch.tensor([[1., 0.], [2., 1.], [3., 0.], [4., 2.]])
        total.slopes = {key: sign * np.ones(4) for key in replay.EFFICIENCIES}
        totals[name] = total
    audit = [dict(tries=[dict(loss_tokens=10, supported_tokens={name: 4 for name in totals if name != 'plain'})])
             for _ in range(4)]
    report = report_panel(totals, np.ones(4), audit, 10)
    metric = report['metrics']['ordinary']['1']
    assert metric['signed_slope']['value'] == -1.
    assert metric['signed_slope']['ci95'] == [-1., -1.]
    np.testing.assert_allclose(metric['efficiency']['value'], 1.)
    assert report['coverage']['own'] == dict(tokens=16, tries=4, problems=4)
