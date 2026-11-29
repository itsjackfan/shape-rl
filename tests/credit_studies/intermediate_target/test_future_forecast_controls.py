"""Test forecasts that compare cue states, hidden states after a short answer prompt, with future states of peers.
The controls replace the query, use a later query as the target, or predict from the remaining response lengths.

N rows, D hidden features, K peers (other responses to the same problem), F length features, J sampled responses."""
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from credit.estimator import Pass, PassResult

controls = runpy.run_path(str(Path(__file__).parents[3] / 'src/credit_studies/intermediate_target/future_forecast_controls.py'))


def test_true_forecast_equals_trainer_evaluation_sum():
    cues_ND = torch.tensor([[1., 2.], [5., 1.], [3., 4.], [0., 1.]])
    ordinary_ND = torch.tensor([[5., 0.], [1., 4.], [1., 0.]])
    selected_N = np.array([0, 2, 3])
    stats = [torch.tensor([.3, -.4]), torch.tensor([1., 2.]), torch.zeros(2), torch.ones(2)]
    encoder = SimpleNamespace(has_stream=False, cue=lambda queries, adapter: cues_ND[selected_N])
    reader = Pass(None, encoder, None, 'adapted', *stats, future_keys='ordinary')
    reader._try_ids = list(range(4))
    result = PassResult()
    reader._future_term((selected_N, ordinary_ND.numpy()), cues_ND, torch.arange(4), None,
                        dict(enumerate(range(4))), 256, result, False)
    _, _, loss_N = controls['true_forecast'](cues_ND[selected_N], ordinary_ND, *stats[:2])
    assert float(loss_N.sum()) == result.sums['future_on']
    assert len(loss_N) == result.sums['future_n']


def test_substitution_keeps_original_peer_centres_and_keys():
    original_ND = torch.tensor([[1., 2.], [5., 1.], [3., 4.]])
    keys_ND = torch.tensor([[5., 0.], [1., 4.], [1., 0.]])
    substitute_ND = torch.tensor([[8., 3.], [2., 7.], [4., 6.]])
    actual_NK = controls['substituted_weights'](substitute_ND, original_ND, keys_ND)
    expected = []
    for row in range(3):
        peers = [i for i in range(3) if i != row]
        direction_D = substitute_ND[row] - original_ND[peers].mean(0)
        centered_KD = keys_ND[peers] - keys_ND[peers].mean(0)
        cosine_K = F.cosine_similarity(direction_D[None], centered_KD)
        expected.append((cosine_K / .2).log_softmax(0))
    torch.testing.assert_close(actual_NK, torch.stack(expected))


def test_foreign_cues_match_depth_and_exclude_same_problem():
    data = SimpleNamespace(tri_N=np.arange(6), pcode_J=np.array([0, 0, 1, 1, 2, 1]),
                           tt_N=np.array([256, 512, 256, 512, 768, 768]))
    donors = controls['foreign_rows'](data, np.arange(5), 1234, fallback_N=np.arange(6))
    assert donors == {0: 2, 2: 0, 1: 3, 3: 1, 4: 5}


def test_later_label_centres_on_available_later_peers_and_keeps_all_current_keys():
    rows = np.array([10, 11, 12])
    keys = torch.tensor([[0., 9.], [-1., 0.], [1., 0.]])
    later = {10: torch.tensor([99., 2.]), 12: torch.tensor([100., 2.])}
    _, labels = controls['later_labels'](rows, keys, later)
    # Row 10 minus row 12 points left. Row 11 lacks a later state but still supplies the leftward key.
    torch.testing.assert_close(labels[0], torch.tensor([5., -5.]).softmax(0))
    assert torch.isnan(labels[1]).all()
    _, alone = controls['later_labels'](rows, keys, {10: later[10]})
    assert torch.isnan(alone).all()


def test_foreign_centred_uses_donors_eligible_peers_and_recipients_keys():
    from credit.data import FutureStates, PositionGroup

    keys = torch.tensor([[0., 1.], [-1., 0.], [1., 0.]])
    groups = {p: SimpleNamespace(groups={32: PositionGroup(np.arange(lo, hi), np.ones(hi - lo, bool))})
              for p, lo, hi in [(0, 0, 3), (1, 3, 6)]}
    # Donor row 3 lacks a future state. Only row 4 qualifies to center its cue.
    data = SimpleNamespace(problems=groups, pcode_J=np.repeat([0, 1], 3), tri_N=np.arange(6),
                           tt_N=np.full(6, 32), meta=pd.DataFrame({'n_resp': np.full(6, 900)}),
                           future=FutureStates(np.array([1, 1, 1, 0, 1, 0], bool), keys.repeat(2, 1).numpy()))
    cues = dict(enumerate(torch.tensor([[0., 0.], [0., 1.], [0., 2.], [99., 3.], [101., 2.], [-90., 40.]])))
    stats = [torch.zeros(2), torch.tensor([2., 1.])]
    logp, labels, loss = controls['true_forecast'](torch.stack([cues[i] for i in range(3)]), keys, *stats)
    result = controls['evaluate_controls'](data, [0, 1], cues, {}, torch.zeros(7), stats, {0: 3, 1: 4},
                                           {(0, 32): (logp, labels, loss, float(loss.sum()))})
    # The standardized donor direction is [-1, 1]. The recipient's keys point left and right.
    expected = (torch.tensor([5., -5.]) / np.sqrt(2)).log_softmax(0)
    np.testing.assert_allclose(result['foreign_centred'][0], -(labels[0] @ expected).item(), rtol=1e-6)
    assert np.isnan(result['foreign_centred'][1:]).all()


def test_bootstrap_resamples_whole_problems_with_row_weighting():
    summary = controls['summarize'](np.array([1, 1, 2]), np.array([0., 0., 3.]),
                                     np.ones(3), seed=7, draws=1000)
    # The row gains are 1, 1 and -2. Sampling just one distinct problem gives either 1 or -2.
    assert summary['gain'] == 0.
    assert summary['gain_interval'] == [-2., 1.]
    assert summary['rows'] == 3 and summary['problems'] == 2


def test_length_fit_handles_different_peer_counts_without_outcome_inputs():
    from credit.data import FutureStates, PositionGroup

    depth = np.repeat([256, 512], [3, 4])
    groups = {t: PositionGroup(np.flatnonzero(depth == t), np.ones(sum(depth == t), bool)) for t in (256, 512)}
    remaining = np.array([1024, 1024, 4096, 1024, 1024, 4096, 4096])
    states = np.where(remaining == 1024, -1., 1.).astype(np.float32)[:, None]
    data = SimpleNamespace(
        problems={0: SimpleNamespace(groups=groups)},
        future=FutureStates(np.ones(7, dtype=bool), states),
        tri_N=np.arange(7), meta=pd.DataFrame({'n_resp': remaining + depth}),
    )
    coefficients_F, rows = controls['fit_lengths'](data, [0])
    for depth, lengths in [(256, [1024, 4096, 1024]), (512, [1024, 4096, 4096, 1024])]:
        probs = (controls['length_features'](depth, lengths) @ coefficients_F).softmax(-1)
        # The short states point left and the long states point right. The two short responses match with logit +5.
        expected = torch.tensor([-5.] * (len(lengths) - 2) + [5.]).softmax(0)
        torch.testing.assert_close(probs[0], expected, rtol=0., atol=.001)
    assert rows == 7
