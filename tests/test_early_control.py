import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from shape_rl.early_control import (EarlyControl, FrozenEarlyForecast, METADATA, audit_rows,
                                    audited_forecast, peer_metadata, physical_moments)
from shape_rl.paired_credit import counterfactual_delta


def frozen_files(tmp_path, native=None):
    fit, calibration = tmp_path/'model.npz', tmp_path/'selection.json'
    matrix = np.zeros((7, 2))
    matrix[0] = [.11, .2]
    np.savez(fit, native=np.zeros((2560, 2)) if native is None else native,
             metadata=matrix, priors=np.array([.03, .04]))
    calibration.write_text(json.dumps(dict(base_model='unused', metadata_columns=METADATA,
        priors=[.03, .04], coefficients=dict(half_hidden=.17, zero_hidden=99.))))
    return fit, calibration


def test_peer_metadata_excludes_focal_and_preserves_cross_rank_groups():
    values = torch.arange(16*5, dtype=torch.float64).view(16, 5)
    local = slice(3, 11)
    prompt = torch.arange(8, dtype=torch.float64)+100
    actual = peer_metadata(values, 8, local, prompt)
    expected = []
    for row in range(3, 11):
        group = [i for i in range(row//8*8, (row//8+1)*8) if i != row]
        expected.append(values[group].mean(0))
    torch.testing.assert_close(actual[:, 1:6], torch.stack(expected), atol=0, rtol=0)
    altered = values.clone()
    altered[3] = -10000
    changed = peer_metadata(altered, 8, local, prompt)
    torch.testing.assert_close(actual[0], changed[0], atol=0, rtol=0)
    assert not torch.equal(actual[1], changed[1])
    torch.testing.assert_close(actual[:, -1], prompt.log1p())


def test_physical_moments_absorb_at_horizon_and_hide_future():
    reward = torch.tensor([1., 0., 1., 0.], dtype=torch.float64)
    length = torch.tensor([400., 2304., 2305., 16000.])
    priors = torch.tensor([.03, .04], dtype=torch.float64)
    actual = physical_moments(reward, length, priors)
    torch.testing.assert_close(actual, torch.tensor([[.64, .64], [0., 256/2304], [.03, .04], [.03, .04]], dtype=torch.float64))


def test_partial_audit_expectation_and_online_zero_rejection():
    prediction = torch.tensor([-.1, .4, .7])
    fork = torch.tensor([.3, -.2, .8])
    absent = audited_forecast(prediction, fork, torch.zeros(3, dtype=torch.bool), .5)
    present = audited_forecast(prediction, fork, torch.ones(3, dtype=torch.bool), .5)
    torch.testing.assert_close((absent+present)/2, fork)
    with pytest.raises(ValueError, match='offline-only'):
        EarlyControl(None, None, audit_probability=0)
    with pytest.raises(ValueError, match='standalone'):
        EarlyControl(None, None, reader_batch_size=8)


def test_audit_is_rank_partition_invariant_and_never_selects_ineligible():
    eligible = torch.tensor([True, False, True, True, True, False, True, True])
    whole = audit_rows(eligible, 17, 3, 6, 0)
    parts = torch.cat((audit_rows(eligible[:3], 17, 3, 6, 0), audit_rows(eligible[3:], 17, 3, 6, 3)))
    assert torch.equal(whole, parts) and not whole[~eligible].any()
    assert torch.equal(whole, audit_rows(eligible, 17, 3, 6, 0))


def test_frozen_native_readout_uses_raw_coordinates(tmp_path):
    native = np.random.default_rng(12).normal(size=(2560, 2))*.001
    fit, path = frozen_files(tmp_path, native)
    reader = FrozenEarlyForecast(fit, json.loads(path.read_text()), torch.device('cpu'))
    hidden = torch.arange(3*2560, dtype=torch.float32).view(3, 2560)/1000
    reader.features = lambda pairs: (hidden, [300]*3)
    metadata = torch.arange(21, dtype=torch.float64).view(3, 7)
    prediction, lengths, _ = reader.predict([([], [])]*3, metadata)
    with np.load(fit) as stored:
        expected = hidden.numpy().astype(float)@stored['native']+metadata.numpy()@stored['metadata']
    np.testing.assert_allclose(prediction.numpy(), expected, atol=1e-12, rtol=1e-12)
    assert lengths == [300]*3


def test_half_audit_forward_keeps_plain_loss_and_pays_selected_forks(tmp_path, monkeypatch):
    fit, calibration = frozen_files(tmp_path)
    estimator = EarlyControl(fit, calibration)
    grader = SimpleNamespace(stops={99}, boundaries=lambda rows: [(len(r), len(r), None) for r in rows],
                             grade_ids=lambda rows, answers: [0.]*len(rows))
    obs = dict(plain=torch.zeros(8), generation=SimpleNamespace(generation_kwargs={}, max_completion_length=16384),
        completion_ids=torch.ones(8, 3000, dtype=torch.long), completion_lengths=torch.full((8,), 3000),
        completion_mask=torch.ones(8, 3000), prompt_ids=torch.ones(8, 10, dtype=torch.long),
        prompt_mask=torch.ones(8, 10), first_box_grader=grader, answers=['0']*8, training_seed=1, step=0,
        flop_model=SimpleNamespace(forward=lambda lengths: 0.))
    audited = torch.tensor([True, False]*4)
    monkeypatch.setattr('shape_rl.early_control.audit_rows', lambda *args: audited)

    def draw(obs, first, points, counts, seed, horizon):
        assert points == [(i, 256) for i in (0, 2, 4, 6)]
        assert counts == [1]*4 and horizon == 2048
        rows = [(i, 256, [[1]*400], [0.], [SimpleNamespace(finish_reason='stop')]) for i, _ in points]
        return [], 16384, rows, (4, 4, 576, 1064, .01), 0.

    monkeypatch.setattr('shape_rl.early_control._draw_prefixes', draw)
    actual = estimator(torch.zeros(8), 8, slice(0, 8), obs)
    torch.testing.assert_close(actual, torch.zeros(8))
    substitute = torch.where(audited, -.11, .11)
    expected = .17*counterfactual_delta(torch.zeros(8), 8)*(substitute-.03)
    torch.testing.assert_close(obs['paired_coefficient'], expected)
    assert estimator.reader.base is None
    assert estimator.metrics['branch_draws'] == 4
    assert estimator.metrics['early_audit_fraction'] == .5
    assert obs['paired_replay']['probability'] == .5

    # The short-prefix grader, not a full-trajectory length proxy, defines factual absorption.
    grader.boundaries = lambda rows: [(2000, 2304, 'partial') if len(r) == 2304
                                      else (len(r), len(r), None) for r in rows]
    estimator(torch.zeros(8), 8, slice(0, 8), obs)
    torch.testing.assert_close(obs['paired_replay']['factual'], torch.zeros(8, dtype=torch.float64))


def test_posterior_factual_arm_uses_full_factual_outcome_without_model(tmp_path):
    from shape_rl.early_control import PosteriorEarlyControl

    fit, selection = frozen_files(tmp_path)
    posterior = tmp_path/'posterior.npz'
    matrix = np.zeros((11, 2))
    matrix[9, 0], matrix[10, 1] = 1., 2.
    np.savez(posterior, factual=matrix, priors=np.array([.03, .04]))
    deployment = tmp_path/'deployment.json'
    deployment.write_text(json.dumps(dict(early_model=str(fit), early_selection=str(selection),
        posterior_model=str(posterior), coefficients=dict(factual=.2))))
    estimator = PosteriorEarlyControl(deployment, arm='factual')
    prediction, lengths, _ = estimator._prediction([([], [])], torch.zeros(1, 7),
                                                   torch.tensor([[.03, .04, 1., .5]]))
    torch.testing.assert_close(prediction, torch.tensor([[1., 1.]], dtype=torch.float64))
    assert not lengths and estimator.reader is None and estimator.weight == .2


def test_peer_rank_transfer_ties_and_ineligible_focal_exclusion():
    from shape_rl.early_control import peer_rank_features, rank_transfer

    observed = np.array([[1., 2.], [3., 4.], [9., 10.]])
    np.testing.assert_allclose(rank_transfer(np.array([1., 1., 2.]), observed), [3.5, 3.5])
    np.testing.assert_array_equal(rank_transfer(np.ones(3), observed), [0., 0.])
    tokens = torch.tensor([[1]*256, [1]*128+[2]*128, [2]*256, [3]*256])
    hidden = torch.tensor([[1., 0.], [1., 1.], [0., 1.], [-1., 0.]])
    moments = torch.tensor([[100., 100.], [2., 4.], [6., 8.], [900., 900.]], dtype=torch.float64)
    eligible = torch.tensor([True, True, True, False])
    actual = peer_rank_features(tokens, hidden, moments, eligible, 4)
    torch.testing.assert_close(actual[0], torch.tensor([-2., -2., -2., -2.], dtype=torch.float64))
    altered = moments.clone()
    altered[0] = -1000.
    torch.testing.assert_close(peer_rank_features(tokens, hidden, altered, eligible, 4)[0], actual[0])
    torch.testing.assert_close(actual[3], torch.zeros(4, dtype=torch.float64))
    torch.testing.assert_close(hidden, torch.tensor([[1., 0.], [1., 1.], [0., 1.], [-1., 0.]]))


def test_peer_prediction_gathers_remote_siblings_even_with_no_local_query(tmp_path):
    from shape_rl.early_control import PeerPosteriorControl, peer_rank_features

    fit, selection = frozen_files(tmp_path)
    matrix = np.zeros((13, 2))
    matrix[11:] = np.eye(2)
    posterior, deployment = tmp_path/'peer.npz', tmp_path/'peer.json'
    np.savez(posterior, lexical=matrix, priors=np.array([.03, .04]))
    deployment.write_text(json.dumps(dict(early_model=str(fit), early_selection=str(selection),
        posterior_model=str(posterior), coefficients=dict(lexical=.3))))
    tokens = torch.tensor([[1]*256, [1]*128+[2]*128, [2]*256, [3]*256])
    hidden = torch.zeros(4, 2560)
    moments = torch.tensor([[1., 2.], [2., 4.], [6., 8.], [9., 10.]], dtype=torch.float64)
    eligible = torch.tensor([True, True, True, False])
    expected = peer_rank_features(tokens, hidden, moments, eligible, 4)
    for local in (slice(0, 2), slice(2, 4), slice(3, 4)):
        estimator = PeerPosteriorControl(deployment, arm='lexical')
        gathered = iter((tokens, hidden, moments, eligible))
        calls = []

        def gather(value):
            calls.append(value)
            return next(gathered)

        estimator.gather = gather
        selected = eligible[local]
        pairs = [([], row.tolist()) for row in tokens[local][selected]]
        context = dict(eligible=selected, moments=moments[local], local=local, G=4)
        result, lengths, _ = estimator._prediction(pairs, torch.zeros(len(pairs), 7),
                                                   torch.zeros(len(pairs), 4), context)
        torch.testing.assert_close(result, expected[local][selected, :2])
        assert len(calls) == 4 and not lengths and estimator.reader is None
