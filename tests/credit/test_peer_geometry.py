"""Compare training, saved and online forecasts based on similarity to peers, the other responses to the same problem.
Only the unseen answer has grade one, so the predicted chance of success equals its probability.

P points, J references, D features, Q coefficients."""
import numpy as np
import pandas as pd
import pytest
import torch

from credit.estimator import Readout, std_refs
from credit.evaluate import _values
from credit.reader import peer_values


def _readers(points_PD, refs_JD, spread, categories, named_weight=1., point_spread=1., row_order=None):
    size = len(points_PD)
    rows = np.arange(size) if row_order is None else np.asarray(row_order)
    restore = np.argsort(rows)
    cats_J = np.asarray(categories)
    stats = dict(xmu=np.float32(0), xsd=np.float32(point_spread),
                 amu=np.float32(0), asd=np.float32(spread))
    readout = Readout([1., 0., 0., 0., 0.], peer_match=True)
    readout.load_coefficients(torch.tensor([named_weight, 0., 0., 0., 0., 1., 0.]))
    def train():
        terms = readout.terms(
            torch.from_numpy(points_PD[rows]), torch.from_numpy(rows), torch.from_numpy(restore), 256,
            std_refs(torch.from_numpy(refs_JD), torch.tensor(0.), torch.tensor(spread)),
            torch.from_numpy(cats_J), torch.tensor(0.), torch.tensor(point_spread))
        score, count, _, u, mismatch = terms
        return readout.logits(score, count, u, unseen_cos=mismatch).detach()

    keys = [str(j) for j in range(size)]
    points = pd.DataFrame(dict(prompt_id="p", g=np.arange(size), t=256, trace_id=keys))
    meta = points.assign(cat=cats_J, y1=0.)
    q_Q = readout.coefficients().detach()
    fixed = dict(stats, params=np.zeros(5), comparator=np.zeros(5), unm_grade=1.)
    states = dict(keys=keys, ts=points.t, akeys_p=points.prompt_id, akeys_g=points.g,
                  on=points_PD, off=points_PD, aon=refs_JD, aoff=refs_JD)
    def saved():
        return _values(points.iloc[rows], meta, states, fixed, dict(readout=q_Q), "old")["on"][restore]

    grids = [{256: row} for row in points_PD]
    def online():
        return np.array([peer_values(grids, refs_JD, list(map(str, cats_J)), np.zeros(size), j,
                                     stats, q_Q.numpy(), 1.)[256] for j in range(size)])
    return train, saved, online


def _predictions(*args):
    train, saved, online = _readers(*args)
    logits = train()
    return logits.numpy(), logits.softmax(1)[:, -1].numpy(), saved(), online()


def test_eight_tries_at_exact_peer_mean(monkeypatch):
    points = np.zeros((8, 2560), dtype=np.float32)
    points[:, 0] = [9, -14, -1, 6, 0, -12, -11, 95]
    refs = np.zeros_like(points)
    refs[:, 0] = [0, -1, -1, -1, -1, -1, -1, 6]
    train, saved, online = _readers(points, refs, 1., [0] * 8, point_spread=3.)

    # Softmax hides a common offset, so compare the cosines and logits before normalization.
    logits = Readout.logits
    observed = []

    def record(self, score, count, u, fixed=False, unseen_cos=None):
        result = logits(self, score, count, u, fixed, unseen_cos)
        observed.append(torch.cat((score, unseen_cos[:, None], result), 1).detach())
        return result

    monkeypatch.setattr(Readout, 'logits', record)
    probabilities = train().softmax(1)[:, -1].numpy()
    training = torch.cat(observed)
    # The first point equals the peer mean. Its category cosine is zero and its mismatch is one, giving logits 0 and 1.
    expected = torch.tensor([0., 1., 0., 1.])
    assert torch.equal(training[0].view(torch.int32), expected.view(torch.int32))
    for reader in (saved, online):
        observed.clear()
        np.testing.assert_array_equal(reader(), probabilities)
        # The states with and without the adapter are identical, so mixing points and references preserves logits.
        for bank in torch.cat(observed).split(len(points)):
            assert torch.equal(bank.view(torch.int32), training.view(torch.int32))


def test_peer_reduction_uses_try_order_after_row_shuffle():
    # In float32, adding 2**-24 to 1 rounds back to 1. Canceling 1 with -1 first retains the small term.
    points = np.array([0., 0., 1., 2**-24, -1., -2**-24, 0., 0.], np.float32)[:, None]
    refs = np.array([0.] + [-1.] * 6 + [6.], np.float32)[:, None]
    args = (points, refs, 1., [0] * 8)
    natural, _, online = _readers(*args)
    train, saved, _ = _readers(*args, row_order=[0, 1, 2, 4, 3, 5, 6, 7])
    assert torch.equal(natural(), train())
    np.testing.assert_array_equal(saved(), online())


@pytest.mark.parametrize("references,shift,named_weight", [([0., -1., 0., 1.], 16., 1.),
                                                          ([0.] * 8, 4096., 0.)])
def test_exact_translation_preserves_peer_logits_and_values(references, shift, named_weight):
    refs_JD = np.array(references, np.float32)[:, None]
    points_PD = np.zeros_like(refs_JD)
    points_PD[0] = 1.
    categories = [0] + [1] * (len(references) - 1)
    before = _predictions(points_PD, refs_JD, 3., categories, named_weight)
    after = _predictions(points_PD + shift, refs_JD + shift, 3., categories, named_weight)
    # A reference lies at the peer mean in both cases. Logits 0 and 1 give unseen probability 1 / (1 + exp(-1)).
    np.testing.assert_array_equal(before[0][0, 1:], [0., 1.])
    for original, translated in zip(before, after):
        np.testing.assert_array_equal(original, translated)
    for prediction in before[1:]:
        assert prediction[0] == pytest.approx(0.73105858, abs=1e-7)


@pytest.mark.parametrize("scale", [1e-8, 1e-13])
def test_small_norm_peer_values_match_training(scale):
    points_PD = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], np.float32) * scale
    refs_JD = np.array([[0., 1.], [1., 0.], [1., 1.], [-1., -2.]], np.float32) * scale
    _, train, saved, online = _predictions(points_PD, refs_JD, 1., [0, 1, 0, 1])
    np.testing.assert_allclose(saved, train, atol=1e-7, rtol=0)
    np.testing.assert_allclose(online, train, atol=1e-7, rtol=0)
