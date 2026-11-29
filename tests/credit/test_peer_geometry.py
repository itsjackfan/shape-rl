"""Compare training, saved and online forecasts based on similarity to peers, the other responses to the same problem.
Only the unseen answer has grade one, so the predicted chance of success equals its probability.

P points, J references, D features, Q coefficients."""
import numpy as np
import pandas as pd
import pytest
import torch

from credit.estimator import Readout, std_refs
from credit.evaluate import SavedReader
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
        return SavedReader(states).values(points.iloc[rows], meta, fixed, dict(readout=q_Q), "old")["on"][restore]

    grids = [{256: row} for row in points_PD]
    def online():
        return np.array([peer_values(grids, refs_JD, list(map(str, cats_J)), np.zeros(size), j,
                                     stats, q_Q.numpy(), 1.)[256] for j in range(size)])
    return train, saved, online


def _predictions(*args):
    train, saved, online = _readers(*args)
    logits = train()
    return logits.numpy(), logits.softmax(1)[:, -1].numpy(), saved(), online()


@pytest.mark.parametrize("scale", [1e-8, 1e-13])
def test_small_norm_peer_values_match_training(scale):
    points_PD = np.array([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], np.float32) * scale
    refs_JD = np.array([[0., 1.], [1., 0.], [1., 1.], [-1., -2.]], np.float32) * scale
    _, train, saved, online = _predictions(points_PD, refs_JD, 1., [0, 1, 0, 1])
    np.testing.assert_allclose(saved, train, atol=1e-7, rtol=0)
    np.testing.assert_allclose(online, train, atol=1e-7, rtol=0)
