"""Compare training, saved and online forecasts based on similarity to peers, the other responses to the same problem.
Only the unseen answer has grade one, so the predicted chance of success equals its probability.

P points, J references, D features, Q coefficients."""
import numpy as np
import pandas as pd
import pytest
import torch

from credit.estimator import Readout, std_refs
from credit.evaluate import SavedReader
from credit.forecast import Forecast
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
    points = pd.DataFrame(dict(prompt_id="p", g=np.arange(size), t=256, first=512, trace_id=keys))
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


def test_plain_cosine_forecast_matches_training_for_small_vectors():
    scale = 1e-6
    states = torch.tensor([[1., 0.], [0., 0.], [0., 0.]]) * scale
    refs = torch.tensor([[0., 0.], [1., 0.], [-1., 0.]]) * scale
    readout = Readout([1., 0., 0., 0., 0.])
    cats = torch.arange(3)
    scores, counts, _, u, _ = readout.terms(
        states, cats, torch.tensor([0]), 256, std_refs(refs, 0., 1.), cats, 0., 1.)
    # Only reference 1 has grade one, so its probability is the expected grade.
    expected = readout.logits(scores, counts, u).softmax(-1)[0, 1].item()
    fixed = dict(xmu=0., xsd=1., amu=0., asd=1.)
    forecast = Forecast(fixed, readout.coefficients().detach().numpy(), 0.)
    points = states.numpy()
    value = forecast(points[0], points[1:], refs[1:].numpy(), cats[1:].numpy(), np.array([1., 0.]), 256)
    assert value == pytest.approx(expected, abs=1e-7)


@pytest.mark.parametrize('which', ['old', 'comp'])
def test_saved_prefix_uses_only_interior_states_from_its_reference_bank(which):
    # Try 1 has already answered at 256. Try 2 answers at 300, try 3 has no endpoint,
    # and try 4's only state follows its answer.
    tries = [0, 1, 1, 2, 3, 4, 0, 2, 0]
    positions = [256, 200, 256, 256, 256, 256, 290, 300, 384]
    points = pd.DataFrame(dict(prompt_id='p', g=tries, trace_id=list(map(str, tries)), t=positions,
                               first=[512, 256, 256, 300, 512, 220, 512, 300, 512]))
    meta = points.drop_duplicates('g').assign(cat=lambda df: df.g, y1=[0., 1., 0., 0., 0.])
    prefixes = np.array([[1, 2], [-1, 2], [0, -1], [3, 0], [-7, 9], [4, -5], [1, 2], [-3, 1], [1, 2]],
                        np.float32)
    refs = np.array([[0, 0], [1, 0], [0, 1], [-1, -1]], np.float32)
    bank = [0, 1, 2, 4]
    states = dict(keys=points.trace_id, ts=positions, akeys_p=['p'] * 4, akeys_g=bank,
                  on=prefixes, off=prefixes, aon=refs, aoff=refs)
    params = np.array([2., 0., 0., 0., -1.], np.float32)
    fixed = dict(xmu=0., xsd=1., amu=0., asd=1., params=params, comparator=params, unm_grade=0.)
    values = SavedReader(states).values(points, meta, fixed, {'readout': torch.from_numpy(params)}, which)

    # Replay eligible saved states at the query position through the online reader.
    grid = [{256: prefixes[0], 290: prefixes[6]}, {}, {256: prefixes[3]}, {}, {}]
    if which == 'old':
        grid[2][290] = prefixes[3]  # 256 is the nearest state strictly before try 2's answer.
    online_refs = [refs[0], refs[1], refs[2], None, refs[3]]
    expected = peer_values(grid, online_refs, list(map(str, range(5))), meta.y1.tolist(),
                           0, fixed, params, 0.)
    assert values['on'][0] == pytest.approx(expected[256], abs=1e-7)
    if which == 'old':
        assert values['on'][6] == pytest.approx(expected[290], abs=1e-7)
    else:
        assert all(np.isnan(v[6]) for v in values.values())
    assert all(np.isnan(v[-1]) for v in values.values())
