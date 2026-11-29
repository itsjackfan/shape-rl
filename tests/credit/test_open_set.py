"""Test answer forecasts with a category for answers absent from the bank of other responses to the same problem.
The readout maps similarities to logits for each answer category.

P points, J sampled responses (tries), C answer categories, D state features, Q readout coefficients."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from credit.data import PositionGroup
from credit.estimator import Readout
from credit.train import parse_args, run


@pytest.fixture
def small_reader():
    """Three responses give two distinct answers. Each state encodes its response index and token position."""
    rows_J = np.arange(3)
    owners = np.array([0, 1, 2, 1, 2])
    groups = {256: PositionGroup(rows_J, np.array([True, True, False])),
              512: PositionGroup(np.array([3, 4]), np.ones(2, bool))}
    problem = SimpleNamespace(try_rows_J=rows_J, groups=groups, split="train", tokens=20, loss_points=4)
    meta = pd.DataFrame(dict(prompt_id="p", g=rows_J, cat=[0, 1, 1], T1=768))
    data = SimpleNamespace(problems={0: problem}, tri_N=owners, meta=meta, first_J=meta.T1.values)

    def read(prompt, response, end, **kwargs):
        return SimpleNamespace(row=response[0])

    def cue(items, adapter, grad=False):
        states = [[h.row, (t or 768) / 256] for h, t in items]
        return torch.tensor(states, dtype=torch.float32, requires_grad=grad)

    encoder = SimpleNamespace(dev="cpu", read=read, cue=cue, params=lambda: [],
                              total_size=lambda: 0., state_dict=dict, load_state_dict=lambda _: None)
    tries = {"p": (None, [0], [[0], [1], [2]])}
    stats = [torch.full((2,), v) for v in (1., 2., 2., 4.)]
    return data, encoder, tries, stats


def test_mismatch_in_training_window_and_checking_sample(small_reader, tmp_path, capsys, monkeypatch):
    data, encoder, tries, stats = small_reader
    full = vars(data.problems[0])
    only_last = {256: PositionGroup(np.arange(3), np.array([False, False, True]))}
    data.problems[1] = SimpleNamespace(**(full | dict(groups=only_last, loss_points=1)))
    data.problems[2] = SimpleNamespace(**(full | dict(split="checking")))
    # Fixed centres give the same known mismatch for each occurrence in either reporting window.
    monkeypatch.setattr(Readout, "update_centres", lambda self, totals: None)
    flags = ["train", "cache", str(tmp_path), "--unseen-match",
             "--spr-beta", "2", "--readout-lr", "0", "--log-every", "2"]
    readout = dict(zip(("xmu", "xsd", "amu", "asd"), [s.numpy() for s in stats]))
    readout["params"] = [1., 0., 1., 0., -3.]
    run(parse_args(flags + ["--max-updates", "3"]), encoder, data, tries, readout)
    run(parse_args(flags + ["--extend", "--max-updates", "4"]), encoder, data, tries, readout)
    lines = capsys.readouterr().out.splitlines()
    train = next(line for line in lines if line.startswith("[train] update 4:"))
    checking = next(line for line in lines if "[eval] update 4 | checking:" in line)
    train_report = json.loads(train.rsplit(" | ", 1)[1])["mismatch"]
    eval_report = json.loads(checking.split("checking: ", 1)[1])["mismatch"]

    # Only try 0 has an unseen answer. Its peers share an answer, so their category score averages 1/sqrt(2) and 0.
    unseen = 1 - .5 / np.sqrt(2)
    other = [1., 0., 1.]
    for report, seen in [(eval_report, other), (train_report, other + [1 + 1 / np.sqrt(2)])]:
        assert report == pytest.approx(dict(unseen_points=1, other_points=len(seen), unseen_mean=unseen,
                                            other_mean=np.mean(seen), std=np.std([unseen, *seen])))


@pytest.fixture
def shifted_reader(small_reader):
    data, encoder, tries, stats = small_reader
    data.problems[0].reference_rows_J = [5, 6, 7]
    # Row 2 supplies a peer state after its answer.
    data.states_ND = np.array([[0, 1], [1, 1], [90, 90], [1, 2], [2, 2],
                               [0, 3], [1, 3], [2, 3]], dtype=np.float32)
    base_cue = encoder.cue
    delta = torch.tensor([[3., 1.], [5., -5.], [6., 3.], [-2., 4.], [2., -4.],
                          [-2., 4.], [-1., 3.], [0., 2.]], requires_grad=True)
    rows = {256: [0, 1, 2], 512: [3, 4], None: [5, 6, 7]}

    def cue(items, adapter, grad=False):
        return base_cue(items, adapter) + delta[rows[items[0][1]]]

    encoder.cue = cue
    return data, encoder, tries, stats, delta
