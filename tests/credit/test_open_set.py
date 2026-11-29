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
from credit.estimator import Pass, PassResult, Readout, _PairedBanks, group_terms, std_refs
from credit.evaluate import _values
from credit.reader import peer_values
from credit.train import TrainingStep, _Checkpoint, parse_args, run


def _terms(points_PD, references_JD, categories_J, centres=None, selected=None):
    zero_D, one_D = torch.zeros(points_PD.shape[1]), torch.ones(points_PD.shape[1])
    if selected is None:
        selected = torch.ones(len(points_PD), dtype=torch.bool)
    return group_terms(points_PD, torch.arange(len(points_PD)), selected, 512,
                       std_refs(references_JD, zero_D, one_D), categories_J, zero_D, one_D, centres=centres)


def test_zero_match_coefficients_preserve_logits():
    points_PD = torch.tensor([[2., 1.], [-1., 3.], [4., 0.]])
    refs_JD = points_PD.roll(1, 0)
    cats_J = torch.tensor([0, 0, 1])
    q_Q = [1.7, -.3, 2.4, -.2, 2.2]
    plain = Readout(q_Q)
    match = Readout(q_Q, width=2, unseen_match=True)
    score_PC, count_PC, _, u_P, _ = _terms(points_PD, refs_JD, cats_J)
    expected = plain.logits(score_PC, count_PC, u_P)
    score_PC, count_PC, _, u_P, miss_P = _terms(points_PD, refs_JD, cats_J, match.centres)
    assert torch.equal(match.logits(score_PC, count_PC, u_P, unseen_cos=miss_P), expected)


@pytest.mark.parametrize('peer_match', [False, True])
def test_match_in_saved_and_online_values(peer_match):
    centres = torch.tensor([[2., -3.], [-4., 1.]])
    points_PD = centres[0] + torch.tensor([[1., 0.], [0., 2.], [-2., -1.], [3., 2.]])
    refs_JD = centres[1] + torch.tensor([[3., 0.], [-3., 4.], [-8., -6.], [-2., 0.]])
    cats_J = torch.tensor([0, 1, 1, 2])
    scores_PC, count_PC, _, u_P, miss_P = _terms(points_PD, refs_JD, cats_J, centres)
    # The first response cannot match itself. The best peer category gives mismatch 1 - (-0.6 - 0.8)/2 = 1.7.
    assert miss_P[0].item() == pytest.approx(1.7)

    point_mu, point_sd, ref_mu, ref_sd = 3., 2., -1., 4.
    raw_PD = points_PD.numpy() * point_sd + point_mu
    raw_JD = refs_JD.numpy() * ref_sd + ref_mu
    stats = dict(xmu=point_mu, xsd=point_sd, amu=ref_mu, asd=ref_sd)
    q_Q = torch.zeros(5)
    ab = torch.tensor([.3, .8])
    handle = dict(kind="match", unseen=ab, point_centre=centres[0], reference_centre=centres[1])
    readout = dict(stats, params=q_Q.numpy(), comparator=q_Q.numpy(), unm_grade=1.)
    if peer_match:
        q_Q = torch.cat((q_Q, ab))
        handle = None
        miss_P = 1 - scores_PC.masked_fill(count_PC == 0, -torch.inf).max(1).values

    tries_J = np.arange(len(cats_J))
    keys = [f"p-{j}" for j in tries_J]
    points = pd.DataFrame(dict(prompt_id="p", g=tries_J, t=512, trace_id=keys))
    meta = points.assign(cat=cats_J.numpy(), y1=0.)
    states = dict(keys=keys, ts=points.t, akeys_p=points.prompt_id, akeys_g=tries_J,
                  on=raw_PD, off=raw_PD, aon=raw_JD, aoff=raw_JD)
    saved_P = _values(points, meta, states, readout, dict(readout=q_Q, handle=handle), "comp")["on"]
    grids = [{512: row_D} for row_D in raw_PD]
    answers = [str(int(c)) for c in cats_J]
    online_P = [peer_values(grids, raw_JD, answers, meta.y1, j, stats, q_Q.numpy(), 1., handle)[512]
                for j in tries_J]
    for j in tries_J:
        changed_refs, changed_answers = list(raw_JD), answers.copy()
        changed_refs[j] = changed_answers[j] = None
        assert peer_values(grids, changed_refs, changed_answers, meta.y1, j, stats,
                           q_Q.numpy(), 1., handle)[512] == online_P[j]

    # Only the unseen category has grade one, so the predicted value equals its probability. All named logits are zero.
    for probability_P in (saved_P, np.asarray(online_P)):
        odds_P = probability_P / (1 - probability_P)
        special_P = np.log(odds_P * (count_PC > 0).sum(1).numpy())
        np.testing.assert_allclose(special_P / (ab[0] + ab[1] * u_P).numpy(), miss_P.numpy(), atol=1e-6)


@pytest.mark.parametrize('which', ['old', 'comp'])
@pytest.mark.parametrize('own_ending', [False, True])
def test_saved_value_requires_two_answered_peers(which, own_ending):
    points = pd.DataFrame(dict(prompt_id=['p', 'p'], g=[0, 1], t=512, trace_id=['p-0', 'p-1']))
    meta = points.assign(cat=[0 if own_ending else -1, 1], y1=0.)
    raw_PD = np.array([[1., 0.], [0., 1.]], dtype=np.float32)
    answered = np.array([0, 1] if own_ending else [1])
    states = dict(keys=points.trace_id, ts=points.t, on=raw_PD, off=raw_PD,
                  akeys_p=points.prompt_id.iloc[answered], akeys_g=answered,
                  aon=raw_PD[answered], aoff=raw_PD[answered])
    q_Q = torch.tensor([0., 0., 0., 0., 0., 1., 0.])
    readout = dict(xmu=0., xsd=1., amu=0., asd=1., params=q_Q.numpy(),
                   comparator=q_Q.numpy(), unm_grade=1.)
    values = _values(points, meta, states, readout, dict(readout=q_Q), which)
    assert all(np.isnan(value_N[0]) for value_N in values.values())


def test_equal_and_orthogonal_to_reference():
    centres = torch.tensor([[9., 7.], [-3., 2.]])
    points_PD = centres[0] + torch.eye(2)
    refs_JD = centres[1] + torch.tensor([[3., 0.], [1., 0.]])
    *_, miss_P = _terms(points_PD, refs_JD, torch.zeros(2, dtype=torch.long), centres)
    torch.testing.assert_close(miss_P, torch.tensor([0., 1.]))


def test_mismatch_gradients_reach_query_and_matching_peers():
    points_PD = torch.tensor([[1., 0.], [2., 2.], [3., 3.]], requires_grad=True)
    refs_JD = torch.tensor([[1., 0.], [1., 1.], [1., -2.]], requires_grad=True)
    cats_J = torch.tensor([0, 1, 1])
    *_, miss_P = _terms(points_PD, refs_JD, cats_J, torch.zeros(2, 2), torch.tensor([True, False, False]))
    miss_P.sum().backward()
    assert points_PD.grad.norm(dim=1).bool().tolist() == [True, False, False]
    assert refs_JD.grad.norm(dim=1).bool().tolist() == [False, True, True]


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
        return SimpleNamespace(row=response[0], backward=lambda: None)

    def cue(items, adapter, grad=False):
        states = [[h.row, (t or 768) / 256] for h, t in items]
        return torch.tensor(states, dtype=torch.float32, requires_grad=grad)

    encoder = SimpleNamespace(dev="cpu", has_stream=False, read=read, cue=cue, params=lambda _: [],
                              total_size=lambda: 0., state_dict=dict, load_state_dict=lambda _: None)
    tries = {"p": (None, [0], [[0], [1], [2]])}
    stats = [torch.full((2,), v) for v in (1., 2., 2., 4.)]
    return data, encoder, tries, stats


@pytest.mark.parametrize("flags,weight", [([], .01), (["--centre-momentum", "0.9"], .1)])
def test_centres_count_each_training_state_once(small_reader, flags, weight):
    data, encoder, tries, stats = small_reader
    ps = Pass(data, encoder, tries, "adapted", *stats, beta=2.)
    readout = Readout(width=2, unseen_match=True)
    args = parse_args(["train", "cache", "out", "--unseen-match", *flags])
    step = TrainingStep(encoder, readout, args)

    # The five point states average (1.2, 1.4). The three answer states average (1, 3).
    mean_PD = torch.tensor([[(1.2 - 1) / 2, (1.4 - 1) / 2], [(1 - 2) / 4, (3 - 2) / 4]])
    expected = torch.zeros_like(mean_PD)
    for _ in range(2):
        expected.lerp_(mean_PD, weight)
        step.step(ps, 0, 1.)
        ps.run(0, readout)
        assert torch.equal(readout.centres, expected)


def test_mismatch_in_training_window_and_checking_sample(small_reader, tmp_path, capsys):
    data, encoder, tries, stats = small_reader
    full = vars(data.problems[0])
    only_last = {256: PositionGroup(np.arange(3), np.array([False, False, True]))}
    data.problems[1] = SimpleNamespace(**(full | dict(groups=only_last, loss_points=1)))
    data.problems[2] = SimpleNamespace(**(full | dict(split="checking")))
    flags = ["train", "cache", str(tmp_path), "--unseen-match", "--centre-momentum", "1",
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


def _checkpoint(path, readout, *flags):
    args = parse_args(["train", "cache", str(path), *flags])
    encoder = SimpleNamespace(state_dict=dict, load_state_dict=lambda _: None)
    opt = torch.optim.AdamW(readout.parameters())
    return _Checkpoint(path, args, encoder, readout, None, opt, 0)


def test_plain_group_and_checkpoint(tmp_path):
    pts_PD = torch.tensor([[1., 0.], [-1., 0.], [0., 0.]])
    refs_JD = torch.tensor([[1., 3.], [2., 0.], [0., 0.]])
    selected = torch.tensor([True, False, False])
    score_PC, count_PC, target_P, u_P, feature = _terms(pts_PD, refs_JD, torch.arange(3), selected=selected)
    assert torch.equal(score_PC, torch.tensor([[0., 1., -1.]]))
    assert count_PC.tolist() == [[0, 1, 1]] and target_P.tolist() == [3]
    assert u_P.item() == pytest.approx(np.log(3)) and feature is None

    readout = Readout()
    _checkpoint(tmp_path, readout).save("checkpoint.pt")
    saved = torch.load(tmp_path / "checkpoint.pt", weights_only=False)
    assert set(saved) == {"readout", "handle", "aux", "opt", "kernels", "state", "args"}
    assert saved["handle"] is None and "unseen_match" not in saved["args"] and "centre_momentum" not in saved["args"]
    assert "paired_banks" not in saved["args"] and "skip_singleton_pairs" not in saved["args"]
    assert 'peer_match' not in saved['args'] and 'shift_penalty' not in saved['args']
    assert torch.equal(saved["readout"], torch.tensor([1., 0., 1., 0., -3.]))


@pytest.mark.parametrize("extend", [False, True])
@pytest.mark.parametrize("momentum", [None, .9, .99])
def test_restore_match_handle(tmp_path, extend, momentum):
    readout = Readout(width=2, unseen_match=True)
    handle = dict(kind="match", unseen=torch.tensor([.2, .7]),
                  point_centre=torch.tensor([1., 2.]), reference_centre=torch.tensor([-3., 4.]))
    readout.load_handle(handle)
    flags = ["--unseen-match"]
    if momentum is not None:
        flags += ["--centre-momentum", str(momentum)]
    _checkpoint(tmp_path, readout, *flags).save("checkpoint.pt")
    args = torch.load(tmp_path / "checkpoint.pt", weights_only=False)["args"]
    if momentum is None:
        assert "centre_momentum" not in args
    else:
        assert args["centre_momentum"] == momentum

    restored = Readout(width=2, unseen_match=True)
    continuation = ["--extend", "--max-updates", "20"] if extend else []
    _checkpoint(tmp_path, restored, *flags, *continuation).resume("cpu")
    saved = restored.handle()
    assert set(saved) == set(handle) and saved["kind"] == "match"
    for key in ("unseen", "point_centre", "reference_centre"):
        assert torch.equal(saved[key], handle[key])
    changed = [] if momentum == .9 else ["--centre-momentum", ".9"]
    with pytest.raises(ValueError, match="centre_momentum"):
        _checkpoint(tmp_path, restored, "--unseen-match", *changed, *continuation).resume("cpu")


def test_momentum_requires_match():
    with pytest.raises(SystemExit):
        parse_args(["train", "cache", "out", "--centre-momentum", ".9"])


@pytest.mark.parametrize('peers', [None, torch.tensor([[0., 1., 0., 0.], [1., 0., 1., 1.]])])
def test_peer_match_logits_are_translation_invariant(peers):
    readout = Readout([1., .25, 2., .5, -1., .75], peer_match=True)
    readout.load_coefficients(torch.tensor([1., .25, 2., .5, -1., .75, 2., -1.]))
    points = torch.tensor([[5., -2.], [2., 1.], [-3., 4.], [1., 6.]])
    refs = torch.tensor([[12., 4.], [-4., 2.], [6., -8.], [-2., 3.]])
    mean, sd = torch.tensor([1., -2.]), torch.tensor([2., 4.])
    def logits(x, a):
        terms = readout.terms(x, torch.arange(4), torch.arange(2), 256,
                              std_refs(a, -mean, sd.flip(0)), torch.tensor([0, 1, 1, 2]), mean, sd, peers=peers)
        score, count, _, u, miss = terms
        expected_miss = torch.stack([1 - s[n > 0].max() for s, n in zip(score, count)])
        torch.testing.assert_close(miss, expected_miss)
        return readout.logits(score, count, u, unseen_cos=miss)

    shift = torch.tensor([4096., -2048.])
    before, after = logits(points, refs), logits(points + shift, refs + shift)
    assert torch.equal(before, after)
    assert before[0, -1] != before[1, -1]


@pytest.fixture
def shifted_reader(small_reader):
    data, encoder, tries, stats = small_reader
    data.problems[0].reference_rows_J = [5, 6, 7]
    # Row 2 supplies a peer state after its answer. Its large cached features must not affect the shift penalty.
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


def test_penalty_gradient_uses_matched_points_and_endings(shifted_reader):
    data, encoder, tries, stats, delta = shifted_reader
    ps = Pass(data, encoder, tries, 'adapted', *stats, beta=2.)
    # A zero coefficient on cosine similarity isolates the shift penalty even when a centered state has zero norm.
    readout = Readout([0., 0., 1., 0., -3.])
    ps.run(0, readout, grad=True, norm=4.)
    original = delta.grad.clone()
    delta.grad.zero_()
    ps.shift_penalty = .5
    ps.run(0, readout, grad=True, norm=4.)
    # The mean shifts at tokens 256 and 512 and at the answer are (4, -2), (0, 0) and (-1, 3), respectively.
    expected = torch.zeros_like(delta)
    expected[:2] = .25 * torch.tensor([4., -2.]) / (4 * stats[1].square())
    expected[5:] = .25 * torch.tensor([-1., 3.]) / (3 * stats[3].square())
    torch.testing.assert_close(delta.grad - original, expected, atol=1e-6, rtol=1e-5)


def test_peer_match_training_and_resume(small_reader, tmp_path):
    data, encoder, tries, stats = small_reader
    data.problems[1] = SimpleNamespace(**(vars(data.problems[0]) | dict(split='checking')))
    init = dict(zip(('xmu', 'xsd', 'amu', 'asd'), [s.numpy() for s in stats]))
    init['params'] = [1., 0., 1., 0., -3.]
    base = ['train', 'cache', str(tmp_path), '--spr-beta', '2', '--spr-boundary', 'one']

    def train(tag, *flags):
        run(parse_args(base + ['--tag', tag, *flags]), encoder, data, tries, init)
        return torch.load(tmp_path / tag / 'checkpoint.pt', weights_only=False)

    full = train('full', '--peer-match', '--max-updates', '2')
    train('split', '--peer-match', '--max-updates', '1')
    restored = train('split', '--peer-match', '--max-updates', '2', '--extend')
    assert torch.equal(full['readout'], restored['readout'])
    assert full['handle'] is None and full['readout'][-2:].abs().sum() > 0
    assert full['state']['log']['evals'][-1]['checking']['mismatch']['other_points'] == 3
    for flags, key in [([], 'peer_match'), (['--peer-match', '--shift-penalty', '0.0001'], 'shift_penalty')]:
        with pytest.raises(ValueError, match=key):
            train('split', '--extend', '--max-updates', '3', *flags)


def _banks(cats, skip_singleton_pairs=False):
    return _PairedBanks(cats.numpy(), np.random.default_rng(1), cats.device, skip_singleton_pairs)


def test_paired_banks_keep_rare_matches_and_equal_counts():
    cats = torch.tensor([0, 0, 1, 1, 1, 2])
    owners = torch.arange(len(cats))
    rows, _, peers, extra = _banks(cats).views(owners)
    assert extra.tolist() == [0, 1, 2, 3, 4]
    assert not peers[torch.arange(len(rows)), rows].any()
    assert peers[0, 1] == 1 and peers[1, 0] == 1
    assert peers[5].tolist() == [1, 1, 1, 1, 1, 0]  # Only try 5 gives this answer, so all its peers miss it.
    for j, absent in zip(extra, peers[len(cats):]):
        present_counts = cats[peers[j].bool()].bincount(minlength=3)
        absent_counts = cats[absent.bool()].bincount(minlength=3)
        assert present_counts[cats[j]] > 0 and absent_counts[cats[j]] == 0
        assert torch.equal(present_counts.sort().values, absent_counts.sort().values)

    uniform = _banks(torch.zeros(3, dtype=torch.long))
    _, _, peers, extra = uniform.views(owners[:3])
    assert len(extra) == 0 and torch.equal(peers, 1 - torch.eye(3))


@pytest.mark.parametrize('categories, retained', [
    ([0, 0, 1, 1, 1, 1], [2, 3, 4, 5]),  # Each retained pair exchanges two references.
    ([0, 0, 1, 2], [0, 1]),  # One reference changes and one peer stays in both banks.
])
def test_skip_singleton_pairs_preserves_other_sampled_banks(categories, retained):
    cats = torch.tensor(categories)
    owners = torch.arange(len(cats))
    _, old_keys, old_peers, _ = _banks(cats).views(owners)
    _, keys, peers, extra = _banks(cats, skip_singleton_pairs=True).views(owners)
    assert extra.tolist() == retained
    original = dict(zip(old_keys.tolist(), old_peers))
    for key, bank in zip(keys.tolist(), peers):
        owner = key % len(cats)
        expected = original[key] if owner in retained else (owners != owner).float()
        assert torch.equal(bank, expected)


def test_bank_terms_use_only_retained_endings():
    points = torch.tensor([[2., 0.], [0., 1.], [0., -1.], [-1., 0.]])
    refs = torch.tensor([[80., 20.], [3., 1.], [-1., 1.], [50., -30.]], requires_grad=True)
    cats = torch.arange(4)
    zero, one = torch.zeros(2), torch.ones(2)
    mask = torch.tensor([[0., 1., 1., 0.], [0., 0., 1., 0.]])
    score, count, target, _, miss = group_terms(
        points, cats, torch.tensor([0, 0]), 256, std_refs(refs, zero, one), cats, zero, one,
        centres=torch.zeros(2, 2), peers=mask)
    assert torch.equal(count, mask) and target.tolist() == [4, 4]
    torch.testing.assert_close(score, torch.tensor([[0., 1., -1., 0.], [0., 0., 0., 0.]]))
    torch.testing.assert_close(miss, torch.tensor([1 - 3 / np.sqrt(10), 1 + 1 / np.sqrt(2)]).float())
    (score.sum() + miss.sum()).backward()
    assert refs.grad.norm(dim=1).bool().tolist() == [False, True, True, False]


def test_singleton_banks_preserve_other_reference_gradients():
    cats = torch.tensor([0, 0, 0, 1])
    points = torch.eye(4)[:, :2]
    refs = torch.tensor([[2., 1.], [-1., 4.], [-3., 0.], [2., 2.]], requires_grad=True)
    zero, one, own = torch.zeros(2), torch.ones(2), torch.arange(4)
    rows, _, peers, _ = _banks(cats).views(own)
    scores, *_ = group_terms(points, own, rows, 256, std_refs(refs, zero, one), cats, zero, one, peers=peers)
    # Only try 3 has multiple references. Centering a single reference gives zero cosine and zero gradient.
    unit = torch.nn.functional.normalize(refs[:3] - refs[:3].mean(0), dim=1)
    direction = torch.nn.functional.normalize(points[3] - points[:3].mean(0), dim=0)
    expected = torch.autograd.grad((unit @ direction).mean(), refs)[0]
    torch.testing.assert_close(torch.autograd.grad(scores.sum(), refs)[0], expected)


def test_paired_self_prediction_uses_each_banks_own_future(small_reader):
    data, encoder, tries, stats = small_reader
    ps = Pass(data, encoder, tries, 'adapted', *stats, beta=2., boundary='one')
    ro = Readout(width=2, unseen_match=True)
    ro.load_handle(dict(kind='match', unseen=torch.tensor([1., .5]),
                        point_centre=torch.zeros(2), reference_centre=torch.zeros(2)))
    cats = torch.tensor([0, 1, 1])
    banks = _banks(cats)
    anchors = torch.tensor([[3., 1.], [-2., 1.], [3., 5.]])
    refs = std_refs(anchors, *stats[2:])
    own = torch.arange(3)
    mask = torch.tensor([True, True, False])
    future, forecasts = {}, []
    for t in [512, 256]:
        points = torch.tensor([[2., 1.], [1., 2.], [-1., 0.]]) * (t / 256)
        _, actual = ps._loss(points, own, mask, t, refs, cats, ro, True, future, PassResult(), banks=banks)
        # Try 0 sees both peers. For try 1, peer 2 supplies the matching answer and peer 0 makes the target unseen.
        rows = torch.tensor([0, 1, 1])
        peers = torch.tensor([[0., 1., 1.], [0., 0., 1.], [1., 0., 0.]])
        score, count, target, u, miss = ro.terms(points, own, rows, t, refs, cats, *stats[:2], peers=peers)
        assert target.tolist() == [2, 1, 2]
        logp = ro.logits(score, count, u, unseen_cos=miss).log_softmax(1)
        losses = -logp[torch.arange(3), target]
        if forecasts:
            teacher = forecasts[0]
            losses -= 2 * (teacher * logp.masked_fill(teacher == 0, 0.)).sum(1)
        expected = losses[0] + losses[1:].mean()
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual, ro.parameters())
        expected_grad = torch.autograd.grad(expected, ro.parameters())
        for got, want in zip(actual_grad, expected_grad):
            torch.testing.assert_close(got, want)
        forecasts.append(logp.detach().exp())


def test_open_set_step_keeps_its_losses_and_gradients(small_reader):
    data, encoder, tries, stats = small_reader
    ps = Pass(data, encoder, tries, 'adapted', *stats, beta=2., boundary='one')
    ro = Readout(width=2, unseen_match=True)
    args = parse_args(['train', 'cache', 'out', '--unseen-match', '--centre-momentum', '.9'])
    result, _, _ = TrainingStep(encoder, ro, args).step(ps, 0, 4.)
    expected = [2.1429316997528076, 0.14293169975280762, 3.717736005783081, 0.7177358865737915]
    assert [r[2] for r in result.records] == expected
    assert torch.equal(ro.coefficients().grad, torch.tensor([.37475145, .41170657, .16907786, .117195845, -.22571111]))
    assert torch.equal(ro.unseen.grad, torch.tensor([-.14343867, -.09781479]))


def test_paired_banks_reject_explicit_forecast_offsets(capsys):
    with pytest.raises(SystemExit):
        parse_args(['train', 'cache', 'out', '--paired-banks', '--spr-beta', '2', '--spr-reach', '1,4'])
    assert '--spr-reach' in capsys.readouterr().err.split('error:')[-1]


def test_skip_singleton_pairs_requires_paired_banks(capsys):
    with pytest.raises(SystemExit):
        parse_args(['train', 'cache', 'out', '--peer-match', '--skip-singleton-pairs'])
    assert '--skip-singleton-pairs requires --paired-banks' in capsys.readouterr().err


@pytest.mark.parametrize('match_flags', [('--unseen-match', '--centre-momentum', '.9'), ('--peer-match',)])
def test_bank_training_resume_and_natural_checking(small_reader, tmp_path, match_flags):
    data, encoder, tries, stats = small_reader
    data.problems[1] = SimpleNamespace(**(vars(data.problems[0]) | dict(split='checking')))
    init = dict(zip(('xmu', 'xsd', 'amu', 'asd'), [s.numpy() for s in stats]))
    init['params'] = [1., 0., 1., 0., -3.]
    flags = ['train', 'cache', str(tmp_path), '--spr-beta', '2', '--spr-boundary', 'one',
             *match_flags, '--eval-every', '1', '--log-every', '1']

    def train(tag, *args):
        run(parse_args(flags + ['--tag', tag, *args]), encoder, data, tries, init)
        return torch.load(tmp_path / tag / 'checkpoint.pt', weights_only=False)

    full = train('paired', '--max-updates', '2', '--paired-banks')
    train('split', '--max-updates', '1', '--paired-banks')
    resumed = train('split', '--max-updates', '2', '--extend', '--paired-banks')
    assert torch.equal(resumed['readout'], full['readout'])
    natural = full['state']['log']['evals'][-1]['checking']['mismatch']
    assert (natural['unseen_points'], natural['other_points']) == (1, 3)
    twin = train('twin', '--max-updates', '2')
    assert not torch.equal(twin['readout'], full['readout'])
    if '--peer-match' in match_flags:
        assert full['handle'] is resumed['handle'] is twin['handle'] is None
        assert full['readout'][5:].any()  # The final coefficients weight the peer mismatch.
        # Each paired bank holds one reference here. Skipping those pairs gives every prefix its usual unpaired weight.
        switches = ['--paired-banks', '--skip-singleton-pairs']
        fallback = train('fallback', '--max-updates', '2', *switches)
        assert torch.equal(fallback['readout'], twin['readout'])
        with pytest.raises(ValueError, match='skip_singleton_pairs'):
            train('paired', '--extend', '--max-updates', '3', *switches)
    else:
        for key in ['unseen', 'point_centre', 'reference_centre']:
            assert torch.equal(resumed['handle'][key], full['handle'][key])
        for key in ['point_centre', 'reference_centre']:
            assert torch.equal(twin['handle'][key], full['handle'][key])
    for tag, switches in [('twin', ['--paired-banks']), ('split', [])]:
        with pytest.raises(ValueError, match='paired_banks'):
            train(tag, '--extend', '--max-updates', '3', *switches)
