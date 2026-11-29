"""Test heads that predict credit, the change in the chance of a correct answer between two positions in a response.
Exchanging the span between those positions with another span tests which state changes affect the prediction.

N points, J sampled responses (tries), S spans, D features, C answer slots, Q readout coefficients."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from credit_studies.span_change import span_change_head as span
from credit.data import PositionGroup


def toy_pool():
    """Each problem has three responses on a 256-token grid. Two share an answer and one gives a unique answer."""
    rng = np.random.default_rng(9)
    t_N = np.arange(1, 13) * 256
    owners_N = np.repeat(np.arange(9), len(t_N))
    positions_N = np.tile(t_N, 9)
    problems = {}
    for p, split in enumerate(("train", "train", "val")):
        owners_J = 3 * p + np.arange(3)
        groups = {}
        for t in t_N[:-1]:
            rows = np.flatnonzero(np.isin(owners_N, owners_J) & (positions_N == t))
            groups[t] = PositionGroup(rows, np.ones(3, bool))
        problems[p] = SimpleNamespace(try_rows_J=owners_J, groups=groups, split=split,
                                      reference_rows_J=(owners_J + 1) * len(t_N) - 1)
    return SimpleNamespace(states_ND=rng.normal(size=(len(t_N)*9, 5)).astype("f"), tri_N=owners_N, tt_N=positions_N,
                           meta=pd.DataFrame({"cat": [2, 2, 7]*3}), problems=problems,
                           xmu_D=np.zeros(5, "f"), xsd_D=np.ones(5, "f"), amu_D=np.zeros(5, "f"), asd_D=np.ones(5, "f"))


def test_own_ending_and_unseen_target():
    data = toy_pool()
    q_Q = [1, .5, 1, -.5, -2]
    problem = data.problems[0]
    before = list(span.training_tries(data, problem, q_Q))
    data.states_ND[problem.reference_rows_J[0]] += 12
    after = list(span.training_tries(data, problem, q_Q))
    for component in (3, 4):  # Answer references from other responses and logits at the scored positions.
        np.testing.assert_array_equal(before[0][component], after[0][component])
    assert before[0][-1] == 0 and before[2][-1] == 1
    assert before[2][3].shape[0] == 2  # Both peers give one answer, leaving a second slot for unseen answers.


def test_donors_match_width_and_exclude_both_endpoints():
    t_N = np.arange(1, 11) * 256
    pairs = span.grid_pairs(t_N)
    swap = span.donors(t_N, pairs, pairs, np.random.default_rng(1), exact=True)
    for (a, b), (u, v) in zip(pairs, swap):
        possible = [(i, j) for i, j in pairs if (j < a or i > b) and t_N[j]-t_N[i] == t_N[b]-t_N[a]]
        assert (u, v) in possible if possible else (u, v) == (-1, -1)


def irregular_yardstick(data, read, missing_peer=False):
    g_N = data.tri_N % 3
    p_N = data.tri_N // 3
    t_N = data.tt_N + (data.tt_N // 256)**2
    if missing_peer:
        t_N[1] += 130  # No peer lies within 128 tokens of this point.
    first_N = np.where(g_N == 0, 1820, 2130)
    points = pd.DataFrame(dict(trace_id=data.tri_N.astype(str), t=t_N, prompt_id=p_N, g=g_N,
                               T1=t_N.max(), first=first_N, v=(data.tt_N // 256 % 5) / 5))
    # Each point has eight sampled continuation grades.
    points["v_out"] = [list((np.arange(8) < 8 * v).astype(int)) for v in points.v]
    meta = pd.DataFrame(dict(prompt_id=np.repeat(np.arange(3), 3), g=np.tile(np.arange(3), 3),
                             cat=data.meta.cat, y1=[1, 0, 0]*3))
    states = dict(keys=points.trace_id, ts=t_N, off=data.states_ND, akeys_p=meta.prompt_id, akeys_g=meta.g,
                  aoff=data.states_ND[data.tt_N == data.tt_N.max()])
    ck = {"readout": torch.tensor(read["params"])}
    both = dict(states, on=states["off"], aon=states["aoff"])
    expected = span.evaluate._values(points, meta, both, dict(read, comparator=read["params"]), ck, "old")["off"]
    return points, meta, states, expected


@pytest.mark.parametrize("target,form,checks", [("answer", "low-rank", 1), ("endpoint", "low-rank", 1),
                                                ("endpoint", "endpoint-residual", 1), ("answer", "endpoint-residual", 4)])
def test_fit_and_score_irregular_spans(monkeypatch, target, form, checks):
    data = toy_pool()
    read = dict(params=np.array([1, .5, 1, -.5, -2]), unm_grade=.3,
                xmu=data.xmu_D, xsd=data.xsd_D, amu=data.amu_D, asd=data.asd_D)
    recipe = replace(span.Recipe(), epochs=2, batch=16, rank=3, target=target, form=form, first_epoch_checks=checks)
    heads, report = span.train_heads(data, read["params"], recipe, "cpu")
    rng_state = torch.get_rng_state()
    checkpoints = {}
    recorded, recorded_report = span.train_heads(data, read["params"], recipe, "cpu", checkpoints)
    assert recorded_report == report
    assert torch.equal(torch.get_rng_state(), rng_state)
    for name, head in heads.items():
        for key, value in head.state_dict().items():
            assert torch.equal(value, recorded[name].state_dict()[key])
    history = report["fits"]["span change"]["epochs"]
    labels = [f"real head at stopping check: epoch {row['epoch']:g}, updates {row['updates']}" for row in history]
    assert list(checkpoints) == labels
    selected = report["fits"]["span change"]["selected_epoch"]
    selected_label = labels[next(i for i, row in enumerate(history) if row["epoch"] == selected)]
    for key, value in heads["span change"].state_dict().items():
        assert torch.equal(value, checkpoints[selected_label].state_dict()[key])
    for split in ("train", "stop", "val"):
        assert report["coverage"][split]["problems"] == 1
    losses = report["val_cross_entropy"]
    counts = [report["coverage"]["val " + side]["spans"] for side in ("donor before", "donor after")]
    assert sum(counts) == report["coverage"]["val"]["spans"] and min(counts) > 0
    for name, pooled in losses["with exchange"].items():
        split_loss = [losses[side][name] for side in ("donor before", "donor after")]
        np.testing.assert_allclose(np.average(split_loss, weights=counts), pooled, rtol=1e-6)

    points, meta, states, expected = irregular_yardstick(data, read)
    monkeypatch.setattr(span, "score_points", lambda which: (points, meta))
    monkeypatch.setattr(span, "open_read", lambda source, readout: (states, "off", readout["params"], None))
    monkeypatch.setattr(span, "saved_values", lambda *args: expected)
    old_credit = span.score_old(heads, read, recipe.seed)
    credit = span.score_old({**heads, **checkpoints}, read, recipe.seed)
    individual = {label: span.score_old({**heads, "span change": head}, read, recipe.seed)
                  for label, head in checkpoints.items()}
    assert torch.equal(torch.get_rng_state(), rng_state)
    for group, original_cells in old_credit.items():
        for cell, original in original_cells.items():
            enriched = credit[group][cell]
            for key, value in original.items():
                if isinstance(value, dict):
                    assert {k: enriched[key][k] for k in value} == value
                else:
                    assert enriched[key] == value
            for label in labels:
                assert enriched["within-try rank"][label] == individual[label][group][cell]["within-try rank"]["span change"]
    cells = credit["spans of every fourth point"]
    result = cells["all spans | with exchange"]
    assert cells["all spans | full"]["spans"] == 9 * 8
    assert result["spans"] == 3 * 6 + 6 * 8 and result["problems"] == 3
    assert result["within-try rank"]["earlier only"]["rank"] == 0.
    assert result["within-try rank"]["exchanged span"]["spans"] == result["spans"]
    before, after = [cells["all spans | donor " + side] for side in ("before", "after")]
    assert before["spans"] + after["spans"] == result["spans"]
    assert before["share_of_donors_after_the_span"] == 0 and after["share_of_donors_after_the_span"] == 1


def test_endpoint_target_and_donor_use_their_own_endpoints():
    data = toy_pool()
    q_Q = [1, .5, 1, -.5, -2]
    recipe = replace(span.Recipe(), target="endpoint")
    examples, subsets, _ = span.make_examples(data, q_Q, recipe, "cpu")
    frozen = {}
    for problem in data.problems.values():
        for _, rows_N, _, _, logits_NC, _ in span.training_tries(data, problem, q_Q):
            frozen.update(zip(rows_N, logits_NC))

    ix_S = subsets["val"]
    head = span.ChangeHead(5, recipe.rank, "endpoint-residual")
    real_SC = examples.logits(head, ix_S, False)
    swap_SC = examples.logits(head, ix_S, True)
    for i, (_, a, b, u, v) in enumerate(examples.rows_S5[ix_S].tolist()):
        slots = len(frozen[b])
        p_C = torch.tensor(frozen[b], dtype=torch.float32).softmax(0)
        torch.testing.assert_close(real_SC[i, :slots], torch.tensor(frozen[b]).float())
        torch.testing.assert_close(swap_SC[i, :slots], torch.tensor(frozen[a] + frozen[v] - frozen[u]).float())
        torch.testing.assert_close(examples.target[ix_S[i], :slots], p_C)
        assert examples.target[ix_S[i], slots:].eq(0).all()

    # Both fits use the original endpoint as their target. Padded answer categories carry zero target probability.
    for exchange, logits_SC in ((False, real_SC), (True, swap_SC)):
        p_SC = examples.target[ix_S]
        valid = p_SC > 0
        expected = -(p_SC[valid] * logits_SC.log_softmax(1)[valid]).sum() / len(ix_S)
        torch.testing.assert_close(examples.loss(head, ix_S, exchange), expected)


def test_quarter_checks_preserve_updates_and_allow_an_interior_checkpoint():
    recipe = replace(span.Recipe(), batch=3, epochs=2, first_epoch_checks=4)
    train = torch.arange(31)
    torch.manual_seed(recipe.seed)
    fine = list(span.stopping_grid(train, recipe))
    torch.manual_seed(recipe.seed)
    coarse = list(span.stopping_grid(train, replace(recipe, first_epoch_checks=1)))
    assert [updates for _, updates, _ in fine] == [3, 6, 9, 11, 22]
    assert [epoch for epoch, _, _ in fine] == [3 / 11, 6 / 11, 9 / 11, 1, 2]
    for i, (_, _, expected) in enumerate(coarse):
        pieces = [order for epoch, _, order in fine if i < epoch <= i + 1]
        assert torch.equal(torch.cat(pieces), expected)


@pytest.mark.parametrize("form", ["low-rank", "endpoint-residual"])
def test_credit_uses_the_real_anchor_and_only_the_supplied_span(form):
    head = span.ChangeHead(2, 2, form)
    with torch.no_grad():
        head.change.weight.copy_(torch.eye(2))
        head.answer.weight.copy_(torch.eye(2))
    bank = span.Bank(np.array([[2, 0], [0, 4], [0, 2]], "f"), np.array([1, 3, 3]))
    logits = torch.tensor([[0., .4, -.1], [1., 0., -.1], [.2, .3, -.1]], dtype=torch.float64)
    grade_C = torch.tensor([1., .5, .2], dtype=torch.float64)
    saved = np.array([.31, .5, .38])
    forecasts = {0: bank}, {0: grade_C}, logits, saved
    delta_SD = np.array([[2., -1.]], "f")
    earlier = np.average(grade_C.numpy(), weights=np.exp(logits[0].numpy()))
    learned = np.array([4., -3., 0.]) / np.sqrt(2)
    for start in (0, 1):
        actual = span.score_spans(head, delta_SD, [0], np.array([[start, 2]]), forecasts, 0, start != 0)
        frozen_change = (logits[2] - logits[start]).numpy() if form == "endpoint-residual" else 0.
        weights = np.exp(logits[0].numpy() + frozen_change + learned)
        learned_value = np.average(grade_C.numpy(), weights=weights)
        expected = learned_value - earlier
        if form == "endpoint-residual" and start == 0:
            later = np.average(grade_C.numpy(), weights=np.exp(logits[2].numpy()))
            expected = (saved[2] - saved[0]) + (learned_value - later)
        np.testing.assert_allclose(actual, expected, atol=1e-7)


def test_tied_epoch_zero_credit_on_common_donors(monkeypatch):
    data = toy_pool()
    read = dict(params=np.array([1e-8, 0, 0, 0, 0]), unm_grade=.3,
                xmu=data.xmu_D, xsd=data.xsd_D, amu=data.amu_D, asd=data.asd_D)
    points, meta, states, values = irregular_yardstick(data, read, missing_peer=True)
    saved = values.round(7)  # Rounding ties the saved value changes within each try while endpoint logits still vary.
    monkeypatch.setattr(span, "score_points", lambda which: (points, meta))
    monkeypatch.setattr(span, "open_read", lambda *args: (states, None, None, None))
    monkeypatch.setattr(span, "saved_values", lambda spec, *_: saved if spec.endswith(":off") else values)

    cells = {}
    for form in ("low-rank", "endpoint-residual"):
        torch.manual_seed(17)
        head = span.ChangeHead(5, 3, form)
        with torch.no_grad():
            head.change.weight.copy_(head.answer.weight)
        heads = {"span change": head, "exchanged span": head}
        cells[form] = span.score_old(heads, read, 17)["spans of every fourth point"]

    eligible = "all spans | with exchange"
    common = eligible + ", frozen endpoints available"
    residual = cells["endpoint-residual"]
    assert residual[eligible]["cross_form_cell"] == common
    assert residual[common]["original_eligible_spans"] == cells["low-rank"][eligible]["spans"] == 66
    assert residual[common]["spans"] == cells["low-rank"][common]["spans"] == 65
    ranks = residual[common]["within-try rank"]
    assert ranks["span change (epoch 0)"] == ranks["frozen reader"]
    assert ranks["frozen reader"]["rank"] == 0. and ranks["span change"]["rank"] != 0.


def geometry_fixture(target="endpoint"):
    data = toy_pool()
    # The batch includes repeated answers, an unseen category and rows with padded answer categories.
    read = dict(params=np.array([1.25, .3, .75, -.2, -1.8, .125]), unm_grade=.3,
                xmu=data.xmu_D, xsd=data.xsd_D, amu=data.amu_D, asd=data.asd_D)
    recipe = replace(span.Recipe(), form=span.GEOMETRY, target=target, epochs=2, batch=8,
                     first_epoch_checks=4, lr=.03)
    return data, read, recipe


def synthetic_rescore(params, stationary=False):
    data, read, _ = geometry_fixture()
    points, meta, states, _ = irregular_yardstick(data, read)
    if stationary:
        # Every response repeats its first cue state, so only token position changes within a response.
        states["off"] = data.states_ND[data.tri_N * 12]
    forecasts, geometry = span.GeometryForecasts.prepare(points, meta, states, read, None, None, None, span.FitBank)
    head = span.GeometryHead(5, len(params))
    with torch.no_grad():
        head.q_Q.copy_(torch.tensor(params))
        head.scale_D[0] = 2.
    a, b = span.evaluate.spans(points)
    return span.rescore_pair(head, geometry, forecasts, a, b)


def test_carried_geometry_preserves_position_times_cosine_on_stationary_spans():
    real, carried = synthetic_rescore([0., 1., 0., 0., 0.], stationary=True)
    assert np.any(np.abs(real) > 1e-6)
    np.testing.assert_array_equal(carried, real)


def test_carried_geometry_removes_geometry_only_credit():
    real, carried = synthetic_rescore([1., 0., 0., 0., 0.])
    assert np.ptp(real) > 0.1
    np.testing.assert_array_equal(carried, np.zeros_like(real))


@pytest.mark.parametrize("rule", ["saved", "strict"])
def test_exact_teacher_carried_credit_keeps_identical_spans_tied(rule):
    data, read, _ = geometry_fixture()
    read["params"] *= .5
    data.states_ND = np.tile(data.states_ND[:36], (3, 1))
    for start in (0, 12, 24):
        data.states_ND[start + 4] = data.states_ND[start]
    points, meta, states, saved = irregular_yardstick(data, read)
    mask = points.t.values < points["first"].values if rule == "strict" else None
    forecasts, geometry = span.GeometryForecasts.prepare(
        points, meta, states, read, mask, saved if rule == "saved" else None, None, span.FitBank)
    head = span.GeometryHead(5, len(read["params"]))
    with torch.no_grad():
        head.q_Q.copy_(torch.from_numpy(read["params"]))

    a, b = np.array([0, 36, 72]), np.array([4, 40, 76])
    real, carried = span.rescore_pair(head, geometry, forecasts, a, b)
    assert np.ptp(real) > 0
    np.testing.assert_array_equal(carried, np.repeat(carried[0], 3))
    ranks = span.per_problem(carried, np.array([1., 0., 0.]), np.zeros(3, dtype=int))
    assert ranks == {0: (0., 3)}


def test_carried_teacher_credit_ignores_padded_answers_with_rounded_starts():
    data, read, _ = geometry_fixture()
    data.meta.loc[:2, "cat"] = 2
    points, meta, states, saved = irregular_yardstick(data, read)
    saved = saved.round(7)
    head = span.GeometryHead(5, len(read["params"]))
    with torch.no_grad():
        head.q_Q.copy_(torch.from_numpy(read["params"]))

    credits = []
    for count in (len(points), 36):
        forecasts, geometry = span.GeometryForecasts.prepare(
            points.iloc[:count], meta, states, read, None, saved[:count], None, span.FitBank)
        _, carried = span.rescore_pair(head, geometry, forecasts, np.array([0]), np.array([4]))
        credits.append(carried)
    np.testing.assert_array_equal(*credits)


@pytest.mark.parametrize("n_coefficients", [5, 6])
def test_geometry_zero_teacher_and_fixed_base_exchange(n_coefficients):
    data, read, recipe = geometry_fixture()
    q = torch.from_numpy(read["params"][:n_coefficients])
    examples, subsets, _ = span.make_examples(data, q.numpy(), recipe, "cpu")
    head = span.GeometryHead(5, len(q))
    ix = subsets["val"]
    _, a, b, u, v = examples.rows_S5[ix].T
    frozen = examples.frozen_NC
    assert torch.equal(examples.logits(head, ix, False), frozen[a])
    assert torch.equal(examples.logits(head, ix, True), frozen[a])
    with torch.no_grad():
        head.q_Q.copy_(q)
    assert torch.equal(examples.geometry.logits(head, b)[frozen[b].isfinite()], frozen[b][frozen[b].isfinite()])
    assert torch.equal(examples.logits(head, ix, False), frozen[b])
    assert torch.equal(examples.logits(head, ix, span.FIXED), frozen[b])
    assert span.endpoint_recovery(examples, head, ix, 8)["fraction_squared_error_removed"] == 1.

    with torch.no_grad():
        head.scale_D.copy_(torch.tensor([2., .6, 1.4, .5, 3.]))
        head.q_Q.mul_(.7)
    # Center the query on other responses at its position, then scale features before computing similarities.
    expected = {}
    scale = head.scale_D.detach().double().numpy()
    for group in data.problems[2].groups.values():
        for row in group.rows_N:
            owner = data.tri_N[row]
            other = data.problems[2].try_rows_J != owner
            peers = group.rows_N[data.tri_N[group.rows_N] != owner]
            cue = data.states_ND[row] - data.states_ND[peers].mean(0)
            refs = data.states_ND[data.problems[2].reference_rows_J[other]]
            cats = data.meta.cat.values[data.problems[2].try_rows_J[other]]
            bank = span.Bank(refs.astype(float) * scale, cats)
            expected[row] = bank.forecast((cue * scale)[None], [data.tt_N[row]], q.numpy() * .7)[0]
    real = examples.logits(head, ix, False)
    swapped = examples.logits(head, ix, True)
    fixed = examples.logits(head, ix, span.FIXED)
    for i, (start, end, left, right) in enumerate(zip(a.tolist(), b.tolist(), u.tolist(), v.tolist())):
        slots = len(expected[start])
        donor = expected[right] - expected[left]
        f = frozen[:, :slots].numpy()
        np.testing.assert_allclose(real[i, :slots].detach(), f[start] + expected[end] - expected[start], atol=3e-7)
        np.testing.assert_allclose(swapped[i, :slots].detach(), f[start] + donor, atol=3e-7)
        np.testing.assert_allclose(fixed[i, :slots].detach(), f[end] + donor - (f[right] - f[left]), atol=3e-7)


def test_geometry_excludes_own_reference_and_uses_answer_only_as_label():
    data, read, recipe = geometry_fixture("answer")
    head = span.GeometryHead(5, 6)
    with torch.no_grad():
        head.scale_D[0] = 2.
        head.q_Q.copy_(torch.from_numpy(read["params"]))

    def forecasts():
        ex, _, _ = span.make_examples(data, read["params"], recipe, "cpu")
        ix = torch.where(torch.as_tensor(data.tri_N)[ex.rows_S5[:, 1]] == 0)[0]
        ix = ix[ex.rows_S5[ix, 3] >= 0]
        return ex.target[ix], [ex.logits(head, ix, mode) for mode in (False, True, span.FIXED)]

    labels, previous = forecasts()
    data.states_ND[data.problems[0].reference_rows_J[0]] += 40
    data.meta.loc[0, "cat"] = 11
    data.meta["y1"] = 1
    changed, current = forecasts()
    assert (labels != changed).all()
    for before, after in zip(previous, current):
        assert torch.equal(before, after)


def test_teacher_identity_matches_frozen_reader_with_repeated_categories(monkeypatch):
    rng = np.random.default_rng(83)
    cats = np.array([3, 1, 3, 1, 2, 3, 1])
    bank = span.Bank(rng.normal(size=(len(cats), 19)).astype("f"), cats)
    x = rng.normal(size=(4, 19)).astype("f")
    t = np.array([256, 919, 1359, 2048])
    q = np.array([1.25, .3, .75, -.2, -1.8, .125])
    reference, reader_scores = [], []
    numpy_logits = span.Readout.numpy_logits

    def capture(q, scores, counts, u, unseen=None):
        reader_scores.append(scores)
        logits = numpy_logits(q, scores, counts, u, unseen)
        reference.append(logits)
        return logits

    with monkeypatch.context() as m:
        m.setattr(span.Readout, "numpy_logits", staticmethod(capture))
        for cue, position in zip(x, t):
            span.evaluate._value(bank.centered_AD, cue, cats, np.arange(len(cats)) % 2, position, q, .3)

    scores = bank.scores(x)
    np.testing.assert_array_equal(scores, np.stack(reader_scores), strict=True)
    np.testing.assert_array_equal(bank.forecast(x, t, q), np.stack(reference), strict=True)
    rows = np.arange(len(t))
    group = (rows, x, t, bank, scores)
    teacher = span.GeometryHead(x.shape[1], len(q))
    with torch.no_grad():
        teacher.q_Q.copy_(torch.from_numpy(q))
    learned = span.GeometryPoints([group], len(t), "cpu").logits(teacher, rows)
    assert torch.equal(learned, torch.from_numpy(np.stack(reference)))
    assert span.reader_identity([group], q) == dict(endpoints=len(t), max_absolute_logit_error=0.)


def test_recovery_uses_unrounded_ranks():
    measured = np.arange(65)
    predicted = (measured + 13) % 65
    predicted[[0, 3, 1, 31]] = predicted[[3, 0, 31, 1]]
    zero = np.zeros_like(measured)
    reads = {"frozen reader": (predicted, measured), "span change": (predicted, measured),
             "earlier only": (zero, measured)}
    recovery = span._geometry_recovery(reads, zero, zero)
    assert 0 < recovery["frozen_gain"] < .00005
    assert recovery["heads"]["span change"]["fraction"] == 1.


@pytest.mark.parametrize("n_coefficients", [5, 6])
def test_position_only_learns_from_counts_and_position(n_coefficients):
    data, read, recipe = geometry_fixture("answer")
    checkpoints = {}
    heads, _ = span.train_heads(data, read["params"][:n_coefficients], replace(recipe, geometry=span.POSITION),
                                "cpu", checkpoints)
    head = list(checkpoints.values())[-1]
    for fitted in [*heads.values(), *checkpoints.values()]:
        assert fitted.scale_D.eq(1).all()
        assert fitted.q_Q[:2].eq(0).all()
    assert head.q_Q[3] != 0
    u = torch.tensor([.3, 2.], dtype=torch.float64)
    counts = torch.tensor([[np.log(2), 0., 0.]]).expand(2, -1)
    unavailable = torch.full((2,), torch.nan)
    actual = head(unavailable, unavailable, unavailable, unavailable, counts, torch.tensor([2, 2]), u)
    q = head.q_Q
    assert torch.equal(actual[:, 0], (q[2] + q[3] * u) * counts[:, 0])
    assert actual[:, 1].eq(0).all()
    assert torch.equal(actual[:, 2], q[4].expand_as(u) if len(q) == 5 else q[4] + q[5] * u)


@pytest.mark.parametrize("target", ["endpoint", "answer"])
def test_geometry_training_and_development_credit(monkeypatch, target):
    data, read, recipe = geometry_fixture(target)
    checkpoints = {}
    heads, report = span.train_heads(data, read["params"], recipe, "cpu", checkpoints)
    if target == "endpoint":
        recovery = report["held-out endpoint change recovery"]["with exchange"]
        assert 0 < recovery["fraction_squared_error_removed"] <= 1
    assert set(report["val_cross_entropy"]["with exchange"]) == {"earlier only", "span change",
                                                                "exchanged span", span.FIXED}
    assert any(not head.scale_D.eq(1).all() for head in checkpoints.values())
    points, meta, states, expected = irregular_yardstick(data, read, missing_peer=True)
    monkeypatch.setattr(span, "score_points", lambda _: (points, meta))
    monkeypatch.setattr(span, "open_read", lambda *args: (states, None, None, None))
    saved = expected.round(7)
    monkeypatch.setattr(span, "saved_values", lambda *args: saved)
    teacher = span.GeometryHead(5, 6)
    with torch.no_grad():
        teacher.q_Q.copy_(torch.from_numpy(read["params"]))
    peers = {}
    teachers = {**heads, **checkpoints, "teacher setting": teacher}
    reports = span.score_old(teachers, read, recipe.seed, peers, endpoint=target == "endpoint")
    label = "spans of every fourth point"
    cell = "all spans | with exchange"
    result = reports[label][cell]
    assert reports[label]["all spans | full"]["spans"] > result["spans"]
    assert result["original_eligible_spans"] > result["spans"]
    ranks = result["within-try rank"]
    assert ranks["teacher setting"] == ranks["frozen reader"]
    assert set(checkpoints) <= ranks.keys()
    assert ranks[next(iter(checkpoints))] == ranks["earlier only"]
    for arm, name in (("real", "span change"), ("exchanged", "exchanged span")):
        fit = report["fits"][name]
        labels = [f"{arm} head at stopping check: epoch {r['epoch']:g}, updates {r['updates']}" for r in fit["epochs"]]
        assert all(label in ranks for label in labels)
        selected = next(label for label, row in zip(labels, fit["epochs"]) if row["epoch"] == fit["selected_epoch"])
        assert ranks[selected] == ranks[name]
    assert ranks[span.FIXED]["spans"] == ranks["span change"]["spans"]
    assert ranks["span change minus exchanged span"]["mean"] == -ranks["exchanged span minus span change"]["mean"]
    for sample in (cell, "all spans | full", "all spans | donor before", "all spans | donor after"):
        saved_cell, strict_cell = [peers[label][rule + " common spans"][sample] for rule in ("saved", "strict")]
        assert saved_cell["spans"] == strict_cell["spans"]
        assert saved_cell["within-try rank"]["reference: continuation halves"] == (
            strict_cell["within-try rank"]["reference: continuation halves"])
    strict = peers[label]["strict"][cell]
    assert result["original_eligible_spans"] == 66
    assert strict["spans"] <= strict["original_eligible_spans"] == 30


def test_table_pairs_archived_full_and_position_only_on_common_spans(monkeypatch, capsys):
    data, read, recipe = geometry_fixture("answer")
    points, meta, states, frozen = irregular_yardstick(data, read, missing_peer=True)
    monkeypatch.setattr(span, "score_points", lambda _: (points, meta))
    monkeypatch.setattr(span, "open_read", lambda *args: (states, None, None, None))
    monkeypatch.setattr(span, "saved_values", lambda *args: frozen)
    heads, _ = span.train_heads(data, read["params"], recipe, "cpu")
    paths = [Path("/synthetic/full/report.json"), Path("/synthetic/position/report.json")]
    full_peers = {}
    archive = dict(recipe=span.asdict(recipe), old_credit=span.score_old(heads, read, recipe.seed, full_peers),
                   old_credit_peer_rules=full_peers)
    del archive["recipe"]["geometry"]  # A report without a geometry setting uses the full head.
    reports = {paths[0]: archive}
    monkeypatch.setattr(Path, "read_text", lambda self: json.dumps(reports[self]))
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: {k: v.state_dict() for k, v in heads.items()})

    control = replace(recipe, geometry=span.POSITION)
    matched = span.matched_heads(paths[0], control)
    position, _ = span.train_heads(data, read["params"], control, "cpu")
    peers = {}
    cells = span.score_old({**position, **matched}, read, control.seed, peers)
    reports[paths[1]] = dict(recipe=span.asdict(control), old_credit=cells, old_credit_peer_rules=peers,
                             full_report=str(paths[0]))
    reports[paths[1]]["geometry parameters"] = {span.FULL: span.geometry_summary(heads["span change"])}
    group, cell = "spans of every fourth point", "all spans | with exchange"
    block = cells[group][cell]["within-try rank"]
    delta = block["full head minus position-only head"]
    assert delta["shared problems"] == block["position-only head"]["problems"] > 0
    assert block["full head"]["spans"] == block["position-only head"]["spans"]
    archived = archive["old_credit"][group][cell]["within-try rank"]
    assert block["full head minus full head exchange"] == archived["span change minus exchanged span"]
    assert block["full head minus frozen reader"] == archived["span change minus frozen reader"]
    for rule in ("saved", "strict", "strict common spans"):
        capsys.readouterr()
        span.print_tables(paths[:1], paths[1:], rule, "within-try rank")
        output = capsys.readouterr().out
        assert f"{group} | all spans | {rule} peers" in output
        assert "| eligible spans |" in output and "| full minus exchange |" in output
        if rule == "saved":
            assert f"| full minus position-only | {delta['mean']:.4f} |" in output
