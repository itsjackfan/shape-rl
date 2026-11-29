"""Test how much of a change in predicted success probability comes from token position, response state or peer states.
Peers are the other sampled responses to the same problem.

N points, A answer references, D hidden features, S spans, Q readout coefficients.
"""
from io import BytesIO

import numpy as np
import pandas as pd
import pytest
import torch

from credit_studies.span_change.carried_geometry_split import BOUNDS, COUNTS, HALVES, INDEX, PARTS, POOLED, POSITION, STATES, STAT, SUPPORT
from credit_studies.span_change.carried_geometry_split import check_archive, endpoint_changes, point_readers, reader_table, save_spans, saved_command
from credit import evaluate
from credit_studies.yardstick import LEVELS, cell_report


def extraction(stationary=False, problems=1):
    rng = np.random.default_rng(18)
    try_A, prob_A = np.tile(np.arange(4), problems), np.repeat(np.arange(problems), 4)
    owner_N = np.repeat(np.arange(len(try_A)), 9)
    t_N = np.tile(np.arange(9) * 256, len(try_A))
    keys_N = np.array([f"try-{i}" for i in owner_N])
    points = pd.DataFrame(dict(prompt_id=prob_A[owner_N], trace_id=keys_N, g=try_A[owner_N], t=t_N))
    meta = pd.DataFrame(dict(prompt_id=prob_A, g=try_A, cat=np.tile([1, 1, 2, 3], problems),
                             y1=np.tile([1., 1., 0., 0.], problems)))
    states = dict(keys=keys_N, ts=t_N, akeys_p=prob_A, akeys_g=try_A)
    for mode in ("on", "off"):
        x_ND = rng.normal(size=(len(t_N), 6)).astype("f")
        states[mode] = x_ND[owner_N * 9] if stationary else x_ND
        states["a" + mode] = rng.normal(size=(len(try_A), 6)).astype("f")
    readout = dict(params=np.array([1.7, .4, .7, .3, -.6, .2]), unm_grade=.2,
                   comparator=np.zeros(5), xmu=rng.normal(size=6), amu=rng.normal(size=6),
                   xsd=rng.uniform(.4, 2., size=6), asd=rng.uniform(.4, 2., size=6))
    return points, meta, states, readout


def split(inputs, mode, q_Q, handle=None, peer_ok_N=None):
    points = inputs[0]
    if peer_ok_N is None:
        peer_ok_N = np.ones(len(points), bool)
    readers = point_readers(*inputs[:3], mode, inputs[3], q_Q, handle, peer_ok_N)
    return endpoint_changes(readers, points.t.to_numpy(), *evaluate.spans(points))


def test_stationary_states_leave_only_position_change():
    inputs = extraction(stationary=True)
    _, changes = split(inputs, "off", inputs[3]["params"])
    assert np.any(changes["real"] != 0)
    np.testing.assert_array_equal(changes[POSITION], changes["real"])
    np.testing.assert_array_equal(changes[STATES], 0.)


@pytest.mark.parametrize("kind", ["off", "plain", "direction", "match", "peer7", "peer8"])
def test_archive_and_crossed_endpoints(kind):
    points, meta, states, readout = inputs = extraction()
    q_Q = torch.tensor([1.4, -.21, .4, .6, -.3])
    handle = None
    if kind.startswith("peer"):
        extra = [.8, -.1] if kind == "peer7" else [.2, .8, -.1]
        q_Q = torch.cat([q_Q, torch.tensor(extra)])
    if kind in ("direction", "match"):
        handle = dict(kind=kind, unseen=[.8, -.1], direction=np.arange(6),
                      point_centre=np.ones(6), reference_centre=-np.ones(6))
    checkpoint = dict(readout=q_Q, handle=handle)
    mode = "off" if kind == "off" else "on"

    # Omitting the last state leaves its position in the score table but makes spans ending there unusable.
    for key in ("keys", "ts", "off", "on"):
        states[key] = states[key][:-1]
    saved = evaluate._values(points, meta, states, readout, checkpoint, "old")[mode]
    coefficients = readout["params"] if mode == "off" else q_Q.numpy()
    own_N, changes = split(inputs, mode, coefficients, handle)
    archive = BytesIO()
    np.savez(archive, keys=points.trace_id, t=points.t, **{mode: saved})
    archive.seek(0)
    with np.load(archive, allow_pickle=True) as z:
        check_archive(points, own_N, z, mode)

    a_S, b_S = evaluate.spans(points)
    np.testing.assert_allclose(changes["real"], saved[b_S] - saved[a_S], rtol=0, atol=1e-12)
    # Swapping all endpoint states leaves positions fixed. Each resulting forecast uses one endpoint's states
    # at the other endpoint's position.
    swapped = states[mode].copy()
    earlier, later = states["ts"] == 0, states["ts"] == 1024
    swapped[earlier], swapped[later] = states[mode][later], states[mode][earlier]
    crossed = evaluate._values(points, meta, {**states, mode: swapped}, readout, checkpoint, "old")[mode]
    selected = points.t.to_numpy()[a_S] == 0
    a, b = a_S[selected], b_S[selected]
    np.testing.assert_allclose(changes[POSITION][selected], crossed[b] - saved[a], rtol=0, atol=1e-12)
    np.testing.assert_allclose(changes[STATES][selected], crossed[a] - saved[a], rtol=0, atol=1e-12)

    # Swapping only response 0 separates the effect of its query from that of the other responses.
    single = states[mode].copy()
    query = states["keys"] == "try-0"
    single[query] = swapped[query]
    crossed = evaluate._values(points, meta, {**states, mode: single}, readout, checkpoint, "old")[mode]
    own = (points.g.to_numpy()[a] == 0)
    np.testing.assert_allclose(changes["query held"][selected][own], crossed[b[own]] - saved[a[own]],
                               rtol=0, atol=1e-12)
    np.testing.assert_allclose(changes["query only"][selected][own], crossed[a[own]] - saved[a[own]],
                               rtol=0, atol=1e-12)


def test_moving_peers_with_stationary_query():
    points, _, states, readout = inputs = extraction()
    query_N = points.g.to_numpy() == 0
    states["off"][query_N] = states["off"][0]
    _, changes = split(inputs, "off", readout["params"])
    start_S, _ = evaluate.spans(points)
    spans = query_N[start_S]
    assert np.any(changes[STATES][spans] != 0)
    np.testing.assert_array_equal(changes["query only"][spans], 0.)
    np.testing.assert_array_equal(changes["query held"][spans], changes["real"][spans])


def test_strict_rule_replaces_exposed_peer_before_nearest_selection():
    points, _, states, readout = inputs = extraction()
    # Response 1 reaches its answer at token 1000. Its state at 920 is eligible for the query at 1024.
    earlier = (points.g == 1) & (points.t == 768)
    points.loc[earlier, "t"] = 920
    states["ts"] = points.t.to_numpy().copy()
    first_N = np.where(points.g == 1, 1000, 4000)
    strict_N = points.t.to_numpy() < first_N
    own_N, _ = split(inputs, "off", readout["params"], peer_ok_N=strict_N)

    kept = {key: (array[strict_N] if key in ("keys", "ts", "on", "off") else array)
            for key, array in states.items()}
    checkpoint = dict(readout=torch.from_numpy(readout["params"]))
    expected = evaluate._values(points, inputs[1], kept, readout, checkpoint, "old")
    query = (points.g == 0) & (points.t == 1024)
    np.testing.assert_array_equal(own_N[query], expected["off"][query])
    assert np.isfinite(own_N[~strict_N]).all()  # The mask restricts peer selection. Masked points can still be queries.


def test_table_pairs_ranks_on_the_reference_population():
    points, meta, states, readout = inputs = extraction(problems=2)
    points["T1"], points["first"] = 2048, 4096
    points["v"] = np.random.default_rng(32).integers(9, size=len(points)) / 8
    q_Q = readout["params"]
    own_N, changes = split(inputs, "off", q_Q)
    archive = dict(keys=points.trace_id.values, t=points.t.values, off=own_N)
    # The reference population excludes positions at token zero even though their states are available.
    finite_N = (points.t != 0).to_numpy()
    population = {"saved": finite_N, "strict": finite_N}
    _, group, a_S, b_S, bins = next(evaluate._span_groups(points, finite_N, "old"))
    far_S = dict(bins)[evaluate.BINS[2]]
    a, b = a_S[far_S], b_S[far_S]
    dy = points.v.values[b] - points.v.values[a]
    reads = {k: (v[far_S], dy) for k, v in changes.items()}
    reads["zero"] = (np.zeros_like(dy), dy)
    probs = np.unique(points.prompt_id)
    yard = cell_report(reads, [POSITION, "zero"], points.prompt_id.values[a],
                       points.trace_id.values[a], probs, evaluate._bootstrap(probs))

    controls = [(rule, group, cell, level, entry, .4, .1, .7, 2, len(a))
                for rule in population for cell in (evaluate.BINS[2], POOLED)
                for level in LEVELS for entry in (COUNTS, HALVES)]
    references = pd.DataFrame(controls, columns=[*INDEX, "entry", STAT, *BOUNDS, *SUPPORT])
    table, spans = reader_table(points, meta, states, "off", readout, q_Q, None, archive, references, population)
    far = spans[(spans.peers == "saved") & (spans.cell == evaluate.BINS[2])]
    np.testing.assert_array_equal(far.grade, (points.g.values[a] < 2).astype(float))
    np.testing.assert_array_equal(far.measured, dy)
    for part in PARTS:
        np.testing.assert_array_equal(far[part], reads[part][0])
    for row in table.to_dict("records"):
        entry, level = row["entry"], row["level"]
        if entry in (COUNTS, HALVES):
            assert row[STAT] == .4
            continue
        expected = yard[level][entry]
        assert row[STAT] == expected.get("rank", expected.get("mean"))
        assert [row[k] for k in BOUNDS] == expected["ci95"]
        assert [row[k] for k in SUPPORT] == [yard[level]["real"][k] for k in ("problems", "spans")]


def test_compare_intersects_all_readers_before_ranking(tmp_path):
    # The copy omits the final span. On the nine shared spans, only the baseline and its copy reverse problem A.
    problem_S = np.repeat(["A", "B"], [3, 7])
    measured_S = np.r_[0:3, 0:6, -100.]
    base = pd.DataFrame({"peers": "saved", "cell": POOLED, "problem": problem_S, "try": problem_S,
                         "start": np.arange(10), "end": np.arange(10) + 1, "measured": measured_S,
                         "grade": 1, **{part: np.arange(10) for part in PARTS}})
    second = base.copy()
    base.loc[base.problem == "A", "query only"] *= -1
    paths = [tmp_path / f"{name}.npz" for name in ("base", "second", "copy")]
    for path, frame in zip(paths, (base, second, base.iloc[-2::-1])):
        save_spans(path, frame, np.array(["A", "B"]))
    output = tmp_path / "ranks.tsv"
    saved_command("compare", [*map(str, paths), "--output", str(output)])
    table = pd.read_csv(output, sep="\t")
    block = table[(table.peers == "saved") & (table.cell == POOLED) & (table.part == "query only")]
    assert set(block.level) == set(LEVELS)
    assert (block[SUPPORT] == [2, 9]).all().all()
    same = block[block.reader.isin(["base", "copy"])]
    np.testing.assert_allclose(same["rank"], .3333)
    assert (same[BOUNDS] == [-1, 1]).all().all()
    assert (same[["minus baseline", "difference 95% low", "difference 95% high"]] == 0).all().all()
    paired = block[block.reader == "second"]
    assert (paired["rank"] == 1).all()
    np.testing.assert_allclose(paired["minus baseline"], .6667)
    assert (paired[["difference 95% low", "difference 95% high"]] == [0, 2]).all().all()


def test_profile_weights_problems_and_normalizes_each_span_width(tmp_path):
    # In the first band, problem A has one span and problem B has three.
    widths = np.array([100, 200, 100, 50, 100, 100, 100, 100, 100, 100])
    ends = np.array([512, 512, 510, 509, 513, 1024, 1025, 2048, 4096, 4097])
    drift = widths / 1000 * np.array([1, 3, 3, 3, -2, -2, -2, -2, -2, -2])
    before = pd.DataFrame({"cell": POOLED, "peers": "saved", "end": ends, "start": ends - widths,
                           "grade": [1] * 4 + [0] * 6, "problem": ["A", "B", "B", "B"] + ["A"] * 6,
                           "try": np.arange(10), "measured": 0., **{part: drift for part in PARTS}})
    after = before.assign(cell="after", **{POSITION: 100.})
    strict = before.assign(peers="strict", **{POSITION: -drift})
    path, output = tmp_path / "reader.npz", tmp_path / "profile.tsv"
    save_spans(path, pd.concat([before, after, strict]), np.array(["A", "B"]))
    saved_command("profile", [str(path), "--output", str(output)])
    table = pd.read_csv(output, sep="\t")
    selected = table[(table.peers == "saved") & (table.part == POSITION)]
    first = selected[selected["end position"] == "0-512"].set_index("statistic")
    assert (first["final answer"] == "right").all()
    assert (first[["problems", "spans"]] == [2, 4]).all().all()
    np.testing.assert_allclose(first.loc["mean change", ["mean", *BOUNDS]].astype(float), [.225, .1, .35])
    rate = "mean per 1,000 tokens"
    np.testing.assert_allclose(first.loc[rate, ["mean", *BOUNDS]].astype(float), [2, 1, 3])
    wrong = selected[(selected["final answer"] == "wrong") & (selected.statistic == rate)]
    assert dict(zip(wrong["end position"], wrong.spans)) == {"513-1,024": 2, "1,025-2,048": 2,
                                                              "2,049-4,096": 1, ">4,096": 1}
    np.testing.assert_allclose(wrong[["mean", *BOUNDS]], -2.)
    opposite = table[(table.peers == "strict") & (table.part == POSITION) & (table.statistic == rate)]
    assert opposite.loc[opposite["final answer"] == "right", "mean"].item() == -2.
