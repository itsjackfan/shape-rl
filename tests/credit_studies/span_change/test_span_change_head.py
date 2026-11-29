"""Test heads that predict credit, the change in the chance of a correct answer between two positions in a response.
Exchanging the span between those positions with another span tests which state changes affect the prediction.

N points, J sampled responses (tries), S spans, D features, C answer slots, Q readout coefficients."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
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


def geometry_fixture(target="endpoint"):
    data = toy_pool()
    # The batch includes repeated answers, an unseen category and rows with padded answer categories.
    read = dict(params=np.array([1.25, .3, .75, -.2, -1.8, .125]), unm_grade=.3,
                xmu=data.xmu_D, xsd=data.xsd_D, amu=data.amu_D, asd=data.asd_D)
    recipe = replace(span.Recipe(), form=span.GEOMETRY, target=target, epochs=2, batch=8,
                     first_epoch_checks=4, lr=.03)
    return data, read, recipe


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
