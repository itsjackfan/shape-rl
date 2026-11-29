"""Test how many sampled responses have rankable spans and how many continuation tokens their endpoints cost.
"""
import json
import sys

import numpy as np
import pandas as pd

import early_credit_sizing as sizing


def test_sparse_design_report_names_the_proxy_and_its_answered_support(tmp_path, monkeypatch, capsys):
    rng = np.random.default_rng(19)
    p = np.repeat(np.arange(9), 6)
    t = np.tile(256+np.arange(6)*11, 9)
    y = rng.integers(2, size=(len(t), 8))
    points = pd.DataFrame(dict(prompt_id=p, trace_id=p, g=0, t=t, first=4000, T1=3900, v_out=list(y)))
    tries = pd.DataFrame(dict(prompt_id=np.arange(9), g=0, cat=[0]*8+[-1], length=4300, T1=3900, t_written=4000))
    curve = sizing.binned_cost([2048], [100], [8])
    monkeypatch.setattr(sizing, "score_points", lambda which: (points, tries))
    monkeypatch.setattr(sizing, "saved_values", lambda *args: rng.normal(size=len(t)))
    monkeypatch.setattr(sizing, "cost_curve", lambda points: curve)
    monkeypatch.setattr(sizing, "training_tries", lambda: (tries, 9))
    output = tmp_path / "design.json"
    monkeypatch.setattr(sys, "argv", ["size", str(output), "--splits", "3", "--draws", "3",
                                      "--bootstrap", "32", "--design", "16", "1", "3", "8"])
    sizing.main()
    designs = json.loads(output.read_text())["designs"]
    estimate = next(r for r in designs if r["width"] == 512 and r["contrast"] == "ext_spr_s1 minus ext_spr_s1:off")
    assert estimate["calibration"] == "adjacent; 1 tries x 3 stretches"
    assert estimate["calibration_problems"] == 8
    assert np.isfinite(estimate["observed_scale_half_width"])
    assert estimate["total_tokens"] > estimate["continuation_tokens"]
    assert "latent_scale_mde80" in capsys.readouterr().out
