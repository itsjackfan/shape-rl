"""Readings of the self-verification cue probe (branch ssl-diag, exploratory DIAGNOSTIC; registered in STATE.md
2026-11-11 before the probe ran). Reads OUT/cue_*.pt (cue_probe.py) and the Monte Carlo values of cf-data/full.

Per try: the cue score s at its 16 states (log P(Yes) - log P(No)), the sampled value from continuations 0-3 (half A),
4-7 (half B), class weights as in the bench (the selected tries stand for all 8). Segments: the 15 between measured
states; a segment is "before 75%" if its start is.
  R0 cue form: mean and 5th percentile of P(Yes) + P(No).
  R1 level: within-problem AUROC of the score, solved against failed tries, with each try's score averaged over its
     states in each relative-position bin (0-25-50-75-100%); 2,000 problem bootstraps.
  R2 (primary, scale-free) increments: the noise-corrected correlation of the score's increments with the value's,
     rho = sum w ds dA / (sum w ds^2 * sum w dA dB)^0.5, before 75% and by bin; swap null = the increments of another
     try of the same problem at the same segment index (the same bootstrap draws).
  R3 error localization, failed tries: the chance that the largest score drop and the largest value drop (half A, and
     half B, averaged) fall on the same segment, ties broken at random; against the swap null and 1/15.
Kill (registered): the rho interval before 75% includes 0 or overlaps the swap null's interval -> the model's own
judgment does not see where the value moves; stop adding devices in this setting.
Usage: python cue_analysis.py D OUT   (writes OUT/cue_analysis.json)
Shapes: N = tries, S = 16 states, K = 15 segments, P = problems.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rng = np.random.default_rng(0)
cue = {}
for f in sorted(OUT.glob("cue_[0-9].pt")):
    cue.update(torch.load(f, weights_only=False))
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
rec = {k: [] for k in ("p", "w", "y", "rel", "s", "m", "vA", "vB")}
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        st = d[d.trace_id == r.trace_id].sort_values("t")
        c = cue[r.trace_id]
        assert (c["t"] == st.t.values).all(), r.trace_id
        V = np.stack(st.v_out.map(lambda x: np.asarray(x) == 1).values).astype(float)  # [S, 8]
        y = float(r.reward == 1)
        for k, v in (("p", p_i), ("w", (y8 == y).sum() / n_sel[int(y)]), ("y", y), ("rel", st.t.values / r.trace_len),
                     ("s", c["score"]), ("m", c["mass"]), ("vA", V[:, :4].mean(1)), ("vB", V[:, 4:].mean(1))):
            rec[k].append(v)
P, W, Y, REL, S, M, VA, VB = (np.array(rec[k]) for k in ("p", "w", "y", "rel", "s", "m", "vA", "vB"))
N, nP = len(P), P.max() + 1
assert N == len(cue), (N, len(cue))
partner = np.empty(N, int)  # swap null: another try of the same problem (the selected tries; a lone one keeps itself)
for p in range(nP):
    ks = np.flatnonzero(P == p)
    for i in ks:
        others = ks[ks != i]
        partner[i] = rng.choice(others) if len(others) else i
dS, dA, dB = (np.diff(x, axis=1) for x in (S, VA, VB))  # [N, K]
bins = np.minimum(np.searchsorted([0, 0.25, 0.5, 0.75, 1.0], REL[:, :-1], side="right") - 1, 3)  # bin of each segment's start
boots = np.stack([np.bincount(rng.integers(nP, size=nP), minlength=nP) for _ in range(2000)]).astype(float)
ci = lambda x: [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def rho(ds, mask, wt):
    ww = wt[:, None] * mask
    den = (ww * ds ** 2).sum() * (ww * dA * dB).sum()
    return (ww * ds * dA).sum() / np.sqrt(den) if den > 0 else np.nan


res = {"tries": int(N), "R0_mass": {"mean": float(M.mean()), "p05": float(np.percentile(M, 5))}}
print(f"[cue] {N} tries; P(Yes) + P(No): mean {M.mean():.3f}, 5th percentile {np.percentile(M, 5):.3f}; score mean {S.mean():.2f}, sd {S.std():.2f}", flush=True)

# R1: within-problem AUROC of the bin-averaged score, solved against failed
res["R1_level_auroc"] = {}
for b, name in enumerate(("0-25", "25-50", "50-75", "75-100")):
    inb = np.searchsorted([0, 0.25, 0.5, 0.75, 1.0], REL, side="right") - 1 == b
    sb = np.where(inb.any(1), (S * inb).sum(1) / np.maximum(inb.sum(1), 1), np.nan)
    cnt = np.zeros((nP, 2))
    for p in range(nP):
        ks = np.flatnonzero((P == p) & ~np.isnan(sb))
        a, c = sb[ks][Y[ks] == 1], sb[ks][Y[ks] == 0]
        if len(a) and len(c):
            d = a[:, None] - c[None, :]
            cnt[p] = ((d > 0).sum() + 0.5 * (d == 0).sum(), d.size)
    est, bt = cnt[:, 0].sum() / cnt[:, 1].sum(), (boots @ cnt[:, 0]) / (boots @ cnt[:, 1])
    res["R1_level_auroc"][name] = {"auroc": float(est), "ci95": ci(bt)}
    print(f"[cue] R1 level AUROC {name}%: {est:.3f} {np.round(ci(bt), 3).tolist()}", flush=True)

# R2: noise-corrected correlation of increments, before 75% and by bin, against the swap null
res["R2_increment_rho"] = {}
for name, mask in [("pre75", bins < 3)] + [(n, bins == b) for b, n in enumerate(("0-25", "25-50", "50-75", "75-100"))]:
    e = {}
    for lab, ds in (("main", dS), ("swap_null", dS[partner])):
        wb = W[None, :] * boots[:, P]
        e[lab] = {"rho": float(rho(ds, mask, W)), "ci95": ci([rho(ds, mask, x) for x in wb])}
    res["R2_increment_rho"][name] = e
    print(f"[cue] R2 increment rho {name:>6}: {e['main']['rho']:+.3f} {np.round(e['main']['ci95'], 3).tolist()}; "
          f"swap null {e['swap_null']['rho']:+.3f} {np.round(e['swap_null']['ci95'], 3).tolist()}", flush=True)


# R3: error localization on failed tries
def same_drop(x, y_):
    mx, my = -x == (-x).max(1, keepdims=True), -y_ == (-y_).max(1, keepdims=True)
    return (mx & my).sum(1) / (mx.sum(1) * my.sum(1))


f = Y == 0
loc = 0.5 * (same_drop(dS, dA) + same_drop(dS, dB))
loc0 = 0.5 * (same_drop(dS[partner], dA) + same_drop(dS[partner], dB))
fp = np.unique(P[f])
bt = []
for _ in range(2000):
    wts = np.bincount(rng.choice(fp, size=len(fp)), minlength=nP)[P[f]]
    bt.append(((wts * loc[f]).sum() / wts.sum(), (wts * (loc - loc0)[f]).sum() / wts.sum()))
bt = np.array(bt)
res["R3_localization_failed"] = {"same_segment": float(loc[f].mean()), "ci95": ci(bt[:, 0]), "swap_null": float(loc0[f].mean()),
                                 "difference": float((loc - loc0)[f].mean()), "difference_ci95": ci(bt[:, 1]), "chance": 1 / 15}
print(f"[cue] R3 failed tries, largest score drop on the largest value drop: {loc[f].mean():.3f} {np.round(ci(bt[:, 0]), 3).tolist()}; "
      f"swap null {loc0[f].mean():.3f}; chance {1 / 15:.3f}; difference {(loc - loc0)[f].mean():+.3f} {np.round(ci(bt[:, 1]), 3).tolist()}", flush=True)
pre = res["R2_increment_rho"]["pre75"]
res["reading"] = "NULL" if (pre["main"]["ci95"][0] <= 0 or pre["main"]["ci95"][0] <= pre["swap_null"]["ci95"][1]) else "SIGNAL"
print(f"[cue] registered reading: {res['reading']}", flush=True)
(OUT / "cue_analysis.json").write_text(json.dumps(res, indent=1))
