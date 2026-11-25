"""Does the hidden state add anything to the answer-category forecast beyond the counts? (The check Kaden approved on
2026-11-16: the trained forecast must beat a guess from the counts alone on problems it did not train on.)
On the checking split (val): no model trained on these problems, but models trained with --fixes had their scale,
count weight and offsets refit on them, so their absolute losses here are slightly flattering (about 0.005 nats,
equally for every model; the honest two-fold number is val_loss_twofold_refit in train_*.json). For every saved state
(LAYER, default 16; every STRIDE tokens, default 64, and at the first answer), the loss -log p(own category) of each trained model (cat_train.py: s* without counts, c* with counts,
k0 the count-only guess, r0 untrained), broken down by: problems whose 8 tries reached one answer or several; relative
position t / T1 in the try (0-25, 25-50, 50-75, 75-100%, and the state at the first answer); and the kind of target
(an answer another try reached, an answer no other try reached, no answer). Flagged tries are left out.
Usage: python cat_forecast_check.py CACHE MODELS OUT_JSON [LAYER] [STRIDE]
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anscat_common import LAYERS
from cat_train import K, build, load

CACHE, MODELS, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
LAYER = int(sys.argv[4]) if len(sys.argv) > 4 else 16
STRIDE = int(sys.argv[5]) if len(sys.argv) > 5 else 64  # 256 for the ordinary arm at the cue points (2026-11-17)
meta, D_rows, mask, target, grade, lcount, unmatched, index, H, Dsc = load(
    CACHE, LAYER, keep_t=lambda t, T1: ((t % STRIDE == 0) | (t == T1)))
fl = pd.read_parquet(CACHE.parent / "flags.parquet")
bad = set(zip(fl.prompt_id, fl.g))
tri = index["try"].values
val = (meta.split.values[tri] == "val") & ~np.array([(p, g) in bad for p, g in zip(meta.prompt_id.values, meta.g.values)])[tri]
rows = np.flatnonzero(val)
ncat = meta.groupby("prompt_id").cat.transform(lambda c: len(set(c)))
several = (ncat.values > 1)[tri[rows]]
rel = index.t.values[rows] / np.maximum(meta.T1.values[tri[rows]], 1)
at_answer = index.t.values[rows] == meta.T1.values[tri[rows]]
kind = np.select([target[tri[rows]] == K, target[tri[rows]] == K + 1], ["unmatched", "no answer"], "reached by another try")
h = torch.tensor(H[rows].astype(np.float32))
lc, mk, tg = torch.tensor(lcount[tri[rows]]), torch.tensor(mask[tri[rows]]), torch.tensor(target[tri[rows]])
Dt = torch.tensor(Dsc.astype(np.float32))
Dt = torch.cat([Dt, torch.zeros(1, Dt.shape[1])])
losses = {}
with torch.no_grad():
    for f in sorted(glob.glob(str(MODELS / "model_*.pt"))):
        ck = torch.load(f, weights_only=False)
        tag = Path(f).stem.split("_", 1)[1]
        net = build(ck, H.shape[1])
        net.load_state_dict(ck["state"])
        net.eval()
        L = []
        for b in range(0, len(rows), 8192):
            sl = slice(b, b + 8192)
            hh = (h[sl] - torch.tensor(ck["mu"])) / torch.tensor(ck["sd"])
            dd = (Dt[torch.tensor(D_rows[tri[rows[sl]]])] - torch.tensor(ck["dmu"])) / torch.tensor(ck["dsd"])
            lg = net.logits(hh, dd, mk[sl], lc[sl])
            L.append(torch.nn.functional.cross_entropy(lg, tg[sl], reduction="none"))
        losses[tag] = torch.cat(L).numpy()
bins = [("0-25%", (rel < 0.25) & ~at_answer), ("25-50%", (rel >= 0.25) & (rel < 0.5) & ~at_answer),
        ("50-75%", (rel >= 0.5) & (rel < 0.75) & ~at_answer), ("75-100%", (rel >= 0.75) & ~at_answer), ("at the first answer", at_answer)]
out = {"states": int(len(rows)), "problems": int(meta.prompt_id.values[tri[rows]].size and len(set(meta.prompt_id.values[tri[rows]])))}
for grp, gm in (("all problems", np.ones(len(rows), bool)), ("one answer among the 8 tries", ~several), ("several answers", several)):
    out[grp] = {}
    for bname, bm in [("all positions", np.ones(len(rows), bool))] + bins:
        m = gm & bm
        if m.sum() == 0:
            continue
        out[grp][bname] = {"n": int(m.sum()), **{tag: round(float(L[m].mean()), 4) for tag, L in losses.items()}}
for kd in ("reached by another try", "unmatched", "no answer"):
    m = several & (kind == kd)
    if m.sum():
        out[f"several answers, target {kd}"] = {"n": int(m.sum()), **{tag: round(float(L[m].mean()), 4) for tag, L in losses.items()}}
OUT.write_text(json.dumps(out, indent=1))
for k, v in out.items():
    if isinstance(v, dict) and "n" not in v:
        for b, x in v.items():
            print(f"{k:<32} {b:<22} n {x['n']:>7}  " + "  ".join(f"{t} {x[t]:.3f}" for t in sorted(losses)))
    elif isinstance(v, dict):
        print(f"{k:<55} n {v['n']:>7}  " + "  ".join(f"{t} {v[t]:.3f}" for t in sorted(losses)))
