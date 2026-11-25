"""Diagnostic (2026-11-20): does the adapter shrink the group-centred cue states? The frozen-reference arm's gradient norm rose
steadily (median 0.27 -> 7 by update 350) while its loss near the answer got worse; the normalization in the readout has a
gradient that scales as 1 / |centred state|. From the extracted competition-set states (cat_adapter_eval.py extract), per point:
|Xc| = norm of the standardized state minus the mean of the other tries' states at the same position, adapter on vs off, and
the cosine between the on and off centred states; the same for the references (centred by the mean of the other references).
Usage: python cat_adapter_norms.py READOUT0 OUT_JSON EVAL_DIR [EVAL_DIR ...]"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

from cat_far import comp_points

r0 = torch.load(sys.argv[1], weights_only=False)
xmu, xsd, amu, asd = (np.asarray(r0[k], np.float32) for k in ("xmu", "xsd", "amu", "asd"))
P = comp_points()
key2 = {(str(k), int(t)): (p, int(f) - int(t)) for k, t, p, f in zip(P.trace_id.values, P.t.values, P.prompt_id.values, P["first"].values)}
q = lambda x: [round(float(np.percentile(x, s)), 4) for s in (10, 50, 90)]
out = {}
for folder in sys.argv[3:]:
    Z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(f"{folder}/states_comp_*.npz"))]
    st = {k: np.concatenate([z[k] for z in Z]) for k in ("keys", "ts", "on", "off", "akeys_p", "aon", "aoff")}
    info = [key2.get((str(k), int(t))) for k, t in zip(st["keys"], st["ts"])]
    ok = np.array([i is not None for i in info])
    prob = np.array([i[0] if i else "" for i in info], dtype=object)
    gap = np.array([i[1] if i else -1 for i in info])
    X = {k: (st[k].astype(np.float32) - xmu) / xsd for k in ("on", "off")}
    grp = {}
    for n in np.flatnonzero(ok):
        grp.setdefault((prob[n], int(st["ts"][n])), []).append(n)
    rows, nr = [], {"on": [], "off": []}
    cosv = []
    for g in grp.values():
        if len(g) < 2:
            continue
        g = np.array(g)
        C = {}
        for k in ("on", "off"):
            S = X[k][g]
            C[k] = S - (S.sum(0, keepdims=True) - S) / (len(g) - 1)
            nr[k].append(np.linalg.norm(C[k], axis=1))
        cosv.append((C["on"] * C["off"]).sum(1) / (np.linalg.norm(C["on"], axis=1) * np.linalg.norm(C["off"], axis=1) + 1e-9))
        rows.append(g)
    rows = np.concatenate(rows)
    non, noff, cosv = np.concatenate(nr["on"]), np.concatenate(nr["off"]), np.concatenate(cosv)
    ratio = non / noff
    res = {"points": int(len(rows))}
    for lab, m in (("<=256", gap[rows] <= 256), ("257-1024", (gap[rows] > 256) & (gap[rows] <= 1024)), (">1024", gap[rows] > 1024),
                   ("all", np.ones(len(rows), bool))):
        res[lab] = {"|Xc| on / off (10th, median, 90th percentile)": q(ratio[m]), "|Xc| off median": round(float(np.median(noff[m])), 2),
                    "cosine(on, off) of centred states": q(cosv[m])}
    A = {k: (st[k].astype(np.float32) - amu) / asd for k in ("aon", "aoff")}
    rr, rc = [], []
    for p in np.unique(st["akeys_p"]):
        g = np.flatnonzero(st["akeys_p"] == p)
        if len(g) < 2:
            continue
        C = {k: A[k][g] - (A[k][g].sum(0, keepdims=True) - A[k][g]) / (len(g) - 1) for k in ("aon", "aoff")}
        rr.append(np.linalg.norm(C["aon"], axis=1) / np.linalg.norm(C["aoff"], axis=1))
        rc.append((C["aon"] * C["aoff"]).sum(1) / (np.linalg.norm(C["aon"], axis=1) * np.linalg.norm(C["aoff"], axis=1) + 1e-9))
    res["references"] = {"|centred| on / off": q(np.concatenate(rr)), "cosine(on, off)": q(np.concatenate(rc))}
    out[folder] = res
    print(folder, json.dumps(res), flush=True)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1))
