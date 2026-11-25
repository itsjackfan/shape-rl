"""Can the group readout express the planted marker at all? (diagnostic, 2026-11-20; the approved planted criterion is unchanged)
The marker says whether the try ends on an answer another kept try reached ('matched'), truthful for 75% of marked tries.
Each variant may use only what the cue adapter could: a try's own (saved, adapter-off) state and its own mark, never the target
or the other tries' references. Fitted on training problems (epoch chosen on held-out training problems), scored on the
checking sample used in training (200 problems, rng 1234), far from the answer (> 1,024 tokens), marked vs unmarked tries.
  ceiling     : one offset per mark added to the 'answer no other try reached' logit (what a free readout could do with the mark)
  point       : one shift vector per mark added to the standardized cue states of marked tries (all their positions)
  point+ref   : 'point' plus one shift vector per mark on the marked tries' standardized reference states
  point-lin   : 'point' plus a rank-16 linear map per mark (state-dependent shift)
A shift shared by every try cancels in the centring; only mark-dependent differences can act.
Saved states were read without the marker text, so this bounds the readout, not the model's reading of the marker.
Usage: python cat_planted_bound.py CACHE READOUT0 OUT_JSON --variant V [--threads 4] [--fit 500] [--inner 100] [--epochs 15]"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from cat_adapter import STEP, dist_bin, plant_marks, pool

ap = argparse.ArgumentParser()
ap.add_argument("cache")
ap.add_argument("readout0")
ap.add_argument("out")
ap.add_argument("--variant", choices=["ceiling", "point", "point+ref", "point-lin"], required=True)
ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--fit", type=int, default=500)
ap.add_argument("--inner", type=int, default=100)
ap.add_argument("--epochs", type=int, default=15)
ap.add_argument("--chunk", type=int, default=25)
ap.add_argument("--lr", type=float, default=0.05)
a = ap.parse_args()
torch.set_num_threads(a.threads)
torch.manual_seed(0)
t0 = time.time()
d = pool(Path(a.cache))
meta, S, tri = d["meta"], d["S"], d["tri"]
marks = plant_marks(d, 0.5, 0.75)
r0 = torch.load(a.readout0, weights_only=False)
ro = torch.tensor(np.asarray(r0["params"], dtype=np.float32))
xmu, xsd, amu, asd = (torch.tensor(np.asarray(d[k], dtype=np.float32)) for k in ("xmu", "xsd", "amu", "asd"))
split_of = {p: meta.split.values[d["struct"][p][0][0]] for p in d["struct"]}
train_p = sorted(p for p in d["struct"] if split_of[p] == "train")
val_p = sorted(p for p in d["struct"] if split_of[p] != "train")
val_eval = sorted(np.random.default_rng(1234).choice(val_p, size=min(200, len(val_p)), replace=False).tolist())
perm = np.random.default_rng(99).permutation(train_p)
fit_p, inner_p = perm[:a.fit].tolist(), perm[a.fit:a.fit + a.inner].tolist()


def build(probs):
    out = []
    for p in probs:
        rows, groups = d["struct"][p]
        cats = torch.tensor(pd.factorize(meta.cat.values[rows])[0])
        pos_of = {int(r): i for i, r in enumerate(rows)}
        A = (torch.tensor(S[d["t1_row"][rows]].astype(np.float32)) - amu) / asd
        mk_ref = torch.tensor([marks.get(int(r), -1) for r in rows])
        truth = torch.tensor([int(int(r) in marks and marks[int(r)] == int((meta.cat.values[rows] == meta.cat.values[r]).sum() > 1))
                              for r in rows])
        G = []
        for t, (g, isl) in groups.items():
            own = torch.tensor([pos_of[int(tri[r])] for r in g])
            X = (torch.tensor(S[g].astype(np.float32)) - xmu) / xsd
            G.append((X, own, torch.tensor(isl), torch.tensor(dist_bin(d["first"][tri[g[isl]]] - t)), math.log1p(t / STEP)))
        out.append((p, A, cats, mk_ref, truth, G))
    return out


D = S.shape[1]
P = {}
if a.variant == "ceiling":
    P["delta"] = torch.zeros(2, requires_grad=True)
else:
    P["s"] = torch.zeros(2, D, requires_grad=True)
    if a.variant == "point+ref":
        P["r"] = torch.zeros(2, D, requires_grad=True)
    if a.variant == "point-lin":
        P["U"] = (0.01 * torch.randn(2, D, 16)).requires_grad_(True)
        P["V"] = torch.zeros(2, 16, D, requires_grad=True)


def problem_losses(item, use):
    """per loss point: CE, mark (-1 unmarked), truthful flag, distance bin; use=False gives the unchanged readout."""
    p, A, cats, mk_ref, truth, G = item
    if use and "r" in P:
        A = A + torch.where((mk_ref >= 0)[:, None], P["r"][mk_ref.clamp(min=0)], torch.zeros(()))
    mref = (A.sum(0, keepdim=True) - A) / max(len(A) - 1, 1)
    K, C = len(A), int(cats.max()) + 1
    oh = F.one_hot(cats, C).float()
    res = []
    for X, own, isl, b, u in G:
        mk = mk_ref[own]
        if use and "s" in P:
            sh = P["s"][mk.clamp(min=0)]
            if "U" in P:
                Uv, Vv = P["U"][mk.clamp(min=0)], P["V"][mk.clamp(min=0)]
                sh = sh + torch.einsum("md,mdr,mre->me", X, Uv, Vv)
            X = X + torch.where((mk >= 0)[:, None], sh, torch.zeros(()))
        m = len(X)
        Xc = (X - (X.sum(0, keepdim=True) - X) / (m - 1))[isl]
        o = own[isl]
        n = len(o)
        An = F.normalize(A[None] - mref[o][:, None], dim=-1)
        Sm = torch.einsum("nd,nkd->nk", F.normalize(Xc, dim=-1), An)
        ar = torch.arange(n)
        M = torch.ones(n, K)
        M[ar, o] = 0.0
        cnt = M @ oh
        score = ((Sm * M) @ oh) / cnt.clamp(min=1)
        mycat = cats[o]
        tgt = torch.where(cnt[ar, mycat] > 0, mycat, torch.full_like(mycat, C))
        uu = torch.full((n,), u)
        lg = (ro[0] + ro[1] * uu)[:, None] * score + (ro[2] + ro[3] * uu)[:, None] * torch.log(cnt.clamp(min=1))
        lg = lg.masked_fill(cnt == 0, float("-inf"))
        unm = ro[4].expand(n)
        if use and "delta" in P:
            mko = mk[isl]
            unm = unm + torch.where(mko >= 0, P["delta"][mko.clamp(min=0)], torch.zeros(()))
        ce = F.cross_entropy(torch.cat([lg, unm[:, None]], 1), tgt, reduction="none")
        res.append((ce, mk[isl], truth[o], b, (tgt == C).long()))
    return [torch.cat([r[i] for r in res]) for i in range(5)]


fit, inner, chk = build(fit_p), build(inner_p), build(val_eval)
print(f"[bound {a.variant}] built {len(fit)} fit, {len(inner)} inner, {len(chk)} checking problems in {time.time() - t0:.0f}s", flush=True)
opt = torch.optim.Adam(list(P.values()), lr=a.lr)


def mean_ce(items):
    with torch.no_grad():
        ce = torch.cat([problem_losses(it, True)[0] for it in items])
    return float(ce.mean())


best = (mean_ce(inner), 0, {k: v.detach().clone() for k, v in P.items()})
hist = [{"epoch": 0, "inner CE": round(best[0], 5)}]
rng = np.random.default_rng(0)
for ep in range(1, a.epochs + 1):
    order = rng.permutation(len(fit))
    for c in range(0, len(order), a.chunk):
        items = [fit[i] for i in order[c:c + a.chunk]]
        ce = torch.cat([problem_losses(it, True)[0] for it in items])
        opt.zero_grad()
        ce.mean().backward()
        opt.step()
    ic = mean_ce(inner)
    hist.append({"epoch": ep, "inner CE": round(ic, 5)})
    print(f"[bound {a.variant}] epoch {ep}: inner CE {ic:.5f} ({time.time() - t0:.0f}s)", flush=True)
    if ic < best[0]:
        best = (ic, ep, {k: v.detach().clone() for k, v in P.items()})
with torch.no_grad():
    for k, v in best[2].items():
        P[k].copy_(v)
    rec = []
    for it in chk:
        on = problem_losses(it, True)
        off = problem_losses(it, False)
        rec.append((it[0], on[0] - off[0], off[0], on[1], on[2], on[3], on[4]))
prob = np.concatenate([np.full(len(r[1]), r[0]) for r in rec])
dl, ceoff, mk, tru, b, unm = (torch.cat([r[i] for r in rec]).numpy() for i in range(1, 7))
probs = np.unique(prob)
pi = {p: np.flatnonzero(prob == p) for p in probs}
Bs = [np.concatenate([pi[p] for p in np.random.default_rng(s).choice(probs, len(probs))]) for s in range(1000)]
q95 = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
far = b == 2
groups = {"marked": far & (mk >= 0), "unmarked": far & (mk < 0), "truthful marks": far & (mk >= 0) & (tru == 1),
          "lying marks": far & (mk >= 0) & (tru == 0)}
out = {"variant": a.variant, "chosen epoch": best[1], "history": hist, "far": {}}
for g, m in groups.items():
    out["far"][g] = {"on minus off": round(float(dl[m].mean()), 4), "ci95": q95([dl[x][m[x]].mean() for x in Bs]),
                     "off CE": round(float(ceoff[m].mean()), 4), "points": int(m.sum())}
m1, m2 = groups["marked"], groups["unmarked"]
out["far"]["marked minus unmarked"] = {"difference": round(float(dl[m1].mean() - dl[m2].mean()), 4),
                                       "ci95": q95([dl[x][m1[x]].mean() - dl[x][m2[x]].mean() for x in Bs])}
# Bayes reference for a perfect use of the mark on the matched / unmatched split alone (binary entropy drop), far marked points
pu = float(unm[m1].mean())
H = lambda q: -(q * math.log(q) + (1 - q) * math.log(1 - q)) if 0 < q < 1 else 0.0
pa = 0.75 * (1 - pu) + 0.25 * pu
out["far"]["reference: binary entropy drop from a 75%-true mark"] = round(H(pu) - (pa * H(0.25 * pu / pa) + (1 - pa) * H(0.75 * pu / (1 - pa))), 4)
out["far"]["share of far marked points whose answer no other try reached"] = round(pu, 4)
Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out["far"]), flush=True)
