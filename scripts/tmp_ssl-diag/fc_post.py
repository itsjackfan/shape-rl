"""Post-hoc readouts of future_contrast.py's outputs (branch ssl-diag, exploratory; CPU only).

1. Peer count: each group readout and the leave-one-out mean recomputed from k random peers of the 7 (k = 1, 3, 7; R
   draws, the same peers for both), as the ratio of the class-weighted advantage variance to the same-size leave-one-out
   mean, per relative-position bin. is: clip((G - 1) / k * sum_S exp f y) (the k-sample importance estimate); sn: the
   softmax renormalized over the k peers (at k = 1 it is the peer's outcome, so its ratio is 1). k = 7 reproduces
   future_contrast.json. Null: the peers' outcomes shuffled among the peer slots before the draw.
2. Unseen problems: every readout on the Monte Carlo problems of the cf-data test split, which the k-means head never
   saw (186 of the 272 were in its fit and 48 in its early stopping), with paired differences to the primary.
3. Within the cap (the 8,192-token run only, column no_try_over_cap): the same on the test problems where no try exceeds
   the cap, so no outcome there is a truncation and a gain cannot come from predicting the remaining budget.

Usage: python fc_post.py OUT  (writes OUT/fc_post.json)
Shapes: N = scored anchors, G = tries per problem (8).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(sys.argv[1])
BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
G, R = 8, 20
rng = np.random.default_rng(0)
res = json.loads((OUT / "future_contrast.json").read_text())
rows = pd.read_parquet(OUT / "test_rows.parquet")
wz, pz = np.load(OUT / "weights.npz"), np.load(OUT / "preds.npz", allow_pickle=True)  # trace ids are strings
y_NG, own_N, y_N = wz["t_y"], wz["t_own"], rows.y.values
assert (y_NG[np.arange(len(rows)), own_N] == y_N).all() and (pz["trace_id"] == rows.trace_id.values).all()
peer_N7 = np.stack([np.delete(np.arange(G), o) for o in own_N])
subsets = {"unseen": set(rows.prompt_id[rows.split == "test"])}
if "no_try_over_cap" in rows:
    subsets["within_cap"] = set(rows.prompt_id[rows.no_try_over_cap])


def per_problem(e, e0, keep=None):
    """bin -> {prompt_id: (E, E0)}: the class-weighted errors of future_contrast.ladder from per-row squared errors."""
    t = rows.assign(e=e, e0=e0)
    out = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = t[(t.rel >= lo) & (t.rel < hi)]
        tr = b.groupby("trace_id").agg(pid=("prompt_id", "first"), y=("y", "first"), p=("pass_rate", "first"),
                                       e=("e", "mean"), e0=("e0", "mean"))
        d = {}
        for pid, g in tr.groupby("pid"):
            s, f = g[g.y == 1], g[g.y == 0]
            if len(s) and len(f) and (keep is None or pid in keep):
                q = g.p.iloc[0]
                d[pid] = (q * s.e.mean() + (1 - q) * f.e.mean(), q * s.e0.mean() + (1 - q) * f.e0.mean())
        out[f"{lo:.2f}-{hi:.2f}"] = d
    return out


def ratio(pp, ref=None):
    """bin -> ratio sum E / sum E0 with a bootstrap interval over problems; with ref (another per_problem), the paired
    difference (sum E - sum E_ref) / sum E0 over the problems both score."""
    out = {}
    for b, d in pp.items():
        ids = sorted(set(d) & set(ref[b])) if ref else sorted(d)
        if not ids:
            out[b] = {"n": 0, "value": float("nan"), "ci95": [float("nan")] * 2}
            continue
        E, E0 = np.array([d[i][0] for i in ids]), np.array([d[i][1] for i in ids])
        Er = np.array([ref[b][i][0] for i in ids]) if ref else 0 * E
        f = lambda i: (E[i].sum() - Er[i].sum()) / E0[i].sum()
        boot = [f(i) for i in (rng.integers(len(ids), size=len(ids)) for _ in range(1000))]
        out[b] = {"n": len(ids), "value": float(f(np.arange(len(ids)))),
                  "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return out


def subset_errors(key, k, null=False):
    """per-row mean over R draws of k peers: (y - V_k)^2 and (y - leave-one-out_k)^2."""
    W7 = np.take_along_axis(wz[key], peer_N7, 1)
    y7 = np.take_along_axis(y_NG, peer_N7, 1)
    if null:
        y7 = np.take_along_axis(y7, np.argsort(rng.random(y7.shape), 1), 1)
    e = e0 = 0.0
    for _ in range(R if k < G - 1 else 1):
        S = np.argsort(rng.random(W7.shape), 1)[:, :k]
        w, yy = np.take_along_axis(W7, S, 1), np.take_along_axis(y7, S, 1)
        V = (np.clip((G - 1) / k * (w * yy).sum(1), 0, 1) if key.split(".")[0].endswith("_is")
             else (w * yy).sum(1) / np.maximum(w.sum(1), 1e-12))
        e = e + (y_N - V) ** 2 / (R if k < G - 1 else 1)
        e0 = e0 + (y_N - yy.mean(1)) ** 2 / (R if k < G - 1 else 1)
    return e, e0


out = {"peer_count": {}, **{n: {"n_problems": len(u)} for n, u in subsets.items()}}
group = [k for k in wz.files if k not in ("t_y", "t_own")]
for key in group:
    out["peer_count"][key] = {str(k): ratio(per_problem(*subset_errors(key, k))) for k in (1, 3, 7)}
for key in ("primary", "primary_label_free"):
    m = res[key].replace("/", ".")
    out["peer_count"][m + "/null"] = {str(k): ratio(per_problem(*subset_errors(m, k, null=True))) for k in (1, 3, 7)}
for key in group:  # k = 7 must reproduce the job's own ladder
    for b, x in out["peer_count"][key]["7"].items():
        assert abs(x["value"] - res["test"][key.replace(".", "/", 1)][b]["ratio_to_loo"]) < 1e-6, (key, b)
e0 = (y_N - rows["loo"].values) ** 2
prim = res["primary"].replace("/", ".")
for n, u in subsets.items():
    pp = {k: per_problem((y_N - pz[k]) ** 2, e0, u) for k in pz.files if k not in ("trace_id", "t")}
    for k, d in pp.items():
        out[n][k] = {"ratio": ratio(d), **({"minus_primary": ratio(d, pp[prim])} if k != prim else {})}
(OUT / "fc_post.json").write_text(json.dumps(out, indent=1))

show = [res["primary"], res["primary_label_free"], "len_is", "len_sn"] + [k.replace(".", "/", 1) for k in group if k.startswith(("traj", "raw", "km"))]
for key in dict.fromkeys(show):
    m = key.replace("/", ".")
    print(f"[post] peers {key}: " + " | ".join(
        f"k={k} " + " ".join(f"{b} {x['value']:.3f}" for b, x in out["peer_count"][m][k].items() if b in ("0.25-0.50", "0.50-0.75"))
        for k in ("1", "3", "7")), flush=True)
for key in (res["primary"], res["primary_label_free"]):
    m = key.replace("/", ".") + "/null"
    print(f"[post] peers {m}: " + " | ".join(
        f"k={k} " + " ".join(f"{b} {x['value']:.3f}" for b, x in out["peer_count"][m][k].items() if b in ("0.25-0.50", "0.50-0.75"))
        for k in ("1", "3", "7")), flush=True)
for n, k in ((n, k) for n in subsets for k in out[n] if k != "n_problems"):
    x = out[n][k]
    print(f"[post] {n} ({len(subsets[n])} problems) {k}: " + " ".join(
        f"{b} {v['value']:.3f} [{v['ci95'][0]:.3f},{v['ci95'][1]:.3f}]" for b, v in x["ratio"].items() if b in ("0.25-0.50", "0.50-0.75"))
        + ("" if "minus_primary" not in x else " | minus primary " + " ".join(
            f"{b} {v['value']:+.3f} [{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]" for b, v in x["minus_primary"].items()
            if b in ("0.25-0.50", "0.50-0.75"))), flush=True)
