"""Does the path so far show a try's fate where the point does not? (branch ssl-diag; registered in STATE.md on
2026-11-12 before the states were written.) A DIAGNOSTIC of the frozen geometry, never a method: every line here is a
supervised forecast of the outcome. It reads the hidden-state slots that surprise_trace.py stores for the hard set:
  point24  the layer-24 state at t (the fate chart's single-state reader: the control)
  mean24   the mean of the layer-24 states at 1 .. t (the path so far; PRIMARY)
  mean16   the same for layer 16
  viol24   the mean of the layer-24 states that have just read a confident violation among tokens [0, t)
Lines per slot (the ridge code of bet_chart.py, copied; states centred within the problem over the tries present; 5
folds by near-duplicate component; strength chosen on one validation fold):
  supervised     ridge from the centred state to the centred outcome
  length         ridge forecast of log(tokens left to the first answer) from the same state; score = minus the forecast
  length_oracle  minus the true number of tokens left (at the end column: minus the try's length)
Statistic: the chart's within-problem AUROC on the pairs whose other tries hold both outcomes ("voted"), and on all
pairs; 500 bootstraps over near-duplicate components, the same draws for every line of a column, so that differences
between lines are paired.
Columns: t = 64 .. 8,192 (tries with T1 >= t) and "end" (the state about to write the first answer, tries whose first
answer comes within the cap of the scoring pass).
Registered reading, MATH Level 5, t = 1,024, voted pairs, mean24 supervised:
  CONTROL  point24 supervised must read within 0.03 of 0.496 at 1,024 tokens and at least 0.70 at the end column (all
           pairs; the fate chart read 0.740 there on every MATH try); otherwise the run is void.
  PATH LIFE  the 95% interval lies wholly above 0.530, and the paired differences to the true tokens left and to the
             length forecast from the same pooled state both lie wholly above 0.
  LENGTH     wholly above 0.530 without both differences above 0.   NULL  the interval holds 0.50.   WEAK  otherwise.
  END CHECK  if mean24 at the end column reads below point24 there, pooling loses the signal that exists, and a
             mid-try NULL says nothing about paths (INCONCLUSIVE).
Stop rule: on LENGTH or NULL no further pooled or path variant is read.
Usage: python path_chart.py OUT        (reads OUT/states_hard_*.npz, writes OUT/path_chart.json)
       SELFTEST=1 python path_chart.py  (planted data: a planted path signal must read above 0.6, the point near 0.5)
Shapes: P = problems, G = 8 tries, n = rows of a column, D = hidden size.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

G, NF, NB, TS = 8, 5, 500, (64, 128, 256, 512, 1024, 2048, 4096, 8192)
SLOTS, LAMS = ("point24", "mean24", "mean16", "viol24"), (1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
log = lambda *a: print("[path chart]", *a, flush=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)


def ridge_path(X, y):
    """-> function lam_rel -> weights, from one eigendecomposition of X'X (lam = lam_rel x mean eigenvalue)."""
    ev, V = torch.linalg.eigh(X.T @ X)
    b = V.T @ (X.T @ y)
    return lambda lam: V @ (b / (ev + lam * ev.mean()))


def crossfit_ridge(X, y, fold, select):
    """Ridge scores for every row from the folds that do not hold it; strength chosen on one validation fold by `select`
    (a function of the validation predictions and rows, larger = better)."""
    out = torch.zeros_like(y)
    for f in range(NF):
        te, va = fold == f, fold == (f + 1) % NF
        tr = ~te & ~va
        path = ridge_path(X[tr], y[tr])
        best = max(LAMS, key=lambda lam: select(X[va] @ path(lam), va))
        out[te] = X[te] @ ridge_path(X[~te], y[~te])(best)
    return out


def chart(meta, st, st_key, st_t, st_end):
    """meta: one row per try (pid, g, comp, level, T1, y1), its index = the keys of st_key. st [N, 4, D] -> results."""
    pcode, puniq = pd.factorize(meta.pid)
    P = len(puniq)
    gcode = np.zeros(P, int)
    gcode[pcode] = pd.factorize(meta.comp)[0]
    gperm = rng.permutation(gcode.max() + 1)
    fold_p = torch.as_tensor(gperm[gcode] % NF, device=dev)
    level = np.empty(P, object)
    level[pcode] = meta.level.values
    strata = {"Level 5": level == "Level 5", "Levels 1-4": np.isin(level, ["Level 1", "Level 2", "Level 3", "Level 4"]),
              "Competition": level == "Competition", "all": np.ones(P, bool)}
    strata = {n: m for n, m in strata.items() if m.any()}
    Y, T1 = np.zeros((P, G), np.float32), np.zeros((P, G), np.float32)
    Y[pcode, meta.g.values], T1[pcode, meta.g.values] = meta.y1.values, meta.T1.values
    Yt, Tt = torch.as_tensor(Y, device=dev), torch.as_tensor(T1, device=dev)
    eye = torch.eye(G, dtype=torch.bool, device=dev)
    W = (Tt > 0)[:, None, None, :] & ~eye[None, :, None, :] & ~eye[None, None, :, :]  # the other tries of the problem
    yv = Yt[:, None, None, :]
    voted = torch.where(W, yv, -torch.inf).amax(-1) > torch.where(W, yv, torch.inf).amin(-1)  # they hold both outcomes
    row_p = pcode[meta.index.get_indexer(st_key)]
    row_g = meta.g.values[meta.index.get_indexer(st_key)]

    def counts(S, M, pm):
        d = S[:, :, None] - S[:, None, :]
        pair = (M & (Yt > 0.5))[:, :, None] & (M & (Yt < 0.5))[:, None, :]
        if pm is not None:
            pair = pair & pm
        return torch.stack([(((d > 0).float() + 0.5 * (d == 0).float()) * pair).sum((1, 2)), pair.sum((1, 2)).float()], 1).cpu().numpy()

    res = {"problems": int(P), "tries": int(len(meta)), "columns": {}}
    for t in TS + ("end",):
        rows = np.flatnonzero(st_end if t == "end" else st_t == t)
        if len(rows) < 200:
            continue
        p, g = torch.as_tensor(row_p[rows], device=dev), torch.as_tensor(row_g[rows], device=dev)
        M = torch.zeros((P, G), dtype=torch.bool, device=dev)
        M[p, g] = True
        cnt = M.sum(1, keepdim=True).clamp(min=1)
        yc = ((Yt - (Yt * M).sum(1, keepdim=True) / cnt) * M)[p, g]
        left = torch.log((Tt - (0 if t == "end" else t)).clamp(min=0) + 1.0) * M
        lc = ((left - left.sum(1, keepdim=True) / cnt) * M)[p, g]
        fold = fold_p[p]
        scat = lambda v: torch.zeros((P, G), device=dev).index_put((p, g), v)

        def auc_val(pred, va):  # pooled within-problem AUROC of the validation rows' predictions
            Sv, Mv = torch.zeros((P, G), device=dev), torch.zeros((P, G), dtype=torch.bool, device=dev)
            Sv[p[va], g[va]], Mv[p[va], g[va]] = pred, True
            c = counts(Sv, Mv, None)
            return c[:, 0].sum() / max(c[:, 1].sum(), 1)

        lines = {"length_oracle": -Tt}
        for si, slot in enumerate(SLOTS):
            Xp = torch.zeros((P, G, st.shape[2]), device=dev)
            Xp[p, g] = torch.as_tensor(np.asarray(st[rows, si], dtype=np.float32), device=dev)
            Xc = ((Xp - Xp.sum(1, keepdim=True) / cnt[..., None]) * M[..., None])[p, g]
            lines[f"{slot}/supervised"] = scat(crossfit_ridge(Xc, yc, fold, auc_val))
            if t != "end":
                lines[f"{slot}/length"] = -scat(crossfit_ridge(Xc, lc, fold, lambda pred, va: -float(((pred - lc[va]) ** 2).mean())))
        col = {"rows": int(len(rows))}
        for pairs, pm in (("voted", voted), ("all", None)):
            cs = {n: counts(S, M, pm) for n, S in lines.items()}
            col[pairs] = {}
            for name, m in strata.items():
                gc = {n: np.zeros((gcode.max() + 1, 2)) for n in cs}
                for n in cs:
                    np.add.at(gc[n], gcode[m], cs[n][m])
                keep = np.flatnonzero(gc["length_oracle"][:, 1] > 0)
                if len(keep) == 0:
                    continue
                w = np.zeros((NB, gcode.max() + 1))
                w[:, keep] = rng.multinomial(len(keep), np.ones(len(keep)) / len(keep), size=NB)  # the same draws for every line
                b = {n: (w @ gc[n][:, 0]) / (w @ gc[n][:, 1]) for n in cs}
                e = {"problems": int((cs["length_oracle"][m][:, 1] > 0).sum()), "pairs": int(cs["length_oracle"][m][:, 1].sum())}
                for n in cs:
                    e[n] = {"auroc": float(gc[n][:, 0].sum() / gc[n][:, 1].sum()), "ci95": np.percentile(b[n], [2.5, 97.5]).tolist()}
                for a, c in (("mean24/supervised", "length_oracle"), ("mean24/supervised", "mean24/length"), ("mean24/supervised", "point24/supervised"),
                             ("mean16/supervised", "length_oracle"), ("viol24/supervised", "length_oracle")):
                    if a in b and c in b:
                        e[f"{a} minus {c}"] = {"diff": e[a]["auroc"] - e[c]["auroc"], "ci95": np.percentile(b[a] - b[c], [2.5, 97.5]).tolist()}
                col[pairs][name] = e
                if pairs == "voted":
                    ci = lambda x: f"{x['auroc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
                    log(f"{t:>5} voted pairs, {name} ({e['problems']} problems, {e['pairs']} pairs): " + "; ".join(f"{n} {ci(e[n])}" for n in cs))
        res["columns"][str(t)] = col
    return res


if os.environ.get("SELFTEST") == "1":
    P, D = 400, 48
    y = (rng.uniform(size=(P, G)) < 0.5).astype(int)
    meta = pd.DataFrame([(f"p{p}", g, p, "Level 5", 1500 + int(rng.integers(0, 500)), y[p, g]) for p in range(P) for g in range(G)],
                        columns=["pid", "g", "comp", "level", "T1", "y1"])
    N, w = len(meta), rng.normal(size=D)
    st = rng.normal(size=(N, 4, D)).astype(np.float16)
    st[:, 1] += (0.5 * meta.y1.values[:, None] * w[None, :]).astype(np.float16)  # the planted signal sits in the path mean only
    r = chart(meta, st, np.arange(N), np.full(N, 1024, np.int32), np.zeros(N, bool))["columns"]["1024"]["voted"]["Level 5"]
    log(f"SELFTEST: mean24 {r['mean24/supervised']['auroc']:.3f}, point24 {r['point24/supervised']['auroc']:.3f}, "
        f"difference {r['mean24/supervised minus point24/supervised']['diff']:+.3f} {np.round(r['mean24/supervised minus point24/supervised']['ci95'], 3).tolist()}")
    assert r["mean24/supervised"]["auroc"] > 0.6 and abs(r["point24/supervised"]["auroc"] - 0.5) < 0.04
    assert r["mean24/supervised minus point24/supervised"]["ci95"][0] > 0
    log("SELFTEST passed")
    sys.exit(0)

OUT, R = Path(sys.argv[1]), Path(os.environ["O"])
meta = pd.read_parquet(R / "ssl-diag/bet/tries.parquet", columns=["pid", "g", "comp", "level", "T1", "y1"])
z = [np.load(f) for f in sorted(OUT.glob("states_hard_*.npz"))]
st, st_key = np.concatenate([x["st"] for x in z]), np.concatenate([x["st_key"] for x in z])
st_t, st_end = np.concatenate([x["st_t"] for x in z]), np.concatenate([x["st_end"] for x in z])
log(f"{len(z)} shards, {len(st)} states of {len(np.unique(st_key))} tries (of {len(meta)}); device {dev}")
res = chart(meta, st, st_key, st_t, st_end)
c, e = res["columns"], None
if "1024" in c and "Level 5" in c["1024"]["voted"]:
    e = c["1024"]["voted"]["Level 5"]
    x, pt = e["mean24/supervised"], e["point24/supervised"]
    d_len, d_fc = e["mean24/supervised minus length_oracle"], e["mean24/supervised minus mean24/length"]
    end = c.get("end", {}).get("all", {}).get("Level 5")
    control = abs(pt["auroc"] - 0.496) <= 0.03 and end is not None and end["point24/supervised"]["auroc"] >= 0.70
    reading = ("PATH LIFE" if x["ci95"][0] > 0.530 and d_len["ci95"][0] > 0 and d_fc["ci95"][0] > 0 else "LENGTH" if x["ci95"][0] > 0.530
               else "NULL" if x["ci95"][0] <= 0.5 <= x["ci95"][1] else "WEAK")
    pooling_loses = end is not None and end["mean24/supervised"]["auroc"] < end["point24/supervised"]["auroc"]
    if reading == "NULL" and pooling_loses:
        reading = "INCONCLUSIVE (pooling loses the end signal)"
    res["verdict"] = {"reading": reading if control else "VOID (control failed)", "control_ok": bool(control), "pooling_loses_at_end": bool(pooling_loses),
                      "mean24": x, "point24": pt, "minus_tokens_left": d_len, "minus_length_forecast": d_fc, "tokens_left": e["length_oracle"],
                      "end_all_pairs": None if end is None else {k: end[k] for k in ("point24/supervised", "mean24/supervised", "length_oracle")}}
    log(f"D1 (MATH Level 5, 1,024 tokens, voted pairs, {e['problems']} problems, {e['pairs']} pairs): path mean {x['auroc']:.3f} "
        f"[{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]; point {pt['auroc']:.3f}; true tokens left {e['length_oracle']['auroc']:.3f}; "
        f"path minus tokens left {d_len['diff']:+.3f} [{d_len['ci95'][0]:+.3f}, {d_len['ci95'][1]:+.3f}]; path minus its own length forecast "
        f"{d_fc['diff']:+.3f} [{d_fc['ci95'][0]:+.3f}, {d_fc['ci95'][1]:+.3f}]; end column, all pairs: "
        + ("none" if end is None else f"point {end['point24/supervised']['auroc']:.3f}, path mean {end['mean24/supervised']['auroc']:.3f}")
        + f" -> {res['verdict']['reading']}")
(OUT / "path_chart.json").write_text(json.dumps(res, indent=1))
