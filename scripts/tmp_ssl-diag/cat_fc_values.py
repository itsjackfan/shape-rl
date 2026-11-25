"""READOUT COLUMNS SUPERSEDED 2026-11-18 (Kaden: "Yes, go ahead with all eight"): the comparison readout here centres
anchors by a mean that includes the scored try (line ~202); use cat_readout_ctrl.py's columns. The forecast columns are
not affected. Kept unchanged for the record.
Values of the trained forecasts and of the comparison readout at the value-test points (Kaden, 2026-11-17: "Approved for
both", with these choices):
  1. models: c0 (with counts) and s0 (without) of all 18 sweep configurations (cat_train2.py);
  2. forecast value V = sum over the try's candidates of p(c) * grade(c): grade of a real answer = the mean first-answer
     grade of the OTHER tries in it, of "no other try reached this answer" = the model's training share, of "no answer" = 0;
  3. comparison readout (A centred: mean cosine of the try's state with the other tries' states just before their
     answers, both centred within the problem): scores a * A + beta * log(count) for real answers with (a, beta) fitted at
     the point's stage on training problems (cat_readout_sweep.py), the two special options at the count-only guess's
     offsets; value as in 2;
  4. comparison states: the other tries' states just before their answers (cat_cue_states.py anchors), the try itself
     always left out;
  5. scored by the unchanged value test (cat_value.py / cat_value_comp.py --direct-file), split by stretch kind.
Implementation details (stated to Kaden with the results): the readout standardizes a point with the training rows of
its stage and an anchor with the training T1 rows (as in the sweep); it centres a point by the mean of its problem's
measured points in the same stage and an anchor by the mean of the problem's anchors.
Usage: python cat_fc_values.py old|comp OUT_PARQUET
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from anscat_common import CF, LAYERS
from cat_train import CountOnly, K, load
from cat_train2 import Forecast2

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
STAGES = [("0-25%", 0.0, 0.25), ("25-50%", 0.25, 0.5), ("50-75%", 0.5, 0.75), ("75-100%", 0.75, 1.0)]
torch.set_num_threads(8)

def load_test_points(which):
    """the value-test points of the old set or the competition set, their states (both arms, 4 layers), the problems'
    tries and categories, and the anchors -> dict."""
    if which == "old":
        pts = pd.read_parquet(A / "bench/bench_points.parquet")
        keep = pts.row.values >= 0
        P = pts[keep].reset_index(drop=True)
        idx = pd.read_parquet(f"{CF}/index.parquet", columns=["sample_idx"])
        P["g"] = idx.sample_idx.values[P.row.values]
        P["prompt_id"] = P.trace_id.str.rsplit("-", n=1).str[0]
        meta = pd.read_parquet(A / "bench/bench_meta.parquet")
        cats = pd.read_parquet(A / "bench/bench_cats.parquet")
        desc = np.load(A / "bench/bench_desc.npy").astype(np.float32)  # [C, 4, D]
        S = {"cue": np.load(A / "bench_cue/bench_states.npy", mmap_mode="r")[keep], "plain": np.load(A / "bench/bench_states.npy", mmap_mode="r")[keep]}
        key_cols = ["row"]
    else:
        P = pd.concat([pd.read_parquet(f, columns=["prompt_id", "trace_id", "g", "t", "T1"]) for f in sorted(glob.glob(str(A / "points256r/points_*.parquet")))], ignore_index=True)
        want = set(P.prompt_id)
        meta = pd.concat([m[m.prompt_id.isin(want)] for m in (pd.read_parquet(f) for f in sorted(glob.glob(str(A / "cache/meta_*.parquet"))))], ignore_index=True)
        cl, dl = [], []
        for mf in sorted(glob.glob(str(A / "cache/meta_*.parquet"))):
            s = Path(mf).stem.split("_")[1]
            c = pd.read_parquet(A / f"cache/cats_{s}.parquet")
            m_ = c.prompt_id.isin(want).values
            cl.append(c[m_])
            dl.append(np.load(A / f"cache/desc_{s}.npy", mmap_mode="r")[np.flatnonzero(m_)].astype(np.float32))
        cats, desc = pd.concat(cl, ignore_index=True), np.concatenate(dl)
        S = {}
        for arm, cache in (("cue", A / "comp_cue"), ("plain", A / "cache")):
            st = np.zeros((len(P), 4, 2560), np.float16)
            found = np.zeros(len(P), bool)
            for mf in sorted(glob.glob(str(cache / "meta_*.parquet"))):
                s = Path(mf).stem.split("_")[1]
                m = pd.read_parquet(mf, columns=["prompt_id", "g"])
                if not m.prompt_id.isin(want).any():
                    continue
                ix = pd.read_parquet(cache / f"index_{s}.parquet")
                arr = np.load(cache / f"states_{s}.npy", mmap_mode="r")
                row_of_try = {(p, int(g)): i for i, (p, g) in enumerate(zip(m.prompt_id, m.g))}
                srow = {(int(a), int(b)): r for r, (a, b) in enumerate(zip(ix["try"], ix.t))}
                for n, (p, g, t) in enumerate(zip(P.prompt_id, P.g, P.t)):
                    tr = row_of_try.get((p, int(g)))
                    r = srow.get((tr, int(t))) if tr is not None else None
                    if r is not None:
                        st[n], found[n] = arr[r], True
            assert found.all(), f"{arm}: {(~found).sum()} points without a state"
            S[arm] = st
        key_cols = ["trace_id", "t"]
    an = pd.read_parquet(A / f"anchors/anchors_{which}.parquet")
    AN = np.load(A / f"anchors/anchors_{which}.npy")  # [tries, 2 (ordinary, cue), 4, D]
    arow = {(p, int(g)): i for i, (p, g) in enumerate(zip(an.prompt_id, an.g))}
    crow = {(p, int(c)): i for i, (p, c) in enumerate(zip(cats.prompt_id, cats.cat))}
    rel = np.where(P.T1.values > 0, P.t.values / np.maximum(P.T1.values, 1), 0.0)
    stage = np.select([rel < 0.25, rel < 0.5, rel < 0.75], ["0-25%", "25-50%", "50-75%"], "75-100%")
    return dict(P=P, meta=meta, cats=cats, desc=desc, S=S, key_cols=key_cols, an=an, AN=AN, arow=arow, crow=crow, stage=stage)


if __name__ == "__main__":
    which, OUT = sys.argv[1], Path(sys.argv[2])
    globals().update(load_test_points(which))
    # ---- per point: candidates (real slots k), mask, log counts, grades, description rows, anchor rows of the others
    mt = {p: g for p, g in meta.groupby("prompt_id")}
    CAND = []
    for p, g in zip(P.prompt_id, P.g):
        m = mt[p]
        cat, y, gg = m.cat.values, m.y1.values.astype(float), m.g.values
        real = sorted(set(cat) - {-1})
        me = gg == int(g)
        slots = []
        for c in real:
            oth = (cat == c) & ~me
            slots.append((c, int(oth.sum()), float(y[oth].mean()) if oth.any() else 0.0, crow[(p, c)], [arow[(p, int(j))] for j in gg[oth]]))
        CAND.append(slots)


    groups = pd.Series(np.arange(len(P))).groupby([P.prompt_id.values, P.g.values]).apply(list).to_dict()
    cat_of = {(p, int(g)): int(c) for p, g, c in zip(meta.prompt_id, meta.g, meta.cat)}


    def value_from_logits(lg, slots, u_grade):
        pr = torch.softmax(lg, -1).numpy()
        gr = np.array([s[2] for s in slots] + [0.0] * (K - len(slots)) + [u_grade, 0.0])
        return float((pr * gr).sum())


    out = P[key_cols].copy()
    LI = {L: LAYERS.index(L) for L in LAYERS}
    # ---- trained forecasts
    for d in sorted(glob.glob(str(A / "sweep/*_L*"))):
        arm, target, lay = Path(d).name.split("_")
        LS = [int(x) for x in lay[1:].split("-")]
        li = [LI[L] for L in LS]
        for tag in ("c0", "s0"):
            ck = torch.load(f"{d}/model_{tag}.pt", weights_only=False, map_location="cpu")
            net = Forecast2(len(LS), target, counts=ck["counts"])
            net.load_state_dict(ck["state"])
            net.eval()
            mu, sd, dmu, dsd, amu, asd = (torch.tensor(ck[k]) for k in ("mu", "sd", "dmu", "dsd", "amu", "asd"))
            V = np.zeros(len(P))
            with torch.no_grad():
                for (p_, g_), rows_ in groups.items():  # the points of one try share their candidates
                    slots = CAND[rows_[0]]
                    h = (torch.tensor(S[arm][rows_][:, li].astype(np.float32)) - mu) / sd
                    dd = torch.zeros(K, len(LS), 2560)
                    aa = torch.zeros(K, len(LS), 2560)
                    mk = torch.zeros(K + 2, dtype=torch.bool)
                    mk[K:] = True
                    lc = torch.zeros(K + 2)
                    for k, (c, n_o, gr, cr, ar) in enumerate(slots):
                        dd[k] = (torch.tensor(desc[cr][li]) - dmu) / dsd
                        if ar:
                            aa[k] = ((torch.tensor(AN[ar][:, 1 if arm == "cue" else 0][:, li].astype(np.float32)) - amu) / asd).mean(0)
                        if n_o:
                            mk[k], lc[k] = True, float(np.log(n_o))
                    z = net.f(net._mix(h, net.mix_h))
                    sc = 0.0
                    for tw, cand in (("d", dd), ("a", aa)):
                        if tw in net.towers:
                            e = getattr(net, f"g_{tw}")(net._mix(cand, getattr(net, f"mix_{tw}")))
                            e = torch.cat([e, getattr(net, f"special_{tw}")], 0)
                            sc = sc + z @ getattr(net, f"W_{tw}") @ e.T
                    lg = net.combine(sc, mk[None].expand(len(rows_), -1), lc[None].expand(len(rows_), -1))
                    for j, r_ in enumerate(rows_):
                        V[r_] = value_from_logits(lg[j], slots, ck["unmatched_grade"])
            out[f"fc_{arm}_{target}_{lay}_{tag}"] = V
        print(f"[fc-values] {Path(d).name} done", flush=True)

    # ---- comparison readout A centred, layer sets 24, 32, 24+32, both arms
    sweep = {}
    for f in glob.glob(str(A / "readout/sweep_*.json")):
        sweep.update(json.loads(Path(f).read_text()))
    k0 = torch.load(A / "sweep/cue_desc_L24/model_k0.pt", weights_only=False, map_location="cpu")["state"]  # identical in every folder
    b_unm, b_no = (float(x) for x in k0["b"])
    u_grade = torch.load(A / "sweep/cue_desc_L24/model_c0.pt", weights_only=False, map_location="cpu")["unmatched_grade"]
    for arm, cache in (("cue", A / "cache_cue"), ("plain", A / "cache_plain")):
        for LS in ([24], [32], [24, 32]):
            key = "+".join(map(str, LS))
            got = [load(cache, L, keep_t=lambda t, T1: np.ones(len(t), bool)) for L in LS]
            pm, index = got[0][0], got[0][7]
            tri, tt = index["try"].values, index.t.values
            T1v = pm.T1.values[tri]
            rr = np.where(T1v > 0, tt / np.maximum(T1v, 1), 0.0)
            trn = pm.split.values[tri] == "train"
            Hs = np.concatenate([g_[8] for g_ in got], 1) if len(LS) > 1 else got[0][8]
            stats = {}
            isT1 = tt == T1v
            for nm, lo, hi in STAGES:
                sel = trn & ~isT1 & (rr >= lo) & (rr < hi)
                x = Hs[sel].astype(np.float32)
                stats[nm] = (x.mean(0), x.std(0) + 1e-3)
            x = Hs[trn & isT1].astype(np.float32)
            amu_, asd_ = x.mean(0), x.std(0) + 1e-3
            del got, Hs, x
            li = [LI[L] for L in LS]
            Xp = np.zeros((len(P), 2560 * len(LS)), np.float32)
            for nm, _, _ in STAGES:
                m_ = stage == nm
                Xp[m_] = (S[arm][m_][:, li].reshape(m_.sum(), -1).astype(np.float32) - stats[nm][0]) / stats[nm][1]
            for nm, _, _ in STAGES:  # centre a point by its problem's measured points in the same stage
                m_ = stage == nm
                for p in np.unique(P.prompt_id.values[m_]):
                    q = m_ & (P.prompt_id.values == p)
                    Xp[q] -= Xp[q].mean(0)
            Xa = (AN[:, 1 if arm == "cue" else 0][:, li].reshape(len(AN), -1).astype(np.float32) - amu_) / asd_
            has_a = np.array([cat_of.get((p, int(g)), -1) >= 0 for p, g in zip(an.prompt_id, an.g)])
            for p in an.prompt_id.unique():  # centre an anchor by its problem's anchors (tries with an answer)
                q = an.prompt_id.values == p
                Xa[q] -= Xa[q & has_a].mean(0) if (q & has_a).any() else Xa[q].mean(0)
            Xp /= np.linalg.norm(Xp, axis=1, keepdims=True) + 1e-9
            Xa /= np.linalg.norm(Xa, axis=1, keepdims=True) + 1e-9
            V = np.zeros(len(P))
            for n, slots in enumerate(CAND):
                a_, beta_ = sweep[key][stage[n]]["readouts"]["A centred"][arm]["params"]
                lg = torch.full((K + 2,), float("-inf"))
                for k, (c, n_o, gr, cr, ar) in enumerate(slots):
                    if n_o and ar:
                        lg[k] = a_ * float((Xa[ar] @ Xp[n]).mean()) + beta_ * np.log(n_o)
                lg[K], lg[K + 1] = b_unm, b_no
                V[n] = value_from_logits(lg, slots, u_grade)
            out[f"readout_{arm}_{key}"] = V
            print(f"[fc-values] readout {arm} {key} done", flush=True)
    out.to_parquet(OUT)
    print(f"[fc-values] wrote {OUT}: {out.shape}", flush=True)
