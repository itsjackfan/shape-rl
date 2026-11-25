"""Test-set evaluation of the reading adapter (Kaden, 2026-11-19 list, choice 11; 2026-11-20 launch choices 3 and 6).
Mode extract (GPU, torchrun; tries split across GPUs): for the competition set (points256r tries: points every 256 tokens
before T1) or the old set (bench points), the layer-32 cue state at every point with the add-on ON and OFF, through the same
path (prompt, then 256-token chunks, as cat_cue_states.py), so the adapter-off comparison carries the same rounding as the
adapted states; and the reference states (every try of these problems at T1, as cat_cue_states.py anchors: prompt, then the
response up to T1) ON and OFF. The test sets were never used in training or stopping.
Usage: python -m torch.distributed.run --standalone --nproc_per_node=N cat_adapter_eval.py extract comp|old ADAPTER_PT OUT
       python cat_adapter_eval.py score comp|old STATES_DIR READOUT0_PT ADAPTER_PT OUT_JSON
"""
import glob
import os
import sys
if os.environ.get("FLA_DIR"):  # fast kernels for the 24 recurrent layers (efficiency, Kaden 2026-11-20); before transformers loads
    sys.path.insert(0, os.environ["FLA_DIR"])
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist

from anscat_common import CF, load_tries
from cat_adapter import Reader

A = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")


def tasks(which):
    """-> point tasks [(key, prompt ids, response ids, [t...])] and reference tasks [((prompt_id, g), prompt ids, response ids, T1)]."""
    pt, an = [], []
    if which == "comp":
        sel = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(A / "points256r/tries_*.parquet")))], ignore_index=True)
        for r in sel.itertuples():
            ts = list(range(256, int(r.T1), 256))
            if ts:
                pt.append((r.trace_id, [int(v) for v in r.prompt_ids], [int(v) for v in r.resp], ts))
        m = pd.read_parquet(A / "anchors/anchors_comp.parquet")
        src = pd.concat([pd.read_parquet(f, columns=["prompt_id", "source"]) for f in glob.glob(str(A / "cache/meta_*.parquet"))]).drop_duplicates("prompt_id")
        sources = set(src[src.prompt_id.isin(set(m.prompt_id))].source)
    else:
        pts = pd.read_parquet(A / "bench/bench_points.parquet")
        pts = pts[pts.row.values >= 0]
        idx = pd.read_parquet(f"{CF}/index.parquet", columns=["trace_id", "prompt_len"]).drop_duplicates("trace_id").set_index("trace_id")
        traces = pd.concat([pd.read_parquet(f, columns=["trace_id", "token_ids"]) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
        traces = traces[traces.trace_id.isin(set(pts.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
        for tid, g in pts.groupby("trace_id", sort=False):
            ids, plen = [int(x) for x in traces.loc[tid, "token_ids"]], int(idx.loc[tid, "prompt_len"])
            pt.append((tid, ids[:plen], ids[plen:], sorted(int(t) for t in g.t.values)))
        m = pd.read_parquet(A / "anchors/anchors_old.parquet")
        fl = pd.read_parquet(A / "flags.parquet")  # flagged answer positions (review, 2026-11-20): references at the corrected T1
        fb = fl[fl["where"] == "bench"].set_index(["prompt_id", "g"]).T1_new
        m["T1"] = [int(fb.get((p, int(g)), t)) for p, g, t in zip(m.prompt_id, m.g, m.T1)]
        bm = pd.read_parquet(A / "bench/bench_meta.parquet")
        sources = set(bm.source)
    tr = load_tries(list(m.prompt_id.unique()), sources)
    for r in m.itertuples():
        an.append(((r.prompt_id, int(r.g)), [int(v) for v in tr[r.prompt_id][1]], [int(v) for v in tr[r.prompt_id][2][int(r.g)]], int(r.T1)))
    return pt, an


def score(which, folder, readout0, ck, out_json):
    """Values and scores from the extracted states (CPU). For a point of try i at position t: centred by the mean of the OTHER
    answered tries' points at the same t (competition) or within 128 tokens (old set; no such peer -> no value); references =
    every other answered try's state at T1, centred by the mean of the answered tries other than i (never i's own); candidates
    and grades from the other answered tries only; value = sum of probabilities x grades (+ 'an answer no other try reached'
    x the training share). Values: on (adapted points and references, trained readout), off (adapter off, readout fitted on
    saved states), cross A (adapted points, adapter-off references, trained readout), cross B (adapter-off points, adapted
    references, trained readout), position-only comparator (adapter off, comparator readout), and on / off averaged over the
    point and the try's points in the previous 768 tokens."""
    import json
    from cat_adapter import Readout
    from cat_far import BINS, comp_points, kind_of
    from cat_value import change_score, paired_shared, spans
    r0 = torch.load(readout0, weights_only=False)
    c = torch.load(ck, weights_only=False, map_location="cpu")
    xmu, xsd, amu, asd = (np.asarray(r0[k], np.float32) for k in ("xmu", "xsd", "amu", "asd"))
    par = {"on": c["readout"].numpy(), "off": np.asarray(r0["params"]), "cmp": np.asarray(r0["comparator"])}
    unm = float(r0["unm_grade"])
    Z = [np.load(f, allow_pickle=True) for f in sorted(glob.glob(str(folder / f"states_{which}_*.npz")))]
    st = {k: np.concatenate([z[k] for z in Z]) for k in ("keys", "ts", "on", "off", "akeys_p", "akeys_g", "aon", "aoff")}
    if which == "comp":
        P = comp_points()
        pkey = P.trace_id.values
        prob, gg = P.prompt_id.values, P.g.values.astype(int)
        meta = pd.concat([pd.read_parquet(f, columns=["prompt_id", "g", "cat", "y1"]) for f in glob.glob(str(A / "cache/meta_*.parquet"))])
        meta = meta[meta.prompt_id.isin(set(prob))]
    else:
        from anscat_common import CF
        pts = pd.read_parquet(A / "bench/bench_points.parquet")
        P = pts[pts.row.values >= 0].reset_index(drop=True)
        idx = pd.read_parquet(f"{CF}/index.parquet", columns=["prompt_id", "v_out", "sample_idx"])
        I = idx.loc[P.row.values].reset_index(drop=True)
        P["prompt_id"], P["g"], P["v_out"] = I.prompt_id.values, I.sample_idx.values, I.v_out.values
        P["v"] = [float(np.mean(np.asarray(x) == 1)) for x in P.v_out]
        fl = pd.read_parquet(A / "flags.parquet")
        fb = fl[fl["where"] == "bench"]
        fl_ = fb.set_index(fb.prompt_id + "-" + fb.g.astype(str)).T1_new
        P["T1"] = [fl_.get(tid, x) for tid, x in zip(P.trace_id.values, P.T1.values)]
        P["first"] = pd.read_parquet(A / "readout/bench_first.parquet").set_index("trace_id")["first"].reindex(P.trace_id.values).values
        pkey, prob, gg = P.trace_id.values, P.prompt_id.values, P.g.values.astype(int)
        meta = pd.read_parquet(A / "bench/bench_meta.parquet")[["prompt_id", "g", "cat", "y1"]]
    srow = {(str(k), int(t)): n for n, (k, t) in enumerate(zip(st["keys"], st["ts"]))}
    prow = np.array([srow.get((str(k), int(t)), -1) for k, t in zip(pkey, P.t.values)])
    arow = {(p, int(g)): n for n, (p, g) in enumerate(zip(st["akeys_p"], st["akeys_g"]))}
    cat_of = {(p, int(g)): int(cc) for p, g, cc in zip(meta.prompt_id, meta.g, meta.cat)}
    y_of = {(p, int(g)): float(y) for p, g, y in zip(meta.prompt_id, meta.g, meta.y1)}
    tt = P.t.values.astype(int)
    V = {k: np.full(len(P), np.nan) for k in ("on", "off", "cross A", "cross B", "comparator")}
    stdp = {k: (st[k].astype(np.float32) - xmu) / xsd for k in ("on", "off")}
    stda = {k: (st["a" + k].astype(np.float32) - amu) / asd for k in ("on", "off")}
    combos = {"on": ("on", "on", "on"), "off": ("off", "off", "off"), "cross A": ("on", "off", "on"), "cross B": ("off", "on", "on"),
              "comparator": ("off", "off", "cmp")}
    for p, ix in pd.Series(np.arange(len(P))).groupby(prob):
        ix = ix.values
        tries = sorted(set(int(g) for g in gg[ix]))
        allg = sorted(g for (pp, g) in arow if pp == p)
        ans = [g for g in allg if cat_of.get((p, g), -1) >= 0]
        if len(ans) < 2:
            continue
        for name, (kp, ka, kr) in combos.items():
            Aall = np.stack([stda[ka][arow[(p, g)]] for g in ans])
            q = par[kr]
            for n in ix:
                if prow[n] < 0:
                    continue
                i = int(gg[n])
                # centring peers: other answered measured tries at the same t (competition) or within 128 tokens (old set)
                peers = [m for m in ix if int(gg[m]) != i and cat_of.get((p, int(gg[m])), -1) >= 0 and prow[m] >= 0 and
                         (tt[m] == tt[n] if which == "comp" else abs(tt[m] - tt[n]) <= 128)]
                if which == "old":  # one point per peer try: the nearest
                    best = {}
                    for m in peers:
                        g_ = int(gg[m])
                        if g_ not in best or abs(tt[m] - tt[n]) < abs(tt[best[g_]] - tt[n]):
                            best[g_] = m
                    peers = list(best.values())
                if not peers:
                    continue
                x = stdp[kp][prow[n]] - np.mean([stdp[kp][prow[m]] for m in peers], 0)
                oth = [k for k, g in enumerate(ans) if g != i]
                if not oth:
                    continue
                mref = Aall[oth].mean(0)  # the mean of the answered tries other than i
                an = Aall[oth] - mref
                cos = (an @ x) / (np.linalg.norm(an, axis=1) * np.linalg.norm(x) + 1e-9)
                cs = np.array([cat_of[(p, ans[k])] for k in oth])
                ys = np.array([y_of[(p, ans[k])] for k in oth])
                cands = sorted(set(cs))
                u = np.log1p(tt[n] / 256)
                sc = np.array([cos[cs == cc].mean() for cc in cands])
                cnt = np.array([(cs == cc).sum() for cc in cands], float)
                grd = np.array([ys[cs == cc].mean() for cc in cands])
                lg = (q[0] + q[1] * u) * sc + (q[2] + q[3] * u) * np.log(cnt)
                lu = q[4] + (q[5] * u if len(q) > 5 else 0.0)
                lg = np.append(lg, lu)
                pr = np.exp(lg - lg.max())
                pr /= pr.sum()
                V[name][n] = float(pr[:-1] @ grd + pr[-1] * unm)
    for k in ("on", "off"):  # values averaged over the point and the try's points in the previous 768 tokens
        w = np.full(len(P), np.nan)
        for _, ix in pd.Series(np.arange(len(P))).groupby(pkey):
            ix = ix.values[np.argsort(tt[ix.values])]
            for n in ix:
                m = ix[(tt[ix] <= tt[n]) & (tt[ix] > tt[n] - 768) & np.isfinite(V[k][ix])]
                if np.isfinite(V[k][n]) and len(m):
                    w[n] = V[k][m].mean()
        V[k + ", averaged over 768 tokens"] = w
    np.savez(str(out_json).replace(".json", "") + ".values.npz", keys=np.asarray(pkey, dtype=object), t=tt, **{k.replace(" ", "_").replace(",", ""): v for k, v in V.items()})  # for pairing arms later
    # ---- scores (the audit's measures)
    y = P.v.values
    vo = np.stack(P.v_out.values) == 1
    yA, yB = vo[:, :4].mean(1), vo[:, 4:].mean(1)
    probs = np.unique(prob)
    pidx = np.searchsorted(probs, prob)
    Bt = np.random.default_rng(0).integers(len(probs), size=(1000, len(probs)))
    fo = (np.random.default_rng(0).permutation(len(probs)) % 2)[pidx]
    fin = np.all([np.isfinite(v) for v in V.values()], 0)
    q95 = lambda x: [round(float(np.percentile(x, 2.5)), 4), round(float(np.percentile(x, 97.5)), 4)]
    out = {"points": int(len(P)), "valued by every method": int(fin.sum())}
    if which == "comp":
        span_sets = [(4, "1,024-token spans"), (1, "256-token spans")]
    else:
        span_sets = [(4, "spans of every fourth point")]
    for step, lab in span_sets:
        a, b = spans(P, step)
        if which == "old":
            keep = (tt[a] <= P.T1.values[a]) & (tt[b] <= P.T1.values[b])
            a, b = a[keep], b[keep]
        ok = fin[a] & fin[b]
        kind = kind_of(tt[a], tt[b], P["first"].values[a])
        res = {}
        for kname in BINS + ["all spans"]:
            m = ok & ((kind == kname) if kname in BINS else True)
            aa, bb = a[m], b[m]
            if m.sum() < 10:
                continue
            dy, dA, dB = y[bb] - y[aa], yA[bb] - yA[aa], yB[bb] - yB[aa]
            mp = float((dA * dB).mean())
            cell = {"spans": int(m.sum()), "problems": int(len(set(prob[aa]))), "true change variance": round(mp, 5)}
            per = {}
            for nm, v in V.items():
                rk = change_score(v, y, prob, aa, bb)
                per[nm] = rk[2]
                r_ = np.array([rk[2].get(pp, (0.0, 0))[0] for pp in probs]); n_ = np.array([rk[2].get(pp, (0.0, 0))[1] for pp in probs], float)
                dp = v[bb] - v[aa]
                gs = np.zeros(len(dp))
                for k_ in (0, 1):
                    tr, te = fo[aa] != k_, fo[aa] == k_
                    s_ = float((dy[tr] * dp[tr]).sum() / max(float((dp[tr] ** 2).sum()), 1e-12))
                    gs[te] = 2 * dy[te] * s_ * dp[te] - (s_ * dp[te]) ** 2
                cell[nm] = {"rank": round(rk[0], 4), "ci95": q95((r_[Bt] * n_[Bt]).sum(1) / np.maximum(n_[Bt].sum(1), 1)),
                            "raw size gain": round(float((2 * dy * dp - dp ** 2).mean()), 5),
                            "rescaled share (diagnostic)": round(float(gs.mean() / mp), 4) if mp > 0 else None,
                            "change size / true change size": round(float(np.sqrt((dp ** 2).mean() / mp)), 4) if mp > 0 else None}
                if step == 1:  # jitter: correlation of a value's consecutive changes within a try (both spans valid and in the bin)
                    start = {int(x): i for i, x in enumerate(a)}
                    jj = np.array([i for i in np.flatnonzero(m) if int(b[i]) in start and m[start[int(b[i])]]], int)
                    kk = np.array([start[int(b[i])] for i in jj], int)
                    if len(jj) > 10:
                        d_ = v[b] - v[a]
                        cell[nm]["jitter (consecutive-change correlation)"] = round(float(np.corrcoef(d_[jj], d_[kk])[0, 1]), 4)
            for x, z in (("on", "off"), ("cross A", "off"), ("cross B", "off"), ("on", "comparator"), ("on, averaged over 768 tokens", "off, averaged over 768 tokens")):
                d0, dd, nsh = paired_shared(per[x], per[z], probs, Bt)
                cell[f"{x} minus {z}"] = {"mean": round(d0, 4), "ci95": q95(dd), "shared_problems": nsh} if nsh > 0 else {"mean": None, "shared_problems": 0}
            res[kname] = cell
            print(f"== {which} {lab} | {kname} ({cell['spans']} spans): " + "  ".join(f"{nm} {cell[nm]['rank']:+.3f}" for nm in V) +
                  f" | on minus off {cell['on minus off']}", flush=True)
        out[lab] = res
    Path(out_json).write_text(json.dumps(out, indent=1))


def main():
    mode = sys.argv[1]
    if mode == "score":
        return score(sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6])
    which, ck, out = sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    assert mode == "extract"
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lrank)
    out.mkdir(parents=True, exist_ok=True)
    R = Reader(dev=f"cuda:{lrank}")
    c = torch.load(ck, weights_only=False, map_location="cpu")
    for lo, (a, b) in zip(R.lora, c["lora"]):
        lo.A.data.copy_(a.to(lo.A.device)), lo.B.data.copy_(b.to(lo.B.device))
    pt, an = tasks(which)
    if os.environ.get("EVAL_LIMIT"):  # smoke only: the first N point tries and all references of their problems
        pt = pt[:int(os.environ["EVAL_LIMIT"])]
        keep_p = {str(k).rsplit("-", 1)[0] for k, *_ in pt}
        an = [x for x in an if x[0][0] in keep_p]
    pt, an = pt[rank::world], an[rank::world]
    t0 = time.time()
    keys, on, off = [], [], []
    with torch.no_grad():
        for n, (key, pr, rs, ts) in enumerate(pt):
            cache, pos = R.extend(pr, None), 0
            for t in ts:
                if t > pos:
                    cache, pos = R.extend(rs[pos:t], cache), t
                on.append(R.branch(cache, adapter=True).float().cpu().numpy())  # float32: half overflowed for a blown-up adapter (2026-11-20)
                off.append(R.branch(cache, adapter=False).float().cpu().numpy())  # float32: half overflowed for a blown-up adapter (2026-11-20)
                keys.append((str(key), t))
            if n % 50 == 0:
                print(f"[extract {which} {rank}] {n + 1}/{len(pt)} tries, {len(keys)} points, {(time.time() - t0) / 60:.1f} min", flush=True)
        akeys, aon, aoff = [], [], []
        for n, (key, pr, rs, T1) in enumerate(an):
            cache = R.extend(pr, None)
            if T1 > 0:
                cache = R.extend(rs[:T1], cache)
            aon.append(R.branch(cache, adapter=True).float().cpu().numpy())  # float32: half overflowed for a blown-up adapter (2026-11-20)
            aoff.append(R.branch(cache, adapter=False).float().cpu().numpy())  # float32: half overflowed for a blown-up adapter (2026-11-20)
            akeys.append(key)
    np.savez(out / f"states_{which}_{rank}.npz", keys=np.array([k for k, _ in keys], dtype=object), ts=np.array([t for _, t in keys]),
             on=np.stack(on), off=np.stack(off), akeys_p=np.array([p for p, _ in akeys], dtype=object), akeys_g=np.array([g for _, g in akeys]),
             aon=np.stack(aon), aoff=np.stack(aoff))
    print(f"[extract {which} {rank}] done: {len(keys)} points, {len(akeys)} references in {(time.time() - t0) / 60:.1f} min", flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
