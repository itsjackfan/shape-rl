"""Hidden states read after the belief's cue (Kaden, 2026-11-17: "try appending the belief suffix and then running the
hidden state encoder again"). At a point t of a try (prefix = the prompt and the try's first t response tokens), the cue
"\\n\\nSo the final answer is \\boxed{" is appended and the states at the cue's last token are kept, at layers 8, 16, 24
and 32 (raw decoder-layer outputs, forward hooks), i.e. where the model is about to write an answer. One try at a time:
the prefix cache is extended chunk by chunk; at each point the cache is copied and only the cue is read.
Outputs keep the formats the existing scripts read:
  train  OUT/cache_S: meta / cats / desc rows of the shard's problems (from CACHE) and index / states of the cue states
         at t = 0, D, 2D, ... <= T1 of every unflagged try of the train / val problems whose tries reached 2+ answers
         (cat_train.py and cat_forecast_check.py read it like the shared cache).
  bench  OUT: bench_meta / bench_cats / bench_desc / bench_points copied from BENCH; bench_states = cue states at the same
         points (cat_value.py reads it like cat_bench.py's folder).
  comp   OUT: one cache-like shard (meta_0 / cats_0 / desc_0 / index_0 / states_0 / done_0) of the competition problems with
         the cue states at the points of POINTS/tries_*.parquet (t = D, 2D, ... < T1; cat_value_comp.py reads it).
Usage: python cat_cue_states.py check CACHE                    (the full-precision check: the released model in float32,
         the cached chunk-by-chunk path against one full forward for the 3 longest tries of the pool's train shard 0, at
         t = 1024 and 2048, every layer within a relative difference of 1e-3; review fix approved by Kaden 2026-11-17.
         The extraction modes keep their bfloat16 check, which only catches gross errors.)
       python cat_cue_states.py anchors old BENCH OUT   |   anchors comp CACHE POINTS OUT
         (Kaden, 2026-11-17: "Yes" to reading all 8 tries' states just before their answers on the test problems): for every
         try of the old value-test problems (BENCH/bench_meta) or of the competition problems (POINTS/tries_*, metadata
         from CACHE), the ordinary state and the cue state at T1, layers 8/16/24/32 -> OUT/anchors_{old|comp}.npy
         [tries, 2 (ordinary, cue), 4, D] and .parquet (prompt_id, g, T1)
       python cat_cue_states.py recut CACHE RECUT OUT SHARD NSHARDS   (Kaden, 2026-11-17: the re-cut run): cue states at
         RECUT.t_new (cat_recut.py points) for the rows of tries [SHARD::NSHARDS] -> OUT/recut_states_S.npy, recut_index_S.parquet
       python cat_cue_states.py train CACHE OUT SHARD NSHARDS [--d 256]
       python cat_cue_states.py bench BENCH OUT
       python cat_cue_states.py comp CACHE POINTS OUT [--d 256]
"""
import argparse
import copy
import glob
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from anscat_common import CF, LAYERS, MODEL, load_tries
from shape_rl.hidden import load_model
from shape_rl.rollout import write

CUE = "\n\nSo the final answer is \\boxed{"


class Reader:
    """The released model with hooks on LAYERS; cue_states(prompt, resp, ts) -> [len(ts), len(LAYERS), D] float16."""

    def __init__(self, dtype=torch.bfloat16):
        self.dev = "cuda"
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.cue = self.tok.encode(CUE, add_special_tokens=False)
        self.model = load_model(MODEL, dtype=dtype).to(self.dev)
        dec = self.model.get_decoder()
        self.D = dec.layers[0].mlp.down_proj.weight.shape[0]
        self.cap = {}
        for k in LAYERS:
            dec.layers[k - 1].register_forward_hook(lambda m, i, o, k=k: self.cap.__setitem__(k, o[0] if isinstance(o, tuple) else o))

    @torch.no_grad()
    def _fwd(self, ids, cache):
        out = self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.past_key_values

    @torch.no_grad()
    def cue_states(self, prompt, resp, ts):
        out = np.zeros((len(ts), len(LAYERS), self.D), np.float16)
        cache, pos = self._fwd(prompt, None), 0
        for n, t in enumerate(ts):
            if t > pos:
                cache, pos = self._fwd(resp[pos:t], cache), t
            self._fwd(self.cue, copy.deepcopy(cache))
            out[n] = torch.stack([self.cap[k][0, -1] for k in LAYERS]).float().cpu().numpy().astype(np.float16)
        return out

    @torch.no_grad()
    def anchor_states(self, prompt, resp, T1):
        """-> [2, len(LAYERS), D]: the ordinary state at T1 (last token of prompt + resp[:T1]) and the cue state at T1."""
        cache = self._fwd(prompt, None)
        if T1 > 0:
            cache = self._fwd(resp[:T1], cache)
        plain = torch.stack([self.cap[k][0, -1] for k in LAYERS]).float().cpu().numpy()
        self._fwd(self.cue, copy.deepcopy(cache))
        cue = torch.stack([self.cap[k][0, -1] for k in LAYERS]).float().cpu().numpy()
        return np.stack([plain, cue]).astype(np.float16)

    @torch.no_grad()
    def check(self, prompt, resp, t, d=256, tol=0.1):
        """the cached path (chunks of d) against one full forward of prompt + resp[:t] + cue: relative difference per layer.
        A cache that dropped the recurrent state of the 24 linear-attention layers would differ by far more than 0.1."""
        t = min(t, len(resp)) // d * d
        a = self.cue_states(prompt, resp, list(range(0, t + 1, d)))[-1].astype(np.float32)
        self.model(input_ids=torch.tensor([prompt + resp[:t] + self.cue], device=self.dev), use_cache=False, logits_to_keep=1)
        b = torch.stack([self.cap[k][0, -1] for k in LAYERS]).float().cpu().numpy()
        rel = [round(float(np.linalg.norm(a[j] - b[j]) / np.linalg.norm(b[j])), 4) for j in range(len(LAYERS))]
        assert rel[LAYERS.index(16)] < tol if tol >= 0.1 else max(rel) < tol, rel
        return rel


def load_all(cache: Path):
    """original meta (with shard and row), cats (with shard and row) and description states of every shard."""
    metas, cats, descs = [], [], {}
    for mf in sorted(glob.glob(str(cache / "meta_*.parquet"))):
        s = Path(mf).stem.split("_")[1]
        metas.append(pd.read_parquet(mf).assign(shard=s))
        c = pd.read_parquet(cache / f"cats_{s}.parquet")
        cats.append(c.assign(shard=s, crow=np.arange(len(c))))
        descs[s] = np.load(cache / f"desc_{s}.npy", mmap_mode="r")
    return pd.concat(metas, ignore_index=True), pd.concat(cats, ignore_index=True), descs


def write_shard(out: Path, s, meta, cats, descs, index, states):
    out.mkdir(parents=True, exist_ok=True)
    d = np.stack([descs[r.shard][r.crow] for r in cats.itertuples()]) if len(cats) else np.zeros((0, len(LAYERS), 2560), np.float16)
    write(meta.drop(columns=["shard"]).reset_index(drop=True), out / f"meta_{s}.parquet")
    write(cats.drop(columns=["shard", "crow"]).reset_index(drop=True), out / f"cats_{s}.parquet")
    np.save(out / f"desc_{s}.npy", d)
    np.save(out / f"states_{s}.tmp.npy", states)
    (out / f"states_{s}.tmp.npy").rename(out / f"states_{s}.npy")
    write(index, out / f"index_{s}.parquet")
    (out / f"done_{s}").touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "bench", "comp", "check", "anchors", "recut"]), ap.add_argument("paths", nargs="+")
    ap.add_argument("--d", type=int, default=256)
    args = ap.parse_args()
    log = lambda *a: print(f"[cue-{args.mode}{args.paths[2] if args.mode == 'train' else ''}]", *a, flush=True)
    t0 = time.time()
    if args.mode == "recut":
        cache, rc, out, S, NS = Path(args.paths[0]), Path(args.paths[1]), Path(args.paths[2]), int(args.paths[3]), int(args.paths[4])
        out.mkdir(parents=True, exist_ok=True)
        d = pd.read_parquet(rc)
        keys = sorted(set(zip(d.prompt_id, d.g)))[S::NS]
        d = d[pd.MultiIndex.from_arrays([d.prompt_id, d.g]).isin(keys)].reset_index(drop=True)
        src = pd.concat([pd.read_parquet(f, columns=["prompt_id", "source"]) for f in glob.glob(str(cache / "meta_*.parquet"))]).drop_duplicates("prompt_id")
        tries = load_tries(list(d.prompt_id.unique()), set(src[src.prompt_id.isin(set(d.prompt_id))].source))
        R = Reader()
        st = np.zeros((len(d), len(LAYERS), R.D), np.float16)
        for n, ((p, g), grp) in enumerate(d.groupby(["prompt_id", "g"], sort=False)):
            ts = sorted(set(int(x) for x in grp.t_new))
            x = R.cue_states([int(v) for v in tries[p][1]], [int(v) for v in tries[p][2][int(g)]], ts)
            pos = {t: i for i, t in enumerate(ts)}
            st[grp.index.values] = x[[pos[int(t)] for t in grp.t_new]]
            if n % 200 == 0:
                log(f"{n + 1} tries, {(time.time() - t0) / 60:.1f} min")
        np.save(out / f"recut_states_{S}.npy", st)
        write(d, out / f"recut_index_{S}.parquet")
        return log(f"done: {len(d)} rows in {(time.time() - t0) / 60:.1f} min")
    if args.mode == "anchors":
        which = args.paths[0]
        if which == "old":
            m = pd.read_parquet(Path(args.paths[1]) / "bench_meta.parquet")
            out = Path(args.paths[2])
        else:
            cache, points, out = Path(args.paths[1]), Path(args.paths[2]), Path(args.paths[3])
            want = set(pd.concat([pd.read_parquet(f, columns=["prompt_id"]) for f in sorted(glob.glob(str(points / "tries_*.parquet")))]).prompt_id)
            m = pd.concat([x[x.prompt_id.isin(want)] for x in (pd.read_parquet(f) for f in sorted(glob.glob(str(cache / "meta_*.parquet"))))], ignore_index=True)
        out.mkdir(parents=True, exist_ok=True)
        tries = load_tries(list(m.prompt_id.unique()), set(m.source) if "source" in m else {"math", "gsm8k"})
        R = Reader()
        st = np.zeros((len(m), 2, len(LAYERS), R.D), np.float16)
        for n, r in enumerate(m.itertuples()):
            st[n] = R.anchor_states([int(v) for v in tries[r.prompt_id][1]], [int(v) for v in tries[r.prompt_id][2][int(r.g)]], int(r.T1))
            if n % 500 == 0:
                log(f"{n + 1}/{len(m)} tries, {(time.time() - t0) / 60:.1f} min")
        np.save(out / f"anchors_{which}.npy", st)
        write(m[["prompt_id", "g", "T1"]].reset_index(drop=True), out / f"anchors_{which}.parquet")
        return log(f"done: {len(m)} tries in {(time.time() - t0) / 60:.1f} min")
    if args.mode == "check":
        meta = pd.read_parquet(Path(args.paths[0]) / "meta_0.parquet")
        top = meta[meta.split == "train"].nlargest(3, "T1")
        tries = load_tries(list(top.prompt_id), set(top.source))
        R = Reader(dtype=torch.float32)
        for r in top.itertuples():
            pr, rs = [int(x) for x in tries[r.prompt_id][1]], [int(x) for x in tries[r.prompt_id][2][int(r.g)]]
            for t in (1024, 2048):
                log(f"try {r.prompt_id}/{r.g} (T1 {r.T1}), t = {t}: relative difference per layer {LAYERS}: {R.check(pr, rs, t, args.d, tol=1e-3)}")
        return log("passed: every layer within 1e-3")
    if args.mode == "train":
        cache, out, S, NS = Path(args.paths[0]), Path(args.paths[1]), int(args.paths[2]), int(args.paths[3])
        out.mkdir(parents=True, exist_ok=True)  # put OUT beside flags.parquet (cat_train.py reads OUT.parent / "flags.parquet")
        if (out / f"done_{S}").exists():
            return log("already done")
        meta, cats, descs = load_all(cache)
        fl = pd.read_parquet(cache.parent / "flags.parquet")
        bad = set(zip(fl.prompt_id, fl.g))
        ncat = meta.groupby("prompt_id").cat.transform(lambda c: len(set(c)))
        probs = sorted(meta[(ncat > 1) & meta.split.isin(["train", "val"])].prompt_id.unique())[S::NS]
        m = meta[meta.prompt_id.isin(set(probs))].reset_index(drop=True)
        c = cats[cats.prompt_id.isin(set(probs))].reset_index(drop=True)
        tries = load_tries(probs, set(m.source))
        R = Reader()
        p0 = m.iloc[int(np.argmax(m.T1.values))]
        log(f"{len(probs)} problems, {len(m)} tries; cached path check at t = 1024 (relative difference, layers {LAYERS}): "
            f"{R.check([int(x) for x in tries[p0.prompt_id][1]], [int(x) for x in tries[p0.prompt_id][2][int(p0.g)]], 1024, args.d)}")
        part = out / f"part_{S}.npz"  # progress after a preemption (requeue)
        idx, st = [], []
        if part.exists():
            z = np.load(part)
            idx, st = [tuple(x) for x in z["idx"].tolist()], [z["st"]]
            log(f"resuming after {len(set(i for i, _ in idx))} tries")
        done_tries, last = set(i for i, _ in idx), time.time()
        for i, r in enumerate(m.itertuples()):
            if (r.prompt_id, r.g) in bad or i in done_tries:
                continue
            ts = sorted(set(range(0, int(r.T1) + 1, args.d)) | {int(r.T1)})  # as the shared cache: the grid and T1
            x = R.cue_states([int(v) for v in tries[r.prompt_id][1]], [int(v) for v in tries[r.prompt_id][2][int(r.g)]], ts)
            idx += [(i, t) for t in ts]
            st.append(x)
            if i % 100 == 0:
                log(f"{i + 1}/{len(m)} tries, {len(idx)} states, {(time.time() - t0) / 60:.1f} min")
            if time.time() - last > 600:
                st = [np.concatenate(st)]
                np.savez(out / f"part_{S}.tmp.npz", idx=np.array(idx), st=st[0])
                (out / f"part_{S}.tmp.npz").rename(part)
                last = time.time()
                log(f"{i + 1}/{len(m)} tries, {len(idx)} states, {(time.time() - t0) / 60:.1f} min")
        write_shard(out, S, m, c, descs, pd.DataFrame(idx, columns=["try", "t"]), np.concatenate(st))
        part.unlink(missing_ok=True)
        log(f"done: {len(idx)} states in {(time.time() - t0) / 60:.1f} min")
    elif args.mode == "bench":
        B, out = Path(args.paths[0]), Path(args.paths[1])
        out.mkdir(parents=True, exist_ok=True)
        for f in ("bench_meta.parquet", "bench_cats.parquet", "bench_desc.npy", "bench_points.parquet", "belief.parquet"):
            shutil.copy(B / f, out / f)  # belief.parquet: the untrained belief, the reference row of the value test
        pts = pd.read_parquet(B / "bench_points.parquet")
        idx = pd.read_parquet(f"{CF}/index.parquet")
        traces = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
        traces = traces[traces.trace_id.isin(set(pts.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
        R = Reader()
        tid0 = pts.trace_id.iloc[int(np.argmax(pts.t.values))]
        ids0, plen0 = [int(x) for x in traces.loc[tid0, "token_ids"]], int(idx.loc[idx.trace_id == tid0, "prompt_len"].iloc[0])
        log(f"cached path check at t = 1024 (relative difference, layers {LAYERS}): {R.check(ids0[:plen0], ids0[plen0:], 1024)}")
        states = np.zeros((len(pts), len(LAYERS), R.D), np.float16)
        for n, (tid, g) in enumerate(pts.groupby("trace_id", sort=False)):
            plen = int(idx.loc[idx.trace_id == tid, "prompt_len"].iloc[0])
            ids = [int(x) for x in traces.loc[tid, "token_ids"]]
            g = g.sort_values("t")
            states[g.index.values] = R.cue_states(ids[:plen], ids[plen:], [int(t) for t in g.t.values])
            if n % 100 == 0:
                log(f"{n + 1} tries, {(time.time() - t0) / 60:.1f} min")
        np.save(out / "bench_states.tmp.npy", states)
        (out / "bench_states.tmp.npy").rename(out / "bench_states.npy")
        (out / "bench_done").touch()
        log(f"done: {len(pts)} states in {(time.time() - t0) / 60:.1f} min")
    else:
        cache, points, out = Path(args.paths[0]), Path(args.paths[1]), Path(args.paths[2])
        sel = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(points / "tries_*.parquet")))], ignore_index=True)
        meta, cats, descs = load_all(cache)
        probs = set(sel.prompt_id)
        m = meta[meta.prompt_id.isin(probs)].reset_index(drop=True)
        c = cats[cats.prompt_id.isin(probs)].reset_index(drop=True)
        row = {(p, int(g)): i for i, (p, g) in enumerate(zip(m.prompt_id, m.g))}
        R = Reader()
        r0 = sel.iloc[int(np.argmax(sel.T1.values))]
        log(f"cached path check at t = 1024 (relative difference, layers {LAYERS}): "
            f"{R.check([int(v) for v in r0.prompt_ids], [int(v) for v in r0.resp], 1024, args.d)}")
        idx, st = [], []
        for n, r in enumerate(sel.itertuples()):
            ts = list(range(args.d, int(r.T1), args.d))
            if not ts:
                continue
            st.append(R.cue_states([int(v) for v in r.prompt_ids], [int(v) for v in r.resp], ts))
            idx += [(row[(r.prompt_id, int(r.g))], t) for t in ts]
            if n % 50 == 0:
                log(f"{n + 1}/{len(sel)} tries, {len(idx)} states, {(time.time() - t0) / 60:.1f} min")
        write_shard(out, 0, m, c, descs, pd.DataFrame(idx, columns=["try", "t"]), np.concatenate(st))
        log(f"done: {len(idx)} states in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
