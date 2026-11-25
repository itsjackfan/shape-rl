"""States of the 272 value-test problems for the answer-category forecast (plan agreed with Kaden on 2026-11-15; branch
ssl-diag). The value test's labels are cf-data/full/index.parquet: 925 tries of 272 problems (GSM8K and MATH), 16
measured points per try (8 picked by entropy, 8 at random), 8 continuations per point graded by the LAST boxed answer
at 16,384 tokens (their text was not stored, so they cannot be regraded by the first-answer rule).
Writes, for the forecast and the value heads:
  - meta / cats / desc as cat_cache.py, for all 8 stored tries of the 272 problems (first answers, answer categories,
    description states), so the forecast at a measured point can use the other tries' categories;
  - the states at LAYERS (8, 16, 24, 32) of each of the 925 measured tries at every measured point (the state that has
    read response tokens [0, t): sequence index pos - 1), at t = 0, and at the try's first answer T1 (if inside the
    stored text).
Usage: python cat_bench.py OUT     (one GPU; resumable by parts)
  writes OUT/bench_meta.parquet, OUT/bench_cats.parquet, OUT/bench_desc.npy, OUT/bench_points.parquet (one row per
  saved state: trace_id, t, kind = entropy / random / start / first_answer, and the index row it came from or -1),
  OUT/bench_states.npy ([states, 4, D] float16), OUT/bench_done
"""
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from anscat_common import CF, DESC, LAYERS, MODEL, first_answer, load_tries, try_meta
from shape_rl.hidden import load_model
from shape_rl.rollout import write

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
log = lambda *a: print("[bench]", *a, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
idx = pd.read_parquet(f"{CF}/index.parquet")
probs = idx.drop_duplicates("prompt_id")[["prompt_id", "source", "split"]].assign(level="", group=-1)
tries = load_tries(probs.prompt_id, {"math", "gsm8k"})
log(f"{len(probs)} problems, tries found for {len(tries)}; {idx.trace_id.nunique()} measured tries, {len(idx)} measured points")
mf, cf = OUT / "bench_meta.parquet", OUT / "bench_cats.parquet"
if mf.exists() and cf.exists():
    meta, cats = pd.read_parquet(mf), pd.read_parquet(cf)
else:
    meta, cats = try_meta(tok, probs, tries, log=log)
    write(meta, mf), write(cats, cf)
log(f"first answer correct {meta.y1.mean():.3f}; categories {len(cats)}")
if (OUT / "bench_done").exists():
    log("already done")
    sys.exit()

traces = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
traces = traces[traces.trace_id.isin(set(idx.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
pts = []
for tid, g in idx.groupby("trace_id", sort=True):
    plen = int(g.prompt_len.iloc[0])
    ids = np.asarray(traces.loc[tid, "token_ids"], np.int32)
    resp = ids[plen:].tolist()
    T1 = first_answer(tok, resp)[0]
    for r in g.itertuples():
        pts.append(dict(trace_id=tid, t=int(r.t), kind=r.kind, row=int(r.Index), T1=int(T1)))
    pts.append(dict(trace_id=tid, t=0, kind="start", row=-1, T1=int(T1)))
    if T1 < len(resp):
        pts.append(dict(trace_id=tid, t=int(T1), kind="first_answer", row=-1, T1=int(T1)))
pts = pd.DataFrame(pts)
log(f"{len(pts)} states to save; measured points after the first answer: {int(((pts.row >= 0) & (pts.t > pts.T1)).sum())} of {int((pts.row >= 0).sum())}")

dev = "cuda"
model = load_model(MODEL).to(dev)
dec = model.get_decoder()
D = dec.layers[0].mlp.down_proj.weight.shape[0]
cap = {}
for k in LAYERS:
    dec.layers[k - 1].register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o))


@torch.no_grad()
def forward(seq):
    model(input_ids=torch.from_numpy(seq.astype(np.int64))[None].to(dev), use_cache=False, logits_to_keep=1)
    return torch.stack([cap[k][0] for k in LAYERS], 1)


t0 = time.time()
desc = np.zeros((len(cats), len(LAYERS), D), np.float16)
for n, r in enumerate(cats.itertuples()):
    ids = np.concatenate([tries[r.prompt_id][1], np.asarray(tok(DESC.format(c=r.text), add_special_tokens=False).input_ids, np.int32)])
    desc[n] = forward(ids)[-1].float().cpu().numpy().astype(np.float16)
np.save(OUT / "bench_desc.tmp.npy", desc)
(OUT / "bench_desc.tmp.npy").rename(OUT / "bench_desc.npy")
log(f"{len(cats)} description states in {(time.time() - t0) / 60:.1f} min")
states = np.zeros((len(pts), len(LAYERS), D), np.float16)
for n, (tid, g) in enumerate(pts.groupby("trace_id", sort=False)):
    plen = int(idx.loc[idx.trace_id == tid, "prompt_len"].iloc[0])
    ids = np.asarray(traces.loc[tid, "token_ids"], np.int32)[: plen + int(g.t.max())]
    x = forward(ids)
    states[g.index.values] = x[torch.tensor(g.t.values + plen - 1, device=dev)].float().cpu().numpy().astype(np.float16)
    if n % 100 == 0:
        log(f"{n} tries, {(time.time() - t0) / 60:.1f} min")
np.save(OUT / "bench_states.tmp.npy", states)
(OUT / "bench_states.tmp.npy").rename(OUT / "bench_states.npy")
write(pts, OUT / "bench_points.parquet")
(OUT / "bench_done").touch()
log(f"done: {len(pts)} states in {(time.time() - t0) / 60:.1f} min")
