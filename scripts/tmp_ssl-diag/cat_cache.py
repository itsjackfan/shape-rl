"""The shared pass of the answer-category forecast (objective 3 of the plan agreed with Kaden on 2026-11-15; branch
ssl-diag; pool, first-answer rule and categories in anscat_common.py).

For every try of the problem pool: hidden states of the released Qwen3.5-4B (thinking off) at LAYERS (8, 16, 24, 32;
the raw output of each decoder layer, from forward hooks) at response positions t = 0, 32, 64, ... <= T1 and at T1,
where T1 = the number of response tokens before the try's first answer starts. The state at t has read response
tokens [0, t) (sequence index prompt_len - 1 + t); t = 0 is the end of the prompt. For every answer category of every
problem: the description state, i.e. the released model reads the problem's chat prompt followed by
"The final answer is \\boxed{c}" (c = the category's most frequent raw answer) and the state at its last token is kept.
One forward per sequence, no batches (bf16 results depend on the batch at isolated positions; fate_cache.py).
Usage: python cat_cache.py OUT pool              (CPU: writes OUT/pool.parquet, the problem table)
       python cat_cache.py OUT SHARD NSHARDS     (GPU: the pool problems [SHARD::NSHARDS] in (source, prompt_id) order)
  writes OUT/meta_{S}.parquet (one row per try), OUT/cats_{S}.parquet (one row per problem category), OUT/desc_{S}.npy
  ([categories, 4, D] float16, rows in cats order), OUT/index_{S}.parquet (one row per state: try row of meta, t),
  OUT/states_{S}.npy ([states, 4, D] float16), OUT/done_{S}; resumes after a preemption (progress_{S}.json).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from anscat_common import CAP, DESC, LAYERS, MODEL, load_tries, pool, try_meta
from shape_rl.hidden import load_model
from shape_rl.rollout import write

OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
if sys.argv[2] == "pool":
    pool(log=lambda *a: print("[pool]", *a, flush=True)).to_parquet(OUT / "pool.parquet")
    sys.exit()
SHARD, NSH, STRIDE = int(sys.argv[2]), int(sys.argv[3]), 32
log = lambda *a: print(f"[cat{SHARD}]", *a, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)

# ---- tries of this shard, first answers, categories (CPU; written once, read back after a preemption)
P = pd.read_parquet(OUT / "pool.parquet")
P = P[P.out == ""].sort_values(["source", "prompt_id"]).iloc[SHARD::NSH]
tries = load_tries(P.prompt_id, set(P.source))
log(f"{len(P)} problems ({P.source.value_counts().to_dict()}), tries found for {len(tries)}")
mf, cf = OUT / f"meta_{SHARD}.parquet", OUT / f"cats_{SHARD}.parquet"
if mf.exists() and cf.exists():
    meta, cats = pd.read_parquet(mf), pd.read_parquet(cf)
    log("meta read back")
else:
    t0 = time.time()
    meta, cats = try_meta(tok, P, tries, log=log)
    write(meta, mf), write(cats, cf)
    log(f"meta in {(time.time() - t0) / 60:.1f} min: {len(meta)} tries, {len(cats)} categories; first answer correct "
        f"{meta.y1.mean():.3f}; no answer {1 - meta.has_box.mean():.4f}; mean tokens to the first answer {meta.T1.mean():.0f}")
if (OUT / f"done_{SHARD}").exists():
    log("already done")
    sys.exit()

# ---- model with hooks on LAYERS
dev = "cuda"
model = load_model(MODEL).to(dev)
dec = model.get_decoder()
D = dec.layers[0].mlp.down_proj.weight.shape[0]
cap = {}
for k in LAYERS:  # the output of decoder layer k (1-based) = hidden_states[k]
    dec.layers[k - 1].register_forward_hook(lambda m, i, o, k=k: cap.__setitem__(k, o[0] if isinstance(o, tuple) else o))
log(f"GPU {torch.cuda.get_device_name(0)}, {torch.cuda.get_device_properties(0).total_memory / 2 ** 30:.0f} GB")


@torch.no_grad()
def forward(seq, check=False):
    """seq: int32 array -> [len, len(LAYERS), D] states (one sequence, no padding)."""
    out = model(input_ids=torch.from_numpy(seq.astype(np.int64))[None].to(dev), use_cache=False, output_hidden_states=check, logits_to_keep=1)
    x = torch.stack([cap[k][0] for k in LAYERS], 1)
    if check:  # the hooks equal output_hidden_states below the last layer
        diff = [float((x[:, j].float() - out.hidden_states[k][0].float()).abs().max()) for j, k in enumerate(LAYERS[:-1])]
        assert all(d < 1e-2 * float(x.float().abs().max()) for d in diff), diff
        log(f"hooks equal output_hidden_states (largest differences {np.round(diff, 4).tolist()})")
    return x


# ---- description states (quick; first)
df_ = OUT / f"desc_{SHARD}.npy"
if not df_.exists():
    t0 = time.time()
    d = np.zeros((len(cats), len(LAYERS), D), np.float16)
    for n, r in enumerate(cats.itertuples()):
        ids = np.concatenate([tries[r.prompt_id][1], np.asarray(tok(DESC.format(c=r.text), add_special_tokens=False).input_ids, np.int32)])
        d[n] = forward(ids, check=n == 0)[-1].float().cpu().numpy().astype(np.float16)
    np.save(df_.with_suffix(".tmp.npy"), d)
    df_.with_suffix(".tmp.npy").rename(df_)
    log(f"{len(cats)} description states in {(time.time() - t0) / 60:.1f} min")

# ---- try states
grid = lambda T1: sorted(set(range(0, T1 + 1, STRIDE)) | {T1})
order = np.argsort(-(meta.plen + meta.T1).values, kind="stable")  # longest first
grids = {int(i): grid(int(meta.T1.iloc[i])) for i in order}
index = pd.DataFrame([(int(i), t) for i in order for t in grids[int(i)]], columns=["try", "t"])
offset = np.concatenate([[0], np.cumsum([len(grids[int(i)]) for i in order])])
log(f"{len(index)} states of {len(order)} tries; {int((meta.plen + meta.T1).sum()) / 1e6:.1f}M tokens to read")
sf, pf = OUT / f"states_{SHARD}.npy", OUT / f"progress_{SHARD}.json"
n = json.loads(pf.read_text())["tries"] if pf.exists() and sf.exists() else 0
mm = np.lib.format.open_memmap(sf, mode="r+" if n else "w+", dtype=np.float16, shape=(len(index), len(LAYERS), D))
log("resuming after %d tries" % n if n else "fresh start")
t0 = last = time.time()
while n < len(order):
    i = int(order[n])
    r = meta.iloc[i]
    seq = np.concatenate([tries[r.prompt_id][1], tries[r.prompt_id][2][int(r.g)][: int(r.T1)]])
    x = forward(seq)
    pos = torch.tensor(grids[i], device=dev) + int(r.plen) - 1
    mm[offset[n]: offset[n + 1]] = x[pos].float().cpu().numpy().astype(np.float16)
    n += 1
    if time.time() - last > 120 or n == len(order):
        mm.flush()
        pf.write_text(json.dumps({"tries": n}))
        last = time.time()
        log(f"{n}/{len(order)} tries, {(time.time() - t0) / 60:.1f} min")
mm.flush()
write(index, OUT / f"index_{SHARD}.parquet")
(OUT / f"done_{SHARD}").touch()
log(f"done: {len(index)} states in {(time.time() - t0) / 60:.1f} min")
