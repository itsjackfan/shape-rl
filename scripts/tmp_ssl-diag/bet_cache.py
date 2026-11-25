"""Scoring cache of the last test of the bet (branch ssl-diag, 2026-11-12; see bet_common.py and bet_train.py).
python bet_cache.py ARM FOLD OUT WHICH   WHICH heldout: the problems of the other fold (the model never saw them);
                                         WHICH insample: the 150 marked training problems of FOLD (the fit diagnostic)
Writes OUT/{WHICH}_{ARM}_f{FOLD}/ in the fate cache's format, as shard FOLD: meta_{FOLD}.parquet (one row per try;
prompt_id = "<set>:<prompt id>", group = the near-duplicate component), index_{FOLD}.parquet (try, t),
states_{FOLD}.npy [states, 3, D] float16, done_{FOLD}. Positions: GRID where the try has not started its first answer.
Slots: 0 the arm's own space (bet: the projection, zero-padded to D; twin: the score in coordinate 0), 1 the adapted
layer-24 state, 2 the frozen layer-24 state copied from the fate cache (the input of the frozen comparators).
The forward is the training's: one try at a time, the response cut at min(T1, CAPT).
Check: with the adapters off, the first 6 tries' states equal the frozen copies (median cosine above 0.999).
heldout also links its files into OUT/heldout_{ARM}_pooled/ (both folds: every problem read by the model that did not
train on it).
BET_SMOKE=1: the smoke adapter (OUT/smoke_{ARM}) on its own 30 problems, written to OUT/smoke_{ARM}_cache/.
Shapes: K = positions of GRID, D = hidden size.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from bet_common import DPROJ, GRID, GRID_A, SETS, load_tries
from ft_common import H, build_trunk, set_adapters, trunk_states
from shape_rl.hidden import load_model

ARM, FOLD, OUT, WHICH = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
SMOKE = os.environ.get("BET_SMOKE") == "1"  # the smoke adapter on its own 30 problems: the cache and the chart end to end
R, RUN = Path(os.environ["O"]), OUT / (f"smoke_{ARM}_cache" if SMOKE else f"{WHICH}_{ARM}_f{FOLD}")
RUN.mkdir(parents=True, exist_ok=True)
log = lambda *a: print(f"[cache {ARM}{FOLD} {WHICH}]", *a, flush=True)
dev = "cuda"
tr = load_tries(OUT)
sel = (tr[tr.smoke] if SMOKE else tr[tr.fold == 1 - FOLD] if WHICH == "heldout" else tr[(tr.fold == FOLD) & tr.insample]).sort_values(["pid", "g"]).reset_index(drop=True)
k = (sel.T1.values[:, None] >= GRID_A[None, :]).sum(1)  # positions present per try (GRID ascending)
index = pd.DataFrame([(i, int(t)) for i in range(len(sel)) for t in GRID[: k[i]]], columns=["try", "t"])
off = np.concatenate([[0], np.cumsum(k)])
meta = sel[["pid", "g", "set", "level", "type", "comp", "T1", "E", "has_box", "y1", "plen", "answer", "ans"]].rename(columns={"pid": "prompt_id", "comp": "group"})
log(f"{sel.pid.nunique()} problems, {len(sel)} tries, {len(index)} states")

# ---- the frozen copies (layer 24 = slot 1 of the fate cache), read shard by shard in file order
frozen = np.zeros((len(index), H), np.float16)
want = index.assign(set=sel["set"].to_numpy(dtype=object)[index["try"].values], shard=sel.shard.values[index["try"].values],
                    ctry=sel["try"].values[index["try"].values], row=np.arange(len(index)))
for (s, sh), d in want.groupby(["set", "shard"]):
    cache = R / SETS[s][0]
    ix = pd.read_parquet(cache / f"index_{sh}.parquet").reset_index().rename(columns={"index": "srow", "try": "ctry"})
    m = d.merge(ix, on=["ctry", "t"]).sort_values("srow")
    assert len(m) == len(d), (s, sh, len(m), len(d))
    frozen[m.row.values] = np.asarray(np.load(cache / f"states_{sh}.npy", mmap_mode="r")[m.srow.values, 1])
log("frozen layer-24 states copied from the fate caches")

model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
ad = torch.load(OUT / (f"smoke_{ARM}" if SMOKE else f"{ARM}_f{FOLD}") / "adapter.pt", map_location="cpu", weights_only=False)
assert ad["arm"] == ARM and ad["fold"] == FOLD
params = [q for lo in loras for q in (lo.A, lo.B)]
assert len(params) == len(ad["lora"])
for q, v in zip(params, ad["lora"]):
    q.data.copy_(v)
head = (nn.Linear(H, DPROJ, bias=False) if ARM == "bet" else nn.Linear(H, 1)).to(dev)
head.load_state_dict(ad["head"])
dec.eval()
rms = lambda h: h / h.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)
seq = lambda i: np.concatenate([sel.prompt_ids.iloc[i], sel.resp_ids.iloc[i]]).astype(np.int64)
pos = lambda i: torch.as_tensor(GRID_A[: k[i]] + int(sel.plen.iloc[i]) - 1, device=dev)

with torch.no_grad():
    set_adapters(loras, False)
    cos = torch.cat([torch.nn.functional.cosine_similarity(trunk_states(dec, seq(i), dev)[pos(i)].float(),
                                                            torch.from_numpy(frozen[off[i]: off[i + 1]].astype(np.float32)).to(dev), dim=-1).cpu()
                     for i in np.flatnonzero(k > 0)[:6]])
    log(f"adapters off against the frozen copies, {len(cos)} states: cosine median {float(cos.median()):.5f}, minimum {float(cos.min()):.4f}, "
        f"share below 0.99 {float((cos < 0.99).float().mean()):.3f}")
    assert float(cos.median()) > 0.999 and float((cos < 0.95).float().mean()) <= 0.05
    set_adapters(loras, True)
    mm = np.lib.format.open_memmap(RUN / f"states_{FOLD}.npy", mode="w+", dtype=np.float16, shape=(len(index), 3, H))
    for i in range(len(sel)):
        if k[i] == 0:
            continue
        h = trunk_states(dec, seq(i), dev)[pos(i)].float()  # [k, D]
        z = head(rms(h))
        mm[off[i]: off[i + 1], 0] = torch.nn.functional.pad(z, (0, H - z.shape[1])).cpu().numpy().astype(np.float16)
        mm[off[i]: off[i + 1], 1] = h.cpu().numpy().astype(np.float16)
        if i % 1000 == 0:
            log(f"try {i} of {len(sel)}")
    mm[:, 2] = frozen
    mm.flush()
meta.to_parquet(RUN / f"meta_{FOLD}.parquet")
index.to_parquet(RUN / f"index_{FOLD}.parquet")
(RUN / f"done_{FOLD}").touch()
if WHICH == "heldout" and not SMOKE:
    pooled = OUT / f"heldout_{ARM}_pooled"
    pooled.mkdir(exist_ok=True)
    for f in (f"meta_{FOLD}.parquet", f"index_{FOLD}.parquet", f"states_{FOLD}.npy", f"done_{FOLD}"):
        if (pooled / f).is_symlink() or (pooled / f).exists():
            (pooled / f).unlink()
        (pooled / f).symlink_to(RUN / f)
log(f"wrote {RUN} (adapter of step {ad['best_step']}, {ad['passes']} passes)")
