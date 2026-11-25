"""Per-segment policy-gradient sketches for the step-credit bench (branch ssl-diag, exploratory; registered in
STATE.md 2026-11-11 before it ran; design checked with the adviser).

Data, adapters and random view as gradient_replay.py (same seed and creation order, so the same A matrices): the 272
Monte Carlo problems of cf-data/full, 925 tries, rank-4 B adapters (B = 0, so the model is unchanged) on every linear
layer of decoder layers 24-31.
A try with response tokens r_0..r_{T-1} and measured states at t_1 < ... < t_16 has 17 segments: segment 0 = [0, t_1),
segment k = [t_k, t_{k+1}), segment 16 = [t_16, T). Per segment, h_k = grad_B sum_{t in segment k} log pi(r_t | s_t).
Any advantage that is constant on each segment gives the try gradient sum_k A_k h_k (linearity), so step_bench.py
scores any value estimate afterwards without a GPU. The forward runs on the prefix through the end of segment k only
(causal: the same states as on the full sequence), and the output head only on the segment's tokens.
Storage: each h_k as a CountSketch with M = 2^16 buckets (bucket and sign of each coordinate fixed by seed 1): inner
products are unbiased, with a relative error of about (2 / M)^0.5 on a squared norm.
Check: on the first 3 tries of each shard, the sketch of the full-response gradient (one forward on the whole
sequence, as gradient_replay.py) against the sum of the 17 segment sketches (relative difference; bf16, so about 1e-3).
Usage: python step_bench_grads.py D OUT SHARD NSHARDS   (writes OUT/sketch_{SHARD}.pt; resumes from a partial file)
Shapes: K = 17 segments, M = sketch size, Dg = adapter gradient size.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from ft_common import LoRA
from shape_rl.hidden import load_model

D, OUT, SHARD, NSH = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
dev, FIRST, R, CHUNK, M, K = "cuda", 24, 4, 2048, 2 ** 16, 17
log = lambda *a: print(f"[sb{SHARD}]", *a, flush=True)
torch.manual_seed(0)  # before any CUDA draw, as gradient_replay.py: the A matrices below are the same

ix = pd.read_parquet(D / "index.parquet", columns=["trace_id", "prompt_len", "trace_len", "t", "states"])
seqs = {}
for f in ix.states.unique():
    tr = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
    seqs.update(zip(tr.trace_id, tr.token_ids))
tries = []  # (trace id, prompt_len, T, segment edges [K + 1])
for tid, d in ix.groupby("trace_id"):
    T = int(d.trace_len.iloc[0])
    e = np.concatenate([[0], np.sort(d.t.values), [T]]).astype(int)
    assert len(e) == K + 1 and (np.diff(e) > 0).all(), tid
    tries.append((tid, int(d.prompt_len.iloc[0]), T, e))
cost = np.array([K * plen + e[1:].sum() for _, plen, _, e in tries])  # tokens forwarded per try
mine = [tries[i] for i in np.argsort(-cost, kind="stable")[SHARD::NSH]]
log(f"{len(mine)} of {len(tries)} tries; {cost[np.argsort(-cost, kind='stable')[SHARD::NSH]].sum() / 1e6:.1f}M tokens forwarded")

model = load_model("Qwen/Qwen3.5-4B").to(dev)
for q in model.parameters():
    q.requires_grad_(False)
dec = model.get_decoder()
loras = []
for layer in dec.layers[FIRST:]:
    for _, mod in list(layer.named_modules()):
        for cname, child in list(mod.named_children()):
            if isinstance(child, nn.Linear):
                lo = LoRA(child, R)
                lo.A.requires_grad_(False)
                setattr(mod, cname, lo)
                loras.append(lo)
Bs = [lo.B for lo in loras]
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
dec.train()  # checkpointing acts in train mode only; the model has no dropout
Dg = sum(b.numel() for b in Bs)
head = model.get_output_embeddings()
gen = torch.Generator().manual_seed(1)
bucket = torch.randint(0, M, (Dg,), generator=gen).to(dev)
sign = (torch.randint(0, 2, (Dg,), generator=gen) * 2 - 1).float().to(dev)
log(f"adapters on {len(loras)} linear layers; gradient size {Dg / 1e6:.2f}M; sketch size {M}")


def sketch(grads):
    return torch.zeros(M, device=dev).index_add_(0, bucket, sign * torch.cat([g.reshape(-1) for g in grads]).float())


def chunk_logp(h, ids):
    return torch.log_softmax(head(h).float(), -1).gather(-1, ids[:, None])[:, 0]


def seg_grad(ids, plen, a, b):
    """grad_B sum_{t in [a, b)} log pi(r_t | s_t), from a forward on the prompt and the first b response tokens."""
    h = dec(input_ids=ids[:, : plen + b], use_cache=False).last_hidden_state[0, plen - 1 + a: plen - 1 + b]
    tgt = ids[0, plen + a: plen + b]
    lp = torch.cat([checkpoint(chunk_logp, h[c: c + CHUNK], tgt[c: c + CHUNK], use_reentrant=False) for c in range(0, b - a, CHUNK)])
    return torch.autograd.grad(lp.sum(), Bs)


part = OUT / f"sketch_{SHARD}.partial.pt"
done = torch.load(part, weights_only=False) if part.exists() else {}
log(f"resuming with {len(done)} tries done" if done else "fresh start")
t0 = last = time.time()
for n, (tid, plen, T, e) in enumerate(mine):
    if tid in done:
        continue
    ids = torch.tensor([list(seqs[tid])], device=dev)
    assert ids.shape[1] == plen + T, (tid, ids.shape, plen, T)
    H = torch.stack([sketch(seg_grad(ids, plen, int(e[k]), int(e[k + 1]))) for k in range(K)]).cpu()
    if n < 3:
        full = sketch(seg_grad(ids, plen, 0, T)).cpu()
        log(f"check {tid} (T {T}): |full - sum of segments| / |full| = {float((full - H.sum(0)).norm() / full.norm()):.2e}")
    done[tid] = {"H": H, "edges": e, "T": T}
    if time.time() - last > 180:  # requeue partition: save often (a preemption loses the work since the last save)
        torch.save(done, f"{part}.tmp")
        os.replace(f"{part}.tmp", part)
        last = time.time()
    if n % 25 == 0:
        log(f"{n + 1}/{len(mine)} tries, {(time.time() - t0) / 60:.1f} min")
torch.save(done, OUT / f"sketch_{SHARD}.pt")
part.unlink(missing_ok=True)
log(f"done: {len(done)} tries in {(time.time() - t0) / 60:.1f} min")
