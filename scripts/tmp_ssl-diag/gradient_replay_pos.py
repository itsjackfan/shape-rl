"""Offline gradient replay split by position (branch ssl-diag, exploratory; registered in STATE.md 2026-11-11 before
it ran; the Fable adviser's addition). Same data, adapters (same seed, so the same random view) and per-token sampled
values as gradient_replay.py; see its header. Question: which part of the response gives the ~30% variance cut of a
near-perfect per-token baseline? If most comes from the last quarter, late credit (the model's answer belief there) is
an honest re-scoped fallback.
Per try, by linearity of the gradient in the advantages: G1 = grad sum_t log pi(x_t | x_<t) and, for the segments
[0, 0.5 T), [0.5 T, 0.75 T), [0.75 T, T), H_k = grad sum_{t in segment k} (loo - V(s_t)) log pi(x_t | x_<t). Variants:
  loo = (y - loo) G1;  mc = loo + H_0 + H_1 + H_2 (= gradient_replay's mc);  seg_k = loo + H_k (the sampled baseline
  in segment k only, leave-one-out elsewhere).
Two loss weightings: the sum over tokens (as gradient_replay.py) and the mean over each try's tokens (each try's
gradient divided by its length T). Metrics: the variance ratio S_v / S_loo across problems (200 problem bootstraps) and
the share of the full reduction that each segment gives, share_k = (1 - S_seg_k / S_loo) / (1 - S_mc / S_loo); the
Gram matrices of the per-problem gradients are saved (OUT/K_pos.pt) for later strata.
Reading: share_2 (the last quarter) >= 0.5 under the token-sum weighting means late credit can capture most of the
room; well below 0.5 means the room sits mid-response, where no label-free readout has worked.
Usage: python gradient_replay_pos.py D OUT   (writes OUT/gradient_replay_pos.json and OUT/K_pos.pt)
"""
import json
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

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
dev, FIRST, R, CHUNK = "cuda", 24, 4, 2048
log = lambda *a: print("[gr]", *a, flush=True)
torch.manual_seed(0)
rng = np.random.default_rng(0)

# ---- data: tries, outcomes, the sampled values of their 16 states
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "prompt_len", "trace_len", "reward", "t", "v_out", "states"])
v = ix.v_out.map(np.asarray)
ix["V"] = v.map(lambda x: float(x[x >= 0].mean()) if (x >= 0).any() else np.nan)
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
seqs = {}
for f in ix.states.unique():
    tr = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
    seqs.update(zip(tr.trace_id, tr.token_ids))
tries = []  # (problem index, trace id, y, loo, weight, prompt_len, T, state positions, state values)
probs = sorted(ix.prompt_id.unique())
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)  # 8 tries, graded at 16,384 tokens (-1 = cut off)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        y = float(r.reward == 1)
        assert y == y8[r.sample_idx], (pid, r.sample_idx)
        st = d[d.trace_id == r.trace_id].sort_values("t")
        tries.append((probs.index(pid), r.trace_id, y, float(np.delete(y8, r.sample_idx).mean()),
                      float((y8 == y).sum() / n_sel[int(y)]), int(r.prompt_len), int(r.trace_len), st.t.values, st.V.values))
log(f"{len(probs)} problems, {len(tries)} tries, {sum(t[6] for t in tries)} response tokens")


def baseline(t_states, V_states, loo, T):
    """[T] V(s_t): the latest measured state's value at or before t (NaN values carry the previous one); loo before."""
    out, cur, k = np.full(T, loo), loo, 0
    order = np.argsort(t_states)
    ts, vs = t_states[order], V_states[order]
    for t in range(T):
        while k < len(ts) and ts[k] <= t:
            cur = vs[k] if not np.isnan(vs[k]) else cur
            k += 1
        out[t] = cur
    return out


by_problem = {}
for k, tr in enumerate(tries):
    by_problem.setdefault(tr[0], []).append(k)
partner = {}
for p, ks in by_problem.items():  # unused here; kept so that the random draws match gradient_replay.py
    for k in ks:
        others = [j for j in ks if j != k]
        partner[k] = int(rng.choice(others)) if others else k
gap = [loo - baseline(ts, vs, loo, T) for (p, tid, y, loo, w, plen, T, ts, vs) in tries]  # loo - V(s_t) per token

# ---- model: rank-4 adapters with B = 0 on every linear layer of layers 24-31; only B gets gradients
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
log(f"adapters on {len(loras)} linear layers of layers {FIRST}-{len(dec.layers) - 1}; gradient size {Dg / 1e6:.2f}M")


def chunk_logp(h, ids):
    return torch.log_softmax(head(h).float(), -1).gather(-1, ids[:, None])[:, 0]


VARS, WTS = ("loo", "mc", "seg0", "seg1", "seg2"), ("sum", "mean")
Gacc = {(v, wt): torch.zeros(len(probs), Dg, device=dev) for v in VARS for wt in WTS}
t0 = time.time()
for k, (p, tid, y, loo, w, plen, T, ts, vs) in enumerate(tries):
    ids = torch.tensor([list(seqs[tid])], device=dev)
    assert ids.shape[1] == plen + T, (tid, ids.shape, plen, T)
    edges = [0, int(0.5 * T), int(0.75 * T), T]
    weights = [np.ones(T)] + [np.where((np.arange(T) >= edges[s]) & (np.arange(T) < edges[s + 1]), gap[k], 0.0) for s in range(3)]
    vecs = []
    for wv in weights:
        h = dec(input_ids=ids, use_cache=False).last_hidden_state[0, plen - 1: plen + T - 1]
        tgt = ids[0, plen: plen + T]
        lp = torch.cat([checkpoint(chunk_logp, h[c: c + CHUNK], tgt[c: c + CHUNK], use_reentrant=False) for c in range(0, T, CHUNK)])
        grads = torch.autograd.grad((torch.as_tensor(wv, device=dev, dtype=torch.float32) * lp).sum(), Bs)
        vecs.append(torch.cat([g.reshape(-1) for g in grads]))
    G1, H = vecs[0], vecs[1:]
    base = (y - loo) * G1
    var_vec = {"loo": base, "mc": base + H[0] + H[1] + H[2], "seg0": base + H[0], "seg1": base + H[1], "seg2": base + H[2]}
    for v in VARS:
        Gacc[(v, "sum")][p] += w * var_vec[v]
        Gacc[(v, "mean")][p] += (w / T) * var_vec[v]
    if k % 50 == 0:
        log(f"{k + 1}/{len(tries)} tries, {(time.time() - t0) / 60:.1f} min")
K = {key: (g.double() @ g.double().T).cpu().numpy() for key, g in Gacc.items()}
torch.save(K, OUT / "K_pos.pt")


def var(Kv, rows):
    k = Kv[np.ix_(rows, rows)]
    return float((np.trace(k) - k.sum() / len(rows)) / (len(rows) - 1))


all_rows = np.arange(len(probs))
boots = [rng.integers(len(probs), size=len(probs)) for _ in range(200)]
res = {"problems": len(probs), "tries": len(tries), "segments": ["0-0.5", "0.5-0.75", "0.75-1"]}
for wt in WTS:
    r = {}
    for v in VARS[1:]:
        est = var(K[(v, wt)], all_rows) / var(K[("loo", wt)], all_rows)
        bs = [var(K[(v, wt)], b) / var(K[("loo", wt)], b) for b in boots]
        r[v] = {"S_ratio": est, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    full = 1 - r["mc"]["S_ratio"]
    for s in range(3):
        r[f"seg{s}"]["share_of_full_reduction"] = (1 - r[f"seg{s}"]["S_ratio"]) / full if full > 0 else float("nan")
    res[wt] = r
    log(f"weighting {wt}: mc {r['mc']['S_ratio']:.3f} {np.round(r['mc']['ci95'], 3).tolist()}; " + "; ".join(
        f"seg{s} {r[f'seg{s}']['S_ratio']:.3f} (share {r[f'seg{s}']['share_of_full_reduction']:.2f})" for s in range(3)))
(OUT / "gradient_replay_pos.json").write_text(json.dumps(res, indent=1))
