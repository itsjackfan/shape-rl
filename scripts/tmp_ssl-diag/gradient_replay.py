"""Offline gradient replay (branch ssl-diag, exploratory; registered in STATE.md 2026-11-11 before it ran; the Fable
adviser's cheap stand-in for the RL kill test). Question: does a near-perfect per-token baseline make the policy gradient
less noisy than GRPO's leave-one-out baseline in this setting? A baseline leaves the expected gradient unchanged and can
only lower its variance, so this measures variance directly. If it does not lower it, step-level credit from any value
estimate cannot pay here, and the full RL kill test is not needed.

Data: the 272 Monte Carlo problems of cf-data/full (925 tries, 2 solved + 2 failed at most per problem, chosen on the
8-try outcomes; graded at 16,384 tokens); 16 states per try with 8 sampled continuations each.
Gradient of a try: g = grad_B sum_t A_t log pi(x_t | x_<t) over its response tokens, where B = the B matrices of rank-4
adapters (A random, B = 0, so the model is unchanged) on every linear layer of decoder layers 24-31: a fixed random view
of the weight gradient. Advantages per token t (the state s_t = the prompt and the first t response tokens):
  loo   A_t = y - loo                      (loo = the mean reward of the other 7 of the problem's 8 tries)
  mc    A_t = y - V(s_t)                   (V = the sampled value of the latest measured state at or before t;
                                            truncated continuations dropped; loo before the first state)
  shuf  A_t = y - V'(t)                    (control: V' from another try of the same problem, matched by relative
                                            position; a per-token baseline with no link to this try's state)
Problem gradient: G_p = sum over its tries of w g, w = (#tries of that outcome among the 8) / (#selected of that
outcome), so G_p estimates the sum over all 8 tries. Metrics per advantage: the split-half cosine of the summed gradients
of two random halves of the problems (mean over 500 random halvings, the same halvings for every advantage), the trace of
the gradient covariance across problems S, the unbiased squared mean norm |G|^2 = |mean|^2 - S / n and the noise scale
S / |G|^2 (in problems); 95% intervals for the ratios from 200 problem bootstraps (halvings drawn within each).
Kill (adviser): the mc split-half cosine less than 20% above loo's.
Usage: python gradient_replay.py D OUT   (writes OUT/gradient_replay.json and OUT/G.pt)
Shapes: P = problems, T = response tokens, Dg = adapter gradient size.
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
for p, ks in by_problem.items():  # shuffled control: each try takes the state values of another try of its problem
    for k in ks:
        others = [j for j in ks if j != k]
        partner[k] = int(rng.choice(others)) if others else k
adv = []
for k, (p, tid, y, loo, w, plen, T, ts, vs) in enumerate(tries):
    j = partner[k]
    tsj, vsj, Tj = tries[j][7], tries[j][8], tries[j][6]
    adv.append({"loo": np.full(T, y - loo), "mc": y - baseline(ts, vs, loo, T),
                "shuf": y - baseline(np.round(tsj / Tj * T).astype(int), vsj, loo, T)})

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


G = {a: torch.zeros(len(probs), Dg, device=dev) for a in ("loo", "mc", "shuf")}
t0 = time.time()
for k, (p, tid, y, loo, w, plen, T, ts, vs) in enumerate(tries):
    ids = torch.tensor([list(seqs[tid])], device=dev)
    assert ids.shape[1] == plen + T, (tid, ids.shape, plen, T)
    for a in ("loo", "mc", "shuf"):
        h = dec(input_ids=ids, use_cache=False).last_hidden_state[0, plen - 1: plen + T - 1]  # states before each response token
        tgt = ids[0, plen: plen + T]
        lp = torch.cat([checkpoint(chunk_logp, h[c: c + CHUNK], tgt[c: c + CHUNK], use_reentrant=False) for c in range(0, T, CHUNK)])
        loss = (torch.as_tensor(adv[k][a], device=dev, dtype=torch.float32) * lp).sum()
        grads = torch.autograd.grad(loss, Bs)
        G[a][p] += w * torch.cat([g.reshape(-1) for g in grads])
    if k % 50 == 0:
        log(f"{k + 1}/{len(tries)} tries, {(time.time() - t0) / 60:.1f} min")
torch.save({a: g.cpu() for a, g in G.items()}, OUT / "G.pt")
del model
torch.cuda.empty_cache()


# ---- metrics
def stats(w_p, halvings):
    """per advantage: mean split-half cosine over the halvings, S, |G|^2 (unbiased) and S / |G|^2, for problem
    weights w_p (bootstrap counts; 1 = the data)."""
    idx = np.repeat(np.arange(len(probs)), w_p)
    n = len(idx)
    out = {}
    for a, g in G.items():
        gw = g[torch.as_tensor(idx, device=dev)]
        mean = gw.mean(0)
        S = float(((gw - mean) ** 2).sum(1).sum() / (n - 1))
        G2 = float((mean ** 2).sum()) - S / n
        cos = []
        for perm in halvings(n):
            a1, a2 = gw[torch.as_tensor(perm[: n // 2], device=dev)].sum(0), gw[torch.as_tensor(perm[n // 2:], device=dev)].sum(0)
            cos.append(float(torch.nn.functional.cosine_similarity(a1, a2, dim=0)))
        out[a] = {"split_half_cos": float(np.mean(cos)), "S": S, "G2": G2, "noise_scale": S / G2 if G2 > 0 else float("inf")}
    return out


main = stats(np.ones(len(probs), int), lambda n: [np.random.default_rng(s).permutation(n) for s in range(500)])
boot = []
for b in range(200):
    w_p = np.bincount(rng.integers(len(probs), size=len(probs)), minlength=len(probs))
    r = stats(w_p, lambda n: [rng.permutation(n) for _ in range(50)])
    boot.append({a: r[a]["split_half_cos"] / r["loo"]["split_half_cos"] for a in ("mc", "shuf")} |
                {f"S_{a}": r[a]["S"] / r["loo"]["S"] for a in ("mc", "shuf")})
ci = lambda key: [float(np.percentile([x[key] for x in boot], 2.5)), float(np.percentile([x[key] for x in boot], 97.5))]
res = {"problems": len(probs), "tries": len(tries), "gradient_size": Dg, "layers": [FIRST, len(dec.layers) - 1], "rank": R, "per_advantage": main,
       "cos_ratio_mc_over_loo": main["mc"]["split_half_cos"] / main["loo"]["split_half_cos"], "cos_ratio_mc_ci95": ci("mc"),
       "cos_ratio_shuf_over_loo": main["shuf"]["split_half_cos"] / main["loo"]["split_half_cos"], "cos_ratio_shuf_ci95": ci("shuf"),
       "S_ratio_mc_over_loo": main["mc"]["S"] / main["loo"]["S"], "S_ratio_mc_ci95": ci("S_mc"),
       "S_ratio_shuf_over_loo": main["shuf"]["S"] / main["loo"]["S"], "S_ratio_shuf_ci95": ci("S_shuf")}
for a, r in main.items():
    log(f"{a}: split-half cosine {r['split_half_cos']:.4f}, S {r['S']:.4g}, |G|^2 {r['G2']:.4g}, noise scale {r['noise_scale']:.1f} problems")
log(f"mc / loo: cosine x{res['cos_ratio_mc_over_loo']:.3f} {np.round(res['cos_ratio_mc_ci95'], 3).tolist()}, "
    f"variance x{res['S_ratio_mc_over_loo']:.3f} {np.round(res['S_ratio_mc_ci95'], 3).tolist()}; "
    f"shuf / loo: cosine x{res['cos_ratio_shuf_over_loo']:.3f}, variance x{res['S_ratio_shuf_over_loo']:.3f}")
(OUT / "gradient_replay.json").write_text(json.dumps(res, indent=1))
