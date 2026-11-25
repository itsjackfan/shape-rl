"""Tightened supervised trunk ceiling (branch ssl-diag, exploratory CONTROL, never a method; registered in STATE.md
2026-11-11 before it ran; the adviser's fixes to value_ceiling.py, whose null on finished tries was weak evidence).
Question as before: can a trained single-pass representation of a partial try carry its value at this data size?

Changes from value_ceiling.py (everything else the same: 24-layer trunk with rank-16 adapters, linear head h on the
state before each response token, positions before 75% of the try, one problem per step, the same optimizer):
  prior   V_i(t) = sigmoid(logit(q_i) + h_i(t)) with the smoothed group mean q_i = (sum of the other 7 rewards + 0.5) / 8,
          so a lone solved or failed try (the other 7 all alike) enters training and can move (its error is large);
  data    finished tries only (a boxed answer within the 8,192-token cap) in the loss and in selection; the other
          tries still count in the prior, as GRPO counts them;
  passes  STEPS / (number of training problems), set from the first ceiling's in-sample check;
  scoring the within-problem AUROC of h, solved against failed FINISHED tries, by relative-position bin, with 1,000
          problem bootstraps (primary); the class-weighted error ratio over plain loo (GRPO's baseline) and over q;
          the same AUROC on 300 training problems (in-sample); and the value at the 16 Monte Carlo states of every
          bench try (OUT/run2/mc_states_V.npz, all tries) for the step-credit bench.
Bars (registered): ALIVE = AUROC at 25-50% >= 0.65 with lower bound >= 0.60; DEAD = point <= 0.55; between = weak.
Usage: python value_ceiling2.py D OUT STEPS   (writes OUT/run2; resumable every 100 steps; VC2_SMOKE=1: a few
problems at every stage, written to OUT/smoke2)
Shapes: T = response positions, D = hidden size.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer

from ft_common import CAP, G, H, build_trunk, load_tries, trunk_states, try_meta
from shape_rl.hidden import load_model

D, OUT, STEPS = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
SMOKE = os.environ.get("VC2_SMOKE") == "1"
RUN = OUT / ("smoke2" if SMOKE else "run2")
RUN.mkdir(parents=True, exist_ok=True)
dev, K, FRAC, BINS = "cuda", 8, 0.75, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
torch.manual_seed(0)
log = lambda *a: print("[vc2]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
rest = df[~df.index.isin(mc)]
solved = lambda p: (np.asarray(df.loc[p].sample_rewards) == 1) & (np.array([len(x) for x in df.loc[p].sample_ids]) <= CAP)
split = {s: [p for p in rest[rest.split == s].index if 0 < solved(p).mean() < 1] for s in ("train", "val", "test")}  # mixed only
if SMOKE:
    split = {"train": split["train"][:6], "val": split["val"][:2], "test": split["test"][:5]}
meta = {s: try_meta(df, split[s], tok) for s in split}
log(f"mixed problems: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}; "
    f"{STEPS / len(split['train']):.2f} passes")
seq = lambda s, i, g: [*df.loc[split[s][i]].prompt_ids, *df.loc[split[s][i]].sample_ids[g][:CAP]]
plen = lambda s, i: len(df.loc[split[s][i]].prompt_ids)
prior = lambda y, g: (np.delete(y, g).sum() + 0.5) / G  # smoothed group mean of the other 7: finite logit for lone tries
logit = lambda q: math.log(q / (1 - q))

model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
head = nn.Linear(H, 1).to(dev)
nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)
lora_params = [q for lo in loras for q in (lo.A, lo.B)]
opt = torch.optim.AdamW([{"params": lora_params, "lr": 2e-4}, {"params": list(head.parameters()), "lr": 1e-3}], weight_decay=0.0)
warm = 30
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(k, STEPS) / STEPS))))


def h_seq(ids, p, n=None):
    """-> [T] h at the states before response tokens 0..T-1 (the first n when given) of prompt length p."""
    ids = ids[: p + n] if n is not None else ids
    return head(trunk_states(dec, ids, dev)[p - 1: len(ids) - 1].float())[:, 0]


@torch.no_grad()
def val_loss():
    dec.eval()
    tot = n = 0.0
    for i in range(min(128, len(split["val"]))):
        y = meta["val"]["y"][i]
        for g in range(G):
            L = int(meta["val"]["L"][i, g])
            lo, hi = int(0.25 * L), int(FRAC * L)
            if hi <= lo or not meta["val"]["fin"][i, g]:
                continue
            z = logit(prior(y, g)) + h_seq(seq("val", i, g), plen("val", i), hi)[lo:hi]
            tot += float(F.binary_cross_entropy_with_logits(z, torch.full_like(z, float(y[g]))))
            n += 1
    dec.train()
    return tot / n


ck = RUN / "ckpt.pt"
state = {"step": 0, "best": (float("inf"), 0, None)}
if ck.exists():  # a requeued job resumes
    st = torch.load(ck, map_location="cpu", weights_only=False)
    for q, v in zip(lora_params, st["lora"]):
        q.data.copy_(v)
    head.load_state_dict(st["head"]), opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
    state = {"step": st["step"], "best": st["best"]}
    log(f"resumed at step {state['step']}")
snap = lambda: ([q.detach().cpu().clone() for q in lora_params], {k: v.cpu().clone() for k, v in head.state_dict().items()})
if state["step"] == 0:
    state["best"] = (val_loss(), 0, snap())
    log(f"step 0 validation cross-entropy (finished tries) {state['best'][0]:.4f}")
n_tr = len(split["train"])
dec.train()
last = time.time()
for step in range(state["step"], STEPS):
    i = np.random.default_rng(step // n_tr).permutation(n_tr)[step % n_tr]  # a fresh order each pass
    y, tot = meta["train"]["y"][i], 0.0
    for g in range(G):
        if not meta["train"]["fin"][i, g]:
            continue
        n = max(1, int(FRAC * int(meta["train"]["L"][i, g])))
        z = logit(prior(y, g)) + h_seq(seq("train", i, g), plen("train", i), n)
        loss = F.binary_cross_entropy_with_logits(z, torch.full_like(z, float(y[g]))) / G
        loss.backward()
        tot += float(loss)
    torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
    opt.step(), sched.step(), opt.zero_grad()
    if step % 20 == 0:
        log(f"step {step} loss {tot:.4f} lr {sched.get_last_lr()[0]:.2e}")
    if (step + 1) % (2 if SMOKE else 200) == 0 or step + 1 == STEPS:
        v = val_loss()
        if v < state["best"][0]:
            state["best"] = (v, step + 1, snap())
        log(f"step {step + 1} validation cross-entropy {v:.4f}; best {state['best'][0]:.4f} at {state['best'][1]}")
    if (step + 1) % (2 if SMOKE else 100) == 0 or step + 1 == STEPS or time.time() - last > 240:  # requeue lane: also every 4 min
        torch.save({"lora": [q.detach().cpu() for q in lora_params], "head": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step + 1, "best": state["best"]}, f"{ck}.tmp")
        os.replace(f"{ck}.tmp", ck)
        last = time.time()
with torch.no_grad():
    for q, v in zip(lora_params, state["best"][2][0]):
        q.data.copy_(v)
    head.load_state_dict(state["best"][2][1])
torch.save({"lora": state["best"][2][0], "head": state["best"][2][1], "best_step": state["best"][1]}, RUN / "adapter.pt")
log(f"best step {state['best'][1]} (validation cross-entropy {state['best'][0]:.4f})")
dec.eval()


@torch.no_grad()
def anchor_rows(s, idx, seed0):
    """8 stratified anchors per try of the problems idx of split s -> dict of arrays (p, g, fin, b, y, loo, q, h)."""
    rows = {k: [] for k in ("p", "g", "fin", "b", "y", "loo", "q", "h")}
    for i in idx:
        y, rng = meta[s]["y"][i], np.random.default_rng(seed0 + i)
        for g in range(G):
            L = int(meta[s]["L"][i, g])
            h = h_seq(seq(s, i, g), plen(s, i)).cpu().numpy()
            for t in np.minimum(((np.arange(K) + rng.random(K)) / K * L).astype(int), L - 1):
                for k, v in (("p", i), ("g", g), ("fin", bool(meta[s]["fin"][i, g])), ("b", int(np.searchsorted(BINS, t / L, side="right") - 1)),
                             ("y", float(y[g])), ("loo", float(np.delete(y, g).mean())), ("q", prior(y, g)), ("h", float(h[t]))):
                    rows[k].append(v)
    return {k: np.array(v) for k, v in rows.items()}


def auroc(A, m, nb=1000, seed=0):
    """within-problem AUROC of the try-mean h over the rows m, solved against failed; pooled pairs, problem bootstraps."""
    probs = np.unique(A["p"][m])
    cnt = np.zeros((len(probs), 2))
    for k, p in enumerate(probs):
        mm = m & (A["p"] == p)
        gs = np.unique(A["g"][mm])
        s = np.array([A["h"][mm][A["g"][mm] == g].mean() for g in gs])
        yy = np.array([A["y"][mm][A["g"][mm] == g][0] for g in gs])
        a, c = s[yy == 1], s[yy == 0]
        if len(a) and len(c):
            d = a[:, None] - c[None, :]
            cnt[k] = ((d > 0).sum() + 0.5 * (d == 0).sum(), d.size)
    if cnt[:, 1].sum() == 0:  # no problem with both a solved and a failed finished try in this bin
        return {"auroc": float("nan"), "ci95": [float("nan")] * 2, "pairs": 0}
    w = np.stack([np.bincount(np.random.default_rng(seed + j).integers(len(probs), size=len(probs)), minlength=len(probs)) for j in range(nb)])
    with np.errstate(invalid="ignore"):
        b = (w @ cnt[:, 0]) / (w @ cnt[:, 1])  # a draw without pairs gives NaN and is skipped
    return {"auroc": float(cnt[:, 0].sum() / cnt[:, 1].sum()), "ci95": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
            "pairs": int(cnt[:, 1].sum())}


def ratio(A, m, base, y8s):
    """class-weighted squared error of y - V over y - base (per problem: q * solved-class mean + (1 - q) * failed)."""
    V = 1 / (1 + np.exp(-(np.log(A["q"] / (1 - A["q"])) + A["h"])))
    E = E0 = 0.0
    for p in np.unique(A["p"][m]):
        mm = m & (A["p"] == p)
        gs = np.unique(A["g"][mm])
        e = np.array([((A["y"] - V) ** 2)[mm][A["g"][mm] == g].mean() for g in gs])
        e0 = np.array([((A["y"] - A[base]) ** 2)[mm][A["g"][mm] == g].mean() for g in gs])
        yy = np.array([A["y"][mm][A["g"][mm] == g][0] for g in gs])
        if (yy == 1).any() and (yy == 0).any():
            q = y8s[p].mean()
            E += q * e[yy == 1].mean() + (1 - q) * e[yy == 0].mean()
            E0 += q * e0[yy == 1].mean() + (1 - q) * e0[yy == 0].mean()
    return float(E / E0) if E0 > 0 else float("nan")  # NaN: no problem in the bin has both classes


out = {"best_step": state["best"][1], "val_cross_entropy_finished": state["best"][0], "passes": STEPS / n_tr}
for s, idx, seed0 in (("test", range(len(split["test"])), 10_000), ("train", range(min(3 if SMOKE else 300, n_tr)), 20_000)):
    A = anchor_rows(s, idx, seed0)
    np.savez(RUN / f"{s}_rows.npz", **A)
    out[s] = {}
    for b in range(len(BINS) - 1):
        m = A["fin"] & (A["b"] == b)
        r = {"auroc_h": auroc(A, m), "ratio_over_loo": ratio(A, m, "loo", meta[s]["y"]), "ratio_over_q": ratio(A, m, "q", meta[s]["y"])}
        out[s][f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}"] = r
        log(f"{s} finished {BINS[b]:.2f}-{BINS[b + 1]:.2f}: AUROC of h {r['auroc_h']['auroc']:.3f} {np.round(r['auroc_h']['ci95'], 3).tolist()}, "
            f"ratio over loo {r['ratio_over_loo']:.3f}, over the smoothed prior {r['ratio_over_q']:.3f}")
a = out["test"]["0.25-0.50"]["auroc_h"]
out["reading"] = "ALIVE" if (a["auroc"] >= 0.65 and a["ci95"][0] >= 0.60) else ("DEAD" if a["auroc"] <= 0.55 else "WEAK")
log(f"registered reading (test, finished tries, 25-50%): {out['reading']}")
(RUN / "value_ceiling2.json").write_text(json.dumps(out, indent=1))

# ---- the value at the 16 Monte Carlo states of every bench try (graded at 16,384 tokens; the reader at 8,192)
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "prompt_len", "t", "states"])
seqs = {}
for f in ix.states.unique():
    tr = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
    seqs.update(zip(tr.trace_id, tr.token_ids))
dump = {"trace_id": [], "t": [], "V": []}
with torch.no_grad():
    for n, (tid, d) in enumerate(ix.groupby("trace_id")):
        if SMOKE and n >= 20:
            break
        d = d.sort_values("t")
        y8 = (np.asarray(df.loc[d.prompt_id.iloc[0]].sample_rewards) == 1).astype(float)
        h = h_seq(list(seqs[tid]), int(d.prompt_len.iloc[0])).cpu().numpy()
        V = 1 / (1 + np.exp(-(logit(prior(y8, int(d.sample_idx.iloc[0]))) + h[d.t.values])))
        for k, x in (("trace_id", tid), ("t", d.t.values), ("V", V)):
            dump[k].append(x)
np.savez(RUN / "mc_states_V.npz", trace_id=np.array(dump["trace_id"]), t=np.stack(dump["t"]), V=np.stack(dump["V"]))
log(f"Monte Carlo states: values for {len(dump['trace_id'])} tries written")
