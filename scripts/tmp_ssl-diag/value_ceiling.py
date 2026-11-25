"""Supervised trunk ceiling for the mid-response value (branch ssl-diag, exploratory CONTROL, never a method; registered
in STATE.md 2026-11-11 before it ran; the Fable adviser's second step). Question: can ANY trained single-pass
representation of a partial try carry its value at this data size? If not, no self-supervised objective on the trunk
can either, and the mid-response value is reachable only by running the computation (continuations).

Model: the 24-layer trunk with rank-16 adapters on every linear layer (ft_common) and a linear head h on the state before
each response token (zero at the start). Prediction: V_i(t) = sigmoid(logit(loo_i) + h_i(t)), loo_i = the plain mean of
the other 7 tries' rewards, the group prior every readout here starts from.
Training: the mixed train-split problems (Monte Carlo problems excluded), graded at 8,192 tokens; one problem per step,
its 8 tries one at a time; binary cross-entropy of V_i(t) against the try's reward at every position t before 75% of the
try's length (the decisive bins are 25-75%); weight 1/8 per try, which equals the class weighting of the score.
Selection: the lowest cross-entropy at 25-75% on 64 mixed val-split problems, every 200 steps.
Score: the 327 mixed fresh test-split problems (as in incontext_credit.py): class-weighted squared-error ratio of y - V
over y - loo per relative-position bin, 8 stratified anchors per try (bins past 75% extrapolate the training range);
V with the trained scale and with one cross-fitted scale beta per bin; 200 problem bootstraps; within-problem AUROC of h.
Bar (adviser): <= 0.90 at 25-50% on finished tries.
Usage: python value_ceiling.py D OUT STEPS   (VC_SMOKE=1: a few steps on a few problems; writes OUT/run or OUT/smoke)
Shapes: T = response positions, D = hidden size.
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer

from ft_common import CAP, G, H, build_trunk, load_tries, trunk_states, try_meta
from shape_rl.hidden import load_model

D, OUT, STEPS = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
SMOKE = os.environ.get("VC_SMOKE") == "1"
RUN = OUT / ("smoke" if SMOKE else "run")
RUN.mkdir(parents=True, exist_ok=True)
dev, K, FRAC, BINS = "cuda", 8, 0.75, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
torch.manual_seed(0)
log = lambda *a: print("[vc]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
rest = df[~df.index.isin(mc)]
solved = lambda p: (np.asarray(df.loc[p].sample_rewards) == 1) & (np.array([len(x) for x in df.loc[p].sample_ids]) <= CAP)
split = {s: [p for p in rest[rest.split == s].index if 0 < solved(p).mean() < 1] for s in ("train", "val", "test")}  # mixed only
if SMOKE:
    split = {"train": split["train"][:6], "val": split["val"][:2], "test": split["test"][:5]}
meta = {s: try_meta(df, split[s], tok) for s in split}
mix = {s: list(range(len(split[s]))) for s in split}
log(f"mixed problems: train {len(mix['train'])}, val {len(mix['val'])}, test {len(mix['test'])}")
seq = lambda s, i, g: [*df.loc[split[s][i]].prompt_ids, *df.loc[split[s][i]].sample_ids[g][:CAP]]
plen = lambda s, i: len(df.loc[split[s][i]].prompt_ids)
loo_of = lambda y, g: float(np.delete(y, g).mean())
loo_logit = lambda y, g: math.log(loo_of(y, g) / (1 - loo_of(y, g)))  # only for 0 < loo < 1: a lone solved or failed try
# keeps V = loo (the logit form cannot move it), as in incontext_credit.py, and is left out of training

model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
head = nn.Linear(H, 1).to(dev)
nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)
lora_params = [q for lo in loras for q in (lo.A, lo.B)]
opt = torch.optim.AdamW([{"params": lora_params, "lr": 2e-4}, {"params": list(head.parameters()), "lr": 1e-3}], weight_decay=0.0)
warm = 30
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(k, STEPS) / STEPS))))


def h_of(s, i, g, n=None):
    """-> [T] h at the states before response tokens 0..T-1 (the first n tokens when n is given)."""
    ids = seq(s, i, g)
    ids = ids[: plen(s, i) + n] if n is not None else ids
    return head(trunk_states(dec, ids, dev)[plen(s, i) - 1: len(ids) - 1].float())[:, 0]


@torch.no_grad()
def val_loss():
    dec.eval()
    tot = n = 0.0
    for i in mix["val"][:64]:
        y = meta["val"]["y"][i]
        for g in range(G):
            L = int(meta["val"]["L"][i, g])
            lo, hi = int(0.25 * L), int(FRAC * L)
            if hi <= lo or loo_of(y, g) in (0.0, 1.0):
                continue
            z = loo_logit(y, g) + h_of("val", i, g, hi)[lo:hi]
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
    log(f"step 0 validation cross-entropy {state['best'][0]:.4f}")
n_tr = len(mix["train"])
dec.train()
for step in range(state["step"], STEPS):
    i = mix["train"][np.random.default_rng(step // n_tr).permutation(n_tr)[step % n_tr]]  # a fresh order each pass
    y, tot = meta["train"]["y"][i], 0.0
    for g in range(G):
        if loo_of(y, g) in (0.0, 1.0):
            continue
        n = max(1, int(FRAC * int(meta["train"]["L"][i, g])))
        z = loo_logit(y, g) + h_of("train", i, g, n)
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
    if (step + 1) % (2 if SMOKE else 100) == 0 or step + 1 == STEPS:
        torch.save({"lora": [q.detach().cpu() for q in lora_params], "head": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step + 1, "best": state["best"]}, ck)
with torch.no_grad():
    for q, v in zip(lora_params, state["best"][2][0]):
        q.data.copy_(v)
    head.load_state_dict(state["best"][2][1])
torch.save({"lora": state["best"][2][0], "head": state["best"][2][1], "best_step": state["best"][1]}, RUN / "adapter.pt")
log(f"best step {state['best'][1]} (validation cross-entropy {state['best'][0]:.4f})")

# ---- score on the held-out fresh problems
dec.eval()
rows = {k: [] for k in ("p", "g", "fin", "b", "y", "loo", "h")}
with torch.no_grad():
    for i in mix["test"]:
        y, rng = meta["test"]["y"][i], np.random.default_rng(10_000 + i)
        for g in range(G):
            L = int(meta["test"]["L"][i, g])
            h = h_of("test", i, g).cpu().numpy()
            for t in np.minimum(((np.arange(K) + rng.random(K)) / K * L).astype(int), L - 1):
                for k, v in (("p", i), ("g", g), ("fin", bool(meta["test"]["fin"][i, g])), ("b", int(np.searchsorted(BINS, t / L, side="right") - 1)),
                             ("y", float(y[g])), ("loo", float(np.delete(y, g).mean())), ("h", float(h[t]))):
                    rows[k].append(v)
A = {k: np.array(v) for k, v in rows.items()}
np.savez(RUN / "test_rows.npz", **A)
probs = np.array(sorted(set(A["p"].tolist())))
pix = np.searchsorted(probs, A["p"])
tid = pix * G + A["g"]
with np.errstate(divide="ignore"):
    logit = np.log(A["loo"] / (1 - A["loo"]))  # +-inf for a lone try: sigmoid(+-inf + beta h) = loo exactly
grid = np.concatenate([[0.0], np.geomspace(1e-2, 10, 31)])


def per_problem(err, m):
    """class-weighted error per problem from per-anchor errors on mask m (NaN where a class is missing)."""
    n = np.bincount(tid[m], minlength=len(probs) * G)
    e = (np.bincount(tid[m], err, minlength=len(probs) * G) / np.maximum(n, 1)).reshape(-1, G)
    yt = (np.bincount(tid[m], A["y"][m], minlength=len(probs) * G) / np.maximum(n, 1)).reshape(-1, G)
    q = np.array([meta["test"]["y"][p].mean() for p in probs])
    n = n.reshape(-1, G)
    s1, s0 = (n > 0) & (yt == 1), (n > 0) & (yt == 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        E = q * (e * s1).sum(1) / s1.sum(1) + (1 - q) * (e * s0).sum(1) / s0.sum(1)
    return np.where(s1.any(1) & s0.any(1), E, np.nan)


def ratio(Ep, E0p, w):
    ok = ~np.isnan(E0p)
    return float((w * np.nan_to_num(Ep))[ok].sum() / (w * E0p)[ok].sum())


def crossfit(Eg, E0p, w, rng):
    idx = rng.permutation(np.repeat(np.arange(len(w)), w.astype(int)))
    out = []
    for a, b in ((idx[: len(idx) // 2], idx[len(idx) // 2:]), (idx[len(idx) // 2:], idx[: len(idx) // 2])):
        wa, wb = np.bincount(a, minlength=len(w)), np.bincount(b, minlength=len(w))
        k = int(np.argmin([ratio(Eg[j], E0p, wa) for j in range(len(grid))]))
        out.append(ratio(Eg[k], E0p, wb))
    return float(np.mean(out))


rng = np.random.default_rng(0)
boot_w = [np.bincount(rng.integers(len(probs), size=len(probs)), minlength=len(probs)).astype(float) for _ in range(200)]
ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
out = {"best_step": state["best"][1], "val_cross_entropy": state["best"][0], "problems": len(probs)}
for name, rows_m in (("finished", A["fin"]), ("all", np.ones(len(A["p"]), bool))):
    out[name] = {}
    for b in range(len(BINS) - 1):
        m = rows_m & (A["b"] == b)
        E0p = per_problem((A["y"][m] - A["loo"][m]) ** 2, m)
        Eg = np.stack([per_problem((A["y"][m] - 1 / (1 + np.exp(-(logit[m] + beta * A["h"][m])))) ** 2, m) for beta in grid])
        E1 = per_problem((A["y"][m] - 1 / (1 + np.exp(-(logit[m] + A["h"][m])))) ** 2, m)
        r = {"trained_scale": ratio(E1, E0p, np.ones(len(probs))), "trained_scale_ci95": ci([ratio(E1, E0p, w) for w in boot_w]),
             "cross_fitted": float(np.mean([crossfit(Eg, E0p, np.ones(len(probs)), np.random.default_rng(s)) for s in range(20)])),
             "cross_fitted_ci95": ci([crossfit(Eg, E0p, w, rng) for w in boot_w])}
        au = []
        for k in range(len(probs)):
            mm = m & (pix == k)
            tr = np.unique(A["g"][mm])
            s = np.array([A["h"][mm][A["g"][mm] == g].mean() for g in tr])
            yy = np.array([A["y"][mm][A["g"][mm] == g][0] for g in tr])
            if (yy == 1).any() and (yy == 0).any():
                au.append(((s[yy == 1][:, None] > s[yy == 0][None]) + 0.5 * (s[yy == 1][:, None] == s[yy == 0][None])).mean())
        r["auroc_h"] = float(np.mean(au)) if au else float("nan")
        out[name][f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}"] = r
        log(f"{name} {BINS[b]:.2f}-{BINS[b + 1]:.2f}: trained scale {r['trained_scale']:.3f} {np.round(r['trained_scale_ci95'], 3).tolist()}, "
            f"cross-fitted {r['cross_fitted']:.3f} {np.round(r['cross_fitted_ci95'], 3).tolist()}, AUROC of h {r['auroc_h']:.3f}")
(RUN / "value_ceiling.json").write_text(json.dumps(out, indent=1))
