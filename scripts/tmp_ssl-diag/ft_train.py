"""Steps 2 and 3 of the final-state self-prediction study (branch ssl-diag, exploratory; design and gates in STATE.md,
registered 2026-11-11 before the runs).

The adapted 24-layer trunk (ft_common: rank-16 adapters on every linear layer of layers 1-24) and a linear head map the
state before each response token to p_i(t), a prediction of the try's target in the 256-dim target space (ft_target).
  MODE self (step 3, the method): the target is the try's own final state z_i. Label-free.
  MODE answer (step 2, a supervised ceiling, never the method): the target is the mean final state of the problem's
       tries with the same parsed final answer (cut-off tries and tries without a box form their own groups).
Loss: squared error summed over the target dims, averaged over a try's positions, then over its problem's 8 tries. The
head starts as the target projection itself (at the last token an unadapted trunk predicts z_i exactly). Selection by
the label-free validation loss only.
Readout (no own ending, no own length): V_i(t) = sum_{j != i} w_ij y_j, w_ij = softmax_j(-|p_i(t) - z_j|^2 / tau(t)),
tau(t) = the mean squared validation residual |p - z_own|^2 at positions in the same absolute-position bin
floor(log2(t + 1)) (label-free; a prediction far from the end is less certain, so its weights stay closer to uniform).
Controls: loo (the plain peer mean); frozen (the same readout with a ridge head on the unadapted trunk, ridge strength by
the label-free validation loss); length (the same readout on a predicted log length from the position alone); running
(the mean of the peers still running at t).
Scored (fc_val_ladder's class-weighted advantage variance over loo per relative-position bin, bootstrap over problems):
finished anchor tries, all anchor tries and cut-off anchor tries, on the held-out mixed validation problems (8 stratified
anchors per try) and on the 272 test problems (their Monte Carlo anchor states at t < 8,192); same-answer AUROC of
-|p_i(t) - z_j|^2 over finished pairs (the parsed answers only grade).
Gate for step 2: validation finished-tries ratio at 50-75% below 1 with its interval below 1, else stop before step 3.
Bar (test, finished tries): <= 0.90 at 25-50% and <= 0.85 at 50-75%, intervals below 1, and below the length and running
controls with paired intervals below 0.

Usage: python ft_train.py D OUT MODE STEPS   (FT_SMOKE=1: a few steps on a few problems; writes OUT/run_<MODE>/)
Shapes: P = problems, G = tries (8), T = response positions + 1, D = hidden size, Z = target dims (256).
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from ft_common import CAP, G, H, build_trunk, load_tries, set_adapters, trunk_states
from shape_rl.hidden import load_model

D, OUT, MODE, STEPS = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], int(sys.argv[4])
assert MODE in ("self", "answer")
SMOKE = os.environ.get("FT_SMOKE") == "1"
RUN = OUT / (f"run_{MODE}" + ("_smoke" if SMOKE else ""))
RUN.mkdir(parents=True, exist_ok=True)
dev, Z, K, BINS = "cuda", 256, 8, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
rng = np.random.default_rng(0)
torch.manual_seed(0)
pick = json.loads((OUT / "problems.json").read_text())
space = torch.load(OUT / "target_space.pt")
TG = {s: torch.load(OUT / f"targets_{s}.pt") for s in ("train", "val", "test")}
for s in TG:
    TG[s]["ans"] = np.array(TG[s]["ans"], dtype=object)
df, _ = load_tries(D)
seq = lambda p, g: [*df.loc[p].prompt_ids, *df.loc[p].sample_ids[g][:CAP]]
plen = lambda p: len(df.loc[p].prompt_ids)
log = lambda *a: print("[train]", *a, flush=True)


def target_of(s):
    """[P, G, Z] the MODE target of every try (float32, CPU)."""
    z = TG[s]["z"].float()
    if MODE == "self":
        return z
    out, ans = torch.empty_like(z), TG[s]["ans"]
    for p in range(len(z)):
        for a in set(ans[p]):
            m = torch.as_tensor(ans[p] == a)
            out[p, m] = z[p, m].mean(0)
    return out


model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
mu, sd, basis = (space[k].to(dev) for k in ("mu", "sd", "basis"))
head = nn.Linear(H, Z).to(dev)
with torch.no_grad():  # head(h) = ((h - mu) / sd) @ basis
    head.weight.copy_((basis / sd[:, None]).T)
    head.bias.copy_(-(mu / sd) @ basis)
lora_params = [q for lo in loras for q in (lo.A, lo.B)]
opt = torch.optim.AdamW([{"params": lora_params, "lr": 2e-4}, {"params": list(head.parameters()), "lr": 1e-3}], weight_decay=0.0)
warm = 30
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(k, STEPS) / STEPS))))


def predict(p, g):
    """-> [T, Z]: p(t) at the states before each response token t, then at the last token (index Tn)."""
    return head(trunk_states(dec, seq(p, g), dev)[plen(p) - 1:].float())


Ytr, Yv = target_of("train"), target_of("val")
n_tr = 6 if SMOKE else len(pick["train"])
vsub = list(range(2 if SMOKE else 64))  # a fixed label-free validation subset (the first problems of the val list)


@torch.no_grad()
def val_loss(Y=None):
    """mean over the validation subset's tries of the per-position mean squared error against Y (default: the MODE
    target); also returns the same against each try's own final state (tau of the readout)."""
    dec.eval()
    a = b = 0.0
    for i in vsub:
        p = pick["val"][i]
        for g in range(G):
            pr = predict(p, g)
            a += float(((pr - Yv[i, g].to(dev)) ** 2).sum(-1).mean())
            b += float(((pr - TG["val"]["z"][i, g].float().to(dev)) ** 2).sum(-1).mean())
    dec.train()
    return a / (len(vsub) * G), b / (len(vsub) * G)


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
    v0 = val_loss()
    state["best"] = (v0[0], 0, snap())
    log(f"step 0 validation loss {v0[0]:.3f} (own final state {v0[1]:.3f})")
dec.train()
for step in range(state["step"], STEPS):
    perm = np.random.default_rng(step // n_tr).permutation(n_tr)  # a fresh order each pass over the problems
    i = perm[step % n_tr]
    p, tot = pick["train"][i], 0.0
    for g in range(G):
        loss = ((predict(p, g) - Ytr[i, g].to(dev)) ** 2).sum(-1).mean() / G
        loss.backward()
        tot += float(loss)
    torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
    opt.step(), sched.step(), opt.zero_grad()
    if step % 20 == 0:
        log(f"step {step} loss {tot:.3f} lr {sched.get_last_lr()[0]:.2e}")
    if (step + 1) % (2 if SMOKE else 100) == 0 or step + 1 == STEPS:
        v = val_loss()
        if v[0] < state["best"][0]:
            state["best"] = (v[0], step + 1, snap())
        log(f"step {step + 1} validation loss {v[0]:.3f} (own final state {v[1]:.3f}); best {state['best'][0]:.3f} at {state['best'][1]}")
        torch.save({"lora": [q.detach().cpu() for q in lora_params], "head": head.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step + 1, "best": state["best"]}, ck)
with torch.no_grad():
    for q, v in zip(lora_params, state["best"][2][0]):
        q.data.copy_(v)
    head.load_state_dict(state["best"][2][1])
torch.save({"lora": state["best"][2][0], "head": state["best"][2][1], "best_step": state["best"][1]}, RUN / "adapter.pt")
dec.eval()
tau = val_loss()[1]
log(f"best step {state['best'][1]}; tau (mean squared validation residual against the own final state) {tau:.3f}")

# ---- anchors: held-out mixed validation problems (8 stratified anchors per try) and the test problems' Monte Carlo states
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "sample_idx", "kind", "t", "v_out", "trace_id"])
tst = ix[(ix.kind == "random") & (ix.t < CAP) & (ix.v_out.map(lambda x: int((np.asarray(x) >= 0).sum())) >= 2)]
tpos = {k: v for k, v in tst.groupby(["prompt_id", "sample_idx"]).t}
mixed = lambda s: [i for i in range(len(pick[s])) if 0 < TG[s]["y"][i].mean() < 1]
EV = {"val": mixed("val")[:5 if SMOKE else None], "test": mixed("test")[:5 if SMOKE else None]}


APOS = {}


def anchor_positions(s, i, g, L):
    """fixed once per try, so the adapted and the frozen readouts see the same anchors."""
    if (s, i, g) not in APOS:
        if s == "val":
            APOS[s, i, g] = np.unique(((np.arange(K) + rng.random(K)) / K * L).astype(int)) if L > 0 else np.array([], int)
        else:
            APOS[s, i, g] = np.sort(tpos.get((pick["test"][i], g), pd.Series([], dtype=int)).values)
    return APOS[s, i, g]


@torch.no_grad()
def collect(s, adapters=True, ridge=None):
    """-> rows (problem, try, t, prediction) at the anchors of s; predictions from the adapted head, or from a ridge
    head on the unadapted trunk (ridge = (W [D, Z], b [Z]) in standardized-state space)."""
    set_adapters(loras, adapters)
    rows = []
    for i in EV[s]:
        p = pick[s][i]
        for g in range(G):
            ts = anchor_positions(s, i, g, int(TG[s]["L"][i, g]))
            if len(ts) == 0:
                continue
            h = trunk_states(dec, seq(p, g), dev)[plen(p) - 1:].float()
            pr = head(h) if ridge is None else ((h - mu) / sd) @ ridge[0] + ridge[1]
            rows += [(i, g, int(t), pr[t].cpu()) for t in ts]
    set_adapters(loras, True)
    return rows


@torch.no_grad()
def fit_ridge():
    """the frozen control: ridge from unadapted standardized states (32 random positions per try of 300 training problems)
    to the MODE target; strength by the label-free validation error on the validation subset."""
    set_adapters(loras, False)
    X, Y = [], []
    for i in range(min(n_tr, 300)):
        p = pick["train"][i]
        for g in range(G):
            h = (trunk_states(dec, seq(p, g), dev)[plen(p) - 1:].float() - mu) / sd
            sel = torch.as_tensor(rng.choice(len(h), min(32, len(h)), replace=False), device=dev)
            X.append(h[sel].cpu()), Y.append(Ytr[i, g].expand(len(sel), -1))
    X, Y = torch.cat(X).double(), torch.cat(Y).double()
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    XtX, XtY = Xc.T @ Xc, Xc.T @ Yc
    Hv = []  # 64 random positions per validation try
    for i in vsub:
        for g in range(G):
            h = (trunk_states(dec, seq(pick["val"][i], g), dev)[plen(pick["val"][i]) - 1:].float() - mu) / sd
            Hv.append(h[torch.as_tensor(rng.choice(len(h), min(64, len(h)), replace=False), device=dev)].cpu().double())
    best = None
    for lam in [1e1, 1e2, 1e3, 1e4, 1e5]:
        W = torch.linalg.solve(XtX + lam * torch.eye(len(XtX), dtype=XtX.dtype), XtY)
        b = ym - xm @ W
        err = np.mean([float(((h @ W + b - Yv[i, g].double()) ** 2).sum(-1).mean()) for h, (i, g) in zip(Hv, [(i, g) for i in vsub for g in range(G)])])
        own = np.mean([float(((h @ W + b - TG["val"]["z"][i, g].double()) ** 2).sum(-1).mean()) for h, (i, g) in zip(Hv, [(i, g) for i in vsub for g in range(G)])])
        if best is None or err < best[0]:
            best = (err, lam, W.float().to(dev), b.float().to(dev), own)
    set_adapters(loras, True)
    log(f"frozen ridge: strength {best[1]:.0e}, validation loss {best[0]:.3f}, tau {best[4]:.3f}")
    return (best[2], best[3]), best[4]


def length_model():
    """predicted log(1 + final length) from log(1 + t) alone: the binned mean over training tries (label-free)."""
    L = TG["train"]["L"].numpy().reshape(-1).astype(float)
    t = (rng.random(len(L)) * L).astype(int)
    lt, lL = np.log1p(t), np.log1p(L)
    edges = np.quantile(lt, np.linspace(0, 1, 31))
    idx = np.clip(np.searchsorted(edges, lt, side="right") - 1, 0, 29)
    means = np.array([lL[idx == b].mean() if (idx == b).any() else lL.mean() for b in range(30)])
    pred = lambda x: means[np.clip(np.searchsorted(edges, np.log1p(x), side="right") - 1, 0, 29)]
    return pred, float(np.mean((pred(t) - lL) ** 2))


def readouts(s, rows, rows_frozen, tau_f, lenpred, tau_len):
    """-> DataFrame per anchor: y, rel, q, finished, and the baselines V of every readout; plus same-answer AUROCs."""
    y, L, fin, ans, z = (TG[s][k] for k in ("y", "L", "fin", "ans", "z"))
    out, au = [], {"adapted": [], "frozen": []}
    for (i, g, t, pr), (_, _, _, pf) in zip(rows, rows_frozen):
        peers = [j for j in range(G) if j != g]
        yj, zj, Lj = y[i, peers].numpy(), z[i, peers].float(), L[i, peers].numpy()
        rec = {"pid": i, "trace": f"{i}/{g}", "y": float(y[i, g]), "rel": t / max(int(L[i, g]), 1), "q": float(y[i].mean()),
               "fin": bool(fin[i, g]), "loo": yj.mean()}
        for name, p, tt in (("adapted", pr, tau_at(tau_bins, t)), ("frozen", pf, tau_at(tauf_bins, t))):
            d = ((zj - p) ** 2).sum(-1)
            w = torch.softmax(-d / tt, 0).numpy()
            rec[name] = float((w * yj).sum())
            fj = fin[i, peers].numpy()
            if fin[i, g] and fj.any():
                same = ans[i, peers] == ans[i, g]
                pos, neg = (-d.numpy())[fj & same], (-d.numpy())[fj & ~same]
                if len(pos) and len(neg):
                    au[name].append((i, t / max(int(L[i, g]), 1), float(((pos[:, None] > neg[None]) + 0.5 * (pos[:, None] == neg[None])).mean())))
        wl = np.exp(-(lenpred(t) - np.log1p(Lj)) ** 2 / tau_len)
        rec["length"] = float((wl / wl.sum() * yj).sum())
        run = Lj > t
        rec["running"] = float(yj[run].mean()) if run.any() else rec["loo"]
        out.append(rec)
    return pd.DataFrame(out), au


def ladder(d, col, keep, ref=None):
    """class-weighted variance of y - V over y - loo per bin (problems with a solved and a failed trace in the bin);
    with ref, the paired difference (col - ref) / loo. Bootstrap over problems."""
    res = {}
    t = d[keep].assign(e=lambda x: (x.y - x[col]) ** 2, e0=lambda x: (x.y - x.loo) ** 2,
                       er=lambda x: (x.y - x[ref]) ** 2 if ref else 0.0)
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = t[(t.rel >= lo) & (t.rel < hi)]
        tr = b.groupby("trace").agg(pid=("pid", "first"), y=("y", "first"), q=("q", "first"), e=("e", "mean"), e0=("e0", "mean"), er=("er", "mean"))
        E, E0, Er = [], [], []
        for _, gp in tr.groupby("pid"):
            s_, f_ = gp[gp.y == 1], gp[gp.y == 0]
            if len(s_) and len(f_):
                qq = gp.q.iloc[0]
                E.append(qq * s_.e.mean() + (1 - qq) * f_.e.mean())
                E0.append(qq * s_.e0.mean() + (1 - qq) * f_.e0.mean())
                Er.append(qq * s_.er.mean() + (1 - qq) * f_.er.mean())
        E, E0, Er = np.array(E), np.array(E0), np.array(Er)
        if not len(E):
            res[f"{lo:.2f}-{hi:.2f}"] = {"value": float("nan"), "ci95": [float("nan")] * 2, "n": 0}
            continue
        f = (lambda ii: (E[ii].sum() - Er[ii].sum()) / E0[ii].sum()) if ref else (lambda ii: E[ii].sum() / E0[ii].sum())
        boot = [f(ii) for ii in (rng.integers(len(E), size=len(E)) for _ in range(1000))]
        res[f"{lo:.2f}-{hi:.2f}"] = {"value": float(f(np.arange(len(E)))), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n": len(E)}
    return res


def au_bins(a):
    a = pd.DataFrame(a, columns=["pid", "rel", "au"])
    out = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = a[(a.rel >= lo) & (a.rel < hi)].groupby("pid").au.mean()
        boot = [b.values[rng.integers(len(b), size=len(b))].mean() for _ in range(1000)] if len(b) else [float("nan")]
        out[f"{lo:.2f}-{hi:.2f}"] = {"value": float(b.mean()) if len(b) else float("nan"), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n": len(b)}
    return out


@torch.no_grad()
def residual_bins(adapters=True, ridge=None):
    """tau(t): mean squared residual |p(t) - z_own|^2 on the validation subset per bin floor(log2(t + 1))."""
    set_adapters(loras, adapters)
    acc, cnt = np.zeros(15), np.zeros(15)
    for i in vsub:
        p = pick["val"][i]
        for g in range(G):
            h = trunk_states(dec, seq(p, g), dev)[plen(p) - 1:].float()
            pr = head(h) if ridge is None else ((h - mu) / sd) @ ridge[0] + ridge[1]
            r = ((pr - TG["val"]["z"][i, g].float().to(dev)) ** 2).sum(-1).cpu().numpy()
            b = np.minimum(np.floor(np.log2(np.arange(len(r)) + 1)).astype(int), 14)
            np.add.at(acc, b, r), np.add.at(cnt, b, 1)
    set_adapters(loras, True)
    return np.where(cnt > 0, acc / np.maximum(cnt, 1), acc.sum() / cnt.sum())


tau_at = lambda bins, t: float(bins[min(int(np.floor(np.log2(t + 1))), 14)])
ridge, tau_f = fit_ridge()
tau_bins, tauf_bins = residual_bins(), residual_bins(False, ridge)
log("tau by position bin, adapted: " + " ".join(f"{x:.1f}" for x in tau_bins) + " | frozen: " + " ".join(f"{x:.1f}" for x in tauf_bins))
lenpred, tau_len = length_model()
res = {"mode": MODE, "best_step": state["best"][1], "best_val_loss": state["best"][0], "tau": tau, "tau_frozen": tau_f,
       "tau_bins": tau_bins.tolist(), "tau_frozen_bins": tauf_bins.tolist(),
       "tau_length": tau_len, "evaluated_problems": {s: len(v) for s, v in EV.items()}}
for s in ("val", "test"):
    d, au = readouts(s, collect(s), collect(s, adapters=False, ridge=ridge), tau_f, lenpred, tau_len)
    d.to_parquet(RUN / f"anchors_{s}.parquet")
    keep = {"finished": d.fin.values, "all": np.ones(len(d), bool), "cutoff": ~d.fin.values}
    res[s] = {"n_anchors": len(d), "same_answer_auroc": {k: au_bins(v) for k, v in au.items()}}
    for kname, kmask in keep.items():
        res[s][kname] = {c: ladder(d, c, kmask) for c in ("adapted", "frozen", "length", "running")}
        res[s][kname].update({f"adapted - {c}": ladder(d, "adapted", kmask, c) for c in ("frozen", "length", "running")})
    for kname in ("finished", "all"):
        r = res[s][kname]
        log(f"{s} {kname}: " + " | ".join(f"{c} " + " ".join(f"{b} {x['value']:.3f}" for b, x in r[c].items() if b in ("0.25-0.50", "0.50-0.75"))
                                          for c in ("adapted", "frozen", "length", "running")))
    log(f"{s} same-answer AUROC adapted: " + " ".join(f"{b} {x['value']:.3f}" for b, x in res[s]["same_answer_auroc"]["adapted"].items())
        + " | frozen: " + " ".join(f"{b} {x['value']:.3f}" for b, x in res[s]["same_answer_auroc"]["frozen"].items()))
v = res["val"]["finished"]["adapted"]["0.50-0.75"]
res["gate_step2"] = {"value": v["value"], "ci95": v["ci95"], "pass": bool(v["value"] < 1 and v["ci95"][1] < 1)}
t_ = res["test"]["finished"]
res["bar"] = {"25-50": t_["adapted"]["0.25-0.50"], "50-75": t_["adapted"]["0.50-0.75"],
              "pass": bool(t_["adapted"]["0.25-0.50"]["value"] <= 0.90 and t_["adapted"]["0.50-0.75"]["value"] <= 0.85
                           and t_["adapted"]["0.25-0.50"]["ci95"][1] < 1 and t_["adapted"]["0.50-0.75"]["ci95"][1] < 1
                           and all(t_[f"adapted - {c}"][b]["ci95"][1] < 0 for c in ("length", "running") for b in ("0.25-0.50", "0.50-0.75")))}
log(f"GATE (step 2, validation finished tries at 50-75%): {res['gate_step2']}")
log(f"BAR (test finished tries): {res['bar']}")
(RUN / "ft_train.json").write_text(json.dumps(res, indent=1))
