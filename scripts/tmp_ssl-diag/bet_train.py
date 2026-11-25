"""Training of the last test of the bet (branch ssl-diag; registered in STATE.md on 2026-11-12 before it ran; the test,
the two arms and the data are described in bet_common.py and bet_prep.py).

python bet_train.py ARM FOLD OUT      ARM bet | twin, FOLD 0 | 1: trains on the training problems of FOLD (the arm's
    problems with at least one position that counts), PASSES passes (OUT/passes.json, written by the budget rule
    below), one problem per step; adapters lr 2e-4, head lr 1e-3, 30 warm-up steps, cosine decay to a tenth, gradient
    norm clipped at 1; the arm's own loss on the fold's 64 validation problems every 150 steps picks the checkpoint
    (no outcome enters the bet arm's selection). Writes OUT/{ARM}_f{FOLD}/adapter.pt and train.json. Resumable (a
    checkpoint every 100 steps and every 4 minutes): the free lane preempts.
BET_SMOKE=1 python bet_train.py ARM 0 OUT    the overfit check that gates every full run (the adviser's: the first
    reward-trained adapter of this project did not fit even its own training problems, so a control that cannot learn
    must not be read as a kill). 30 mixed training problems of fold 0, 8 passes, no selection. Checks:
      frozen   with the adapters off, the trunk's layer-24 states equal the fate cache's on 6 tries (median cosine
               above 0.999 and at most 5% of positions below 0.95; a wrong row or position gives 0.3 to 0.9, and the
               cache's forward ran to T1 while this one stops at CAPT, so bf16 rounding may differ at single positions):
               the rows, the positions and the trunk are right;
      fit      the arm's readout on its own 30 problems at 256, 512 and 1,024 tokens, pooled over the pairs whose
               other tries hold both outcomes, after the last pass: at least 0.75 (twin) or 0.70 (bet); otherwise the
               job fails and no full run starts. The same number is logged after every pass (the full run gets at most
               3 passes, so the pass at which a fit appears matters for its reading);
      speed    seconds and tokens per step, written to OUT/smoke_{ARM}.json.
python bet_train.py budget 0 OUT      the registered budget rule: PASSES = min(3, the largest multiple of 0.5 for which
    one fold's training fits BUDGET_H GPU-hours at the slower arm's measured seconds per token, with 8% for the
    validation passes); below 1 pass the rule stops the run (the price goes to Kaden first).
Shapes: G = 8 tries, K = positions of GRID, D = hidden size.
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
from torch import nn

from bet_common import DPROJ, G, GRID, SETS, bet_loss, load_tries, problem_states, problems_of, readout, twin_loss

ARM, FOLD, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
SMOKE = os.environ.get("BET_SMOKE") == "1"
BUDGET_H, MAX_PASSES, FIT_BAR = 7.0, 3.0, {"twin": 0.75, "bet": 0.70}
log = lambda *a: print(f"[{ARM}{FOLD}]", *a, flush=True)

if ARM == "budget":
    sm = {a: json.loads((OUT / f"smoke_{a}.json").read_text()) for a in ("bet", "twin")}
    tr = load_tries(OUT, ["fold", "role", "plen", "resp_ids"])
    tr = tr[tr.role == "train"]
    tokens = max(int((tr[tr.fold == f].plen + tr[tr.fold == f].resp_ids.map(len)).sum()) for f in (0, 1))
    spt = max(s["sec_per_step"] / s["tokens_per_step"] for s in sm.values())
    hours = 1.08 * spt * tokens / 3600
    passes = min(MAX_PASSES, math.floor(2 * BUDGET_H / hours) / 2)
    (OUT / "passes.json").write_text(json.dumps({"passes": passes, "hours_per_pass": hours, "sec_per_token": spt, "tokens_per_pass": tokens,
                                                 "gpu": {a: s["gpu"] for a, s in sm.items()}, "budget_h": BUDGET_H}, indent=1))
    print(f"[budget] {1 / spt:.0f} tokens per second (slower arm); one pass over a fold {hours:.2f} h; passes {passes}", flush=True)
    sys.exit(0 if passes >= 1 else 1)

from ft_common import H, build_trunk, set_adapters, trunk_states  # noqa: E402
from shape_rl.hidden import load_model  # noqa: E402

RUN = OUT / (f"smoke_{ARM}" if SMOKE else f"{ARM}_f{FOLD}")
RUN.mkdir(parents=True, exist_ok=True)
dev = "cuda"
torch.manual_seed(FOLD)
tr = load_tries(OUT)
sel = tr[tr.smoke] if SMOKE else tr[tr.fold == FOLD]
probs = problems_of(sel)
role = sel.drop_duplicates("pid").set_index("pid").role
Mk = lambda pr: torch.as_tensor(pr["T1"][:, None] >= np.array(GRID)[None, :])


def counts(pr):  # does any position of the problem count for this arm? (masks only)
    if ARM == "bet":
        return bet_loss(torch.zeros(G, len(GRID), 2), Mk(pr), torch.as_tensor(pr["same"]), torch.as_tensor(pr["boxed"]))[1] > 0
    return twin_loss(torch.zeros(G, len(GRID)), Mk(pr), torch.as_tensor(pr["y"]))[1] > 0


train = [p for p in probs if (SMOKE or role[p] == "train") and counts(probs[p])]
val = [p for p in probs if not SMOKE and role[p] == "val" and counts(probs[p])]
PASSES = 8.0 if SMOKE else float(json.loads((OUT / "passes.json").read_text())["passes"])
STEPS = int(round(PASSES * len(train)))
log(f"{len(probs)} problems; training problems with a position that counts {len(train)}, validation {len(val)}; {PASSES} passes = {STEPS} steps")

model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
head = (nn.Linear(H, DPROJ, bias=False) if ARM == "bet" else nn.Linear(H, 1)).to(dev)
if ARM == "twin":
    nn.init.zeros_(head.weight), nn.init.zeros_(head.bias)
lora_params = [q for lo in loras for q in (lo.A, lo.B)]
opt = torch.optim.AdamW([{"params": lora_params, "lr": 2e-4}, {"params": list(head.parameters()), "lr": 1e-3}], weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: min(1.0, (k + 1) / 30) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(k, STEPS) / STEPS))))
states_fn = lambda ids: trunk_states(dec, ids, dev)
rms = lambda h: h / h.pow(2).mean(-1, keepdim=True).sqrt().clamp(min=1e-6)  # the heads read the state at unit root-mean-square


def loss_of(pr):
    Hs, M = problem_states(states_fn, pr, dev)
    if ARM == "bet":
        return bet_loss(head(rms(Hs)), M, torch.as_tensor(pr["same"], device=dev), torch.as_tensor(pr["boxed"], device=dev))
    return twin_loss(head(rms(Hs))[..., 0], M, torch.as_tensor(pr["y"], device=dev))


@torch.no_grad()
def mean_loss(pids):
    dec.eval()
    v = [float(loss_of(probs[p])[0]) for p in pids]
    dec.train()
    return float(np.mean(v))


@torch.no_grad()
def fit_check(tag):
    """The arm's readout on its own training problems at 256, 512 and 1,024 tokens, on the pairs whose other tries hold
    both outcomes -> {t: {auroc, pairs}, "pooled": pair-weighted mean}. Used by the smoke only."""
    dec.eval()
    X, Mp, Y = [], [], []
    for p in train:
        Hs, M = problem_states(states_fn, probs[p], dev)
        out = head(rms(Hs))
        X.append(out if ARM == "bet" else out[..., 0]), Mp.append(M), Y.append(torch.as_tensor(probs[p]["y"], device=dev))
    dec.train()
    X, Mp, Y = torch.stack(X), torch.stack(Mp), torch.stack(Y)  # [P, G, K, (d)], [P, G, K], [P, G]
    Mall = torch.ones_like(Y, dtype=torch.bool)
    res, wins, pairs = {}, 0.0, 0
    for t in (256, 512, 1024):
        a, n = readout(ARM, X[:, :, GRID.index(t)], Mp[:, :, GRID.index(t)], Y, Mall)
        res[t] = {"auroc": a, "pairs": n}
        wins, pairs = wins + (a * n if n else 0.0), pairs + n
    res["pooled"] = wins / max(pairs, 1)
    log(f"fit check {tag}: " + ", ".join(f"{t} tokens {res[t]['auroc']:.3f} ({res[t]['pairs']} pairs)" for t in (256, 512, 1024)) + f"; pooled {res['pooled']:.3f}")
    return res


if SMOKE:  # the frozen check: adapters off, against the fate cache (layer 24 is its slot 1)
    R = Path(os.environ["O"])
    set_adapters(loras, False)
    cos = []
    with torch.no_grad():
        for p in train[:3]:
            d = sel[sel.pid == p].sort_values("g")
            for g in (0, 5):
                r = d.iloc[g]
                k = int((np.array(GRID) <= r.T1).sum())
                if k == 0:
                    continue
                cache = R / SETS[r["set"]][0]
                ix = pd.read_parquet(cache / f"index_{r.shard}.parquet")
                rows = ix.reset_index().merge(pd.DataFrame({"try": r["try"], "t": list(GRID[:k])}), on=["try", "t"]).sort_values("t")["index"].values
                assert len(rows) == k, (p, g, len(rows), k)
                ref = torch.from_numpy(np.asarray(np.load(cache / f"states_{r.shard}.npy", mmap_mode="r")[rows, 1], dtype=np.float32)).to(dev)
                got = states_fn(probs[p]["seq"][g])[torch.as_tensor(np.array(GRID[:k]) + probs[p]["plen"] - 1, device=dev)].float()
                cos.append(torch.nn.functional.cosine_similarity(ref, got, dim=-1).cpu())
    cos = torch.cat(cos)
    log(f"frozen check on {len(cos)} states of 6 tries: cosine median {float(cos.median()):.5f}, minimum {float(cos.min()):.4f}, "
        f"share below 0.999 {float((cos < 0.999).float().mean()):.3f}, below 0.99 {float((cos < 0.99).float().mean()):.3f}, "
        f"below 0.95 {float((cos < 0.95).float().mean()):.3f}")
    assert float(cos.median()) > 0.999 and float((cos < 0.95).float().mean()) <= 0.05, "the trunk's states differ from the fate cache"
    set_adapters(loras, True)

ck = RUN / "ckpt.pt"
state = {"step": 0, "best": (float("inf"), 0, None), "curve": [], "sec": [], "fit": []}
if ck.exists():  # a requeued job resumes
    st = torch.load(ck, map_location="cpu", weights_only=False)
    for q, v in zip(lora_params, st["lora"]):
        q.data.copy_(v)
    head.load_state_dict(st["head"]), opt.load_state_dict(st["opt"]), sched.load_state_dict(st["sched"])
    state = {k: st[k] for k in state}
    log(f"resumed at step {state['step']}")
snap = lambda: ([q.detach().cpu().clone() for q in lora_params], {k: v.detach().cpu().clone() for k, v in head.state_dict().items()})
dec.train()
if state["step"] == 0 and val:
    state["best"] = (mean_loss(val), 0, snap())
    state["curve"].append((0, state["best"][0]))
    log(f"step 0 validation loss {state['best'][0]:.4f}")
last = time.time()
for step in range(state["step"], STEPS):
    t0 = time.time()
    p = train[np.random.default_rng(1000 * FOLD + step // len(train)).permutation(len(train))[step % len(train)]]  # a fresh order each pass
    loss, npos = loss_of(probs[p])
    loss.backward()
    torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
    opt.step(), sched.step(), opt.zero_grad()
    ntok = int(sum(len(s) for s, t1 in zip(probs[p]["seq"], probs[p]["T1"]) if t1 >= GRID[0]))
    state["sec"].append((time.time() - t0, ntok))
    if step % 20 == 0:
        log(f"step {step} loss {float(loss):.4f} ({npos} positions) lr {sched.get_last_lr()[0]:.2e}; {time.time() - t0:.1f} s, {ntok} tokens")
    if val and ((step + 1) % 150 == 0 or step + 1 == STEPS):
        v = mean_loss(val)
        state["curve"].append((step + 1, v))
        if v < state["best"][0]:
            state["best"] = (v, step + 1, snap())
        log(f"step {step + 1} validation loss {v:.4f}; best {state['best'][0]:.4f} at {state['best'][1]}")
    if SMOKE and (step + 1) % len(train) == 0 and step + 1 < STEPS:  # the fit after each pass: how many passes a fit needs
        state["fit"].append(((step + 1) // len(train), fit_check(f"after pass {(step + 1) // len(train)}")["pooled"]))
    if (step + 1) % 100 == 0 or step + 1 == STEPS or time.time() - last > 240:
        torch.save({"lora": [q.detach().cpu() for q in lora_params], "head": head.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "step": step + 1, "best": state["best"], "curve": state["curve"], "sec": state["sec"], "fit": state["fit"]}, f"{ck}.tmp")
        os.replace(f"{ck}.tmp", ck)
        last = time.time()
if val:  # the checkpoint with the lowest validation loss
    with torch.no_grad():
        for q, v in zip(lora_params, state["best"][2][0]):
            q.data.copy_(v)
        head.load_state_dict(state["best"][2][1])
best_step = state["best"][1] if val else STEPS
torch.save({"lora": [q.detach().cpu() for q in lora_params], "head": {k: v.cpu() for k, v in head.state_dict().items()}, "arm": ARM, "fold": FOLD,
            "best_step": best_step, "passes": PASSES}, RUN / "adapter.pt")
sec = np.array(state["sec"][5:] or state["sec"])
info = {"arm": ARM, "fold": FOLD, "steps": STEPS, "passes": PASSES, "best_step": best_step, "curve": state["curve"], "train_problems": len(train),
        "sec_per_step": float(sec[:, 0].mean()), "tokens_per_step": float(sec[:, 1].mean()), "gpu": torch.cuda.get_device_name(0)}
log(f"best step {best_step}; {info['sec_per_step']:.2f} s and {info['tokens_per_step']:.0f} tokens per step "
    f"({info['tokens_per_step'] / info['sec_per_step']:.0f} tokens per second) on {info['gpu']}")

if SMOKE:  # the fit check after the last pass gates the full runs
    info["insample"], info["fit_by_pass"] = fit_check("after the last pass"), state["fit"]
    (OUT / f"smoke_{ARM}.json").write_text(json.dumps(info, indent=1))
    log(f"fit by pass {[(k, round(v, 3)) for k, v in state['fit']]}; final pooled {info['insample']['pooled']:.3f} (bar {FIT_BAR[ARM]})")
    assert info["insample"]["pooled"] >= FIT_BAR[ARM], "the arm does not fit its own training problems: no full run"
else:
    (RUN / "train.json").write_text(json.dumps(info, indent=1))
