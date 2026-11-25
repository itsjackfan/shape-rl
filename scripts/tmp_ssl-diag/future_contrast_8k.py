"""[8,192-token copy of future_contrast.py] Every try is graded and encoded at the RL response cap CAP = 8,192 tokens
(configs/model/qwen3.5-4b.yaml max_new_tokens), as an 8,192-token rollout would have sampled it: the response truncated
at CAP; solved only if it also ended within CAP (y * (L <= CAP), as in group_followup.py); a try over the cap has no
final answer ("<truncated>"); anchors and the terminal summary inside the capped response; test anchors at t < CAP
only; relative positions, class weights (pass rates) and the length control's lengths from the capped tries. The Monte
Carlo values stay graded at 16,384 tokens (continuation lengths were not saved), so corr_with_mc is indicative only.
The go / stop rule below applies to this run (registered 2026-11-10 before either result is read); the 16,384-token run
(future_contrast.py) is a reference.

Does a self-supervised objective that predicts a try's own future, against the other tries of the same problem, give
a geometry whose soft cluster mean is a better state baseline than the group mean? (branch ssl-diag, exploratory.)

Diagnosis this tests: both earlier contrastive objectives took their negatives from OTHER problems only. The k-means
arm's projection (estimator c3, loss "pairs" = contrastive.loss_pairs) used positives = the same state with one token
swapped (|dQ| <= 0.25 by Monte Carlo Q) and negatives = other problems' states; the label-free one ("trajectory")
used positives = the next saved state of the same try. Problem identity separates the negatives in both, so the
geometry encodes the problem, and a cluster mean falls back to a per-problem baseline. Fix, two changes:
  - negatives from the SAME problem (the other tries of its group): the shared context cannot tell positives from
    negatives, so the loss stops paying for it (Ziarko et al. 2025, CRTR, arXiv 2508.13113, proved for an idealized
    objective);
  - positive = the try's own FAR future (a summary of its last tokens, where the answer is): the learned similarity then
    measures how likely a prefix ends in that future (contrastive RL, Eysenbach et al. 2022, arXiv 2206.07568).
Objective (no reward): binary NCE per anchor, the own terminal summary z_i against the G - 1 peers' z_j, logit
f(s, z) = phi(h_s) . psi(z) / sqrt(Z) + b. At the optimum exp f(s, z) = r(s, z) / (G - 1), r = p(z | s) / p(z | x).
Readouts (state baseline of try i at prefix s; peers j != i of the same problem, their outcomes y_j):
  is   sum_j exp f(s, z_j) y_j, clipped to [0, 1]: importance sampling of E[y | s] from the group's own futures; it is
       the group mean at the prompt (r = 1) and has no fitted constant
  sn   sum_j softmax_j f(s, z_j) y_j: the self-normalized form (a soft cluster mean)
A baseline that does not depend on try i's tokens at or after s adds no gradient bias.
Controls: len (the same loss and readouts on (log t, log peer length) only: the length signal; the position is
readable from the states at R2 0.8-0.9); traj (the label-free trajectory objective on the same states); raw (cosine of
the frozen states, no training); km (the k-means arm's own head, ssl-cluster/c3-head: its projection with the
within-group soft readout, km_sn, and its global cluster-mean value, km_global; post-norm only; trained on 186 of the
272 test problems, so it is favored); loo (the plain mean of the peers, RLOO; every ratio is to it); null (the new
readouts with the peers' outcomes shuffled among the peers). Temperatures of the sn controls are fit on validation.
Mechanism check: the share of the peer weight on peers whose final boxed answer equals the anchor try's, against the
uniform share.
Data: cf-data stage-A tries (8 per problem). Train / validation problems: the train / val split without the 272 Monte
Carlo problems, chosen label-free (at least 2 distinct final boxed answers among the 8 tries), up to a token budget.
Test: the 272 Monte Carlo problems (mc_oracle.py), anchors at their random-kind states (pos - 1), peers = the other 7
stage-A tries; scored per relative-position bin by the class-weighted advantage variance of mc_oracle.py (solved tries
total p, failed 1 - p) as a ratio to loo. Outcomes are graded at the 16,384-token rollout cap (truncated = failed).
Primary variant (fixed before the test is read): the new-objective variant with the lowest validation MSE / loo.
Label-free pick (registered 2026-11-10 before the test is read; reported beside the primary, and the decision rule stays
on the primary): the is readout at the layer with the lowest validation NCE loss, so no reward enters the choice.
Decision rule (fixed before the test is read): go if the primary's ratio to loo is <= 0.90 at 25-50% and <= 0.85 at
50-75% of the response, each 95% upper bound < 1, below the len control's ratio there (paired bootstrap interval of the
difference below 0), and its null >= 0.98 there; stop for frozen states if the ratio is >= 0.97 in both bins or it does
not beat len (next: the same loss trains the hidden states themselves); else one refinement round.
States: hidden_states[l] for l in LAYERS (32 = post-norm); anchors at K stratified positions per try (the state before
response token t, at P - 1 + t); terminal summary = mean state over the last TAIL response tokens. Cached per shard.

Outputs: future_contrast.json; preds.npz (V per method); weights.npz (the peer weights W [N, G] per method, with t_y and
t_own: readouts with fewer peers are recomputed from them); test_rows.parquet; nce_<tag>.pt and traj_layer<l>.pt (the
trained projections, for later readouts from the cached states).

Shapes: P = problems, G = tries per problem (8), K = anchors per try, L = layers, D = hidden size, Z = projection dim,
N = scored anchors.
"""
import glob
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn
from transformers import AutoTokenizer

from shape_rl.advantage import ValueHead, mlp
from shape_rl.hidden import load_model
from shape_rl.rewards import last_boxed

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
N_TRAIN, N_VAL = int(sys.argv[3]), int(sys.argv[4])
BUDGET = {"train": 30e6, "val": 4e6}  # tokens (prompt + response) per split: bounds the encode time
LAYERS, K, TAIL, Z, G, H = [16, 24, 32], 8, 32, 256, 8, 2560
CAP = 8192  # RL response cap
BINS = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
KM_HEAD = D.parent.parent / "ssl-cluster" / "c3-head" / "head_seed0.pt"
SMOKE = os.environ.get("FC_SMOKE") == "1"  # logic check on the CPU: random states, 20 test problems, short training
dev = "cpu" if SMOKE else "cuda"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)


def norm_answer(text):
    a = last_boxed(text)
    return "<none>" if a is None else a.replace(" ", "").replace("\\dfrac", "\\frac").replace("\\left", "").replace("\\right", "")


# ---- problems
df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "split", "prompt_ids", "sample_ids", "sample_rewards"])
                for f in sorted(glob.glob(f"{D}/rollout/s*.prompts.parquet"))])
df = df[df.sample_rewards.map(len) == G].set_index("prompt_id")
assert df.index.is_unique
ix = pd.read_parquet(D / "index.parquet")
mc = list(pd.unique(ix.prompt_id))[:20 if SMOKE else None]
assert set(mc) <= set(df.index)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
answers = lambda pid: [norm_answer(tok.decode(s)) if len(s) <= CAP else "<truncated>" for s in df.loc[pid].sample_ids]
y_cap = lambda pid: (np.asarray(df.loc[pid].sample_rewards) == 1) & (np.array([len(s) for s in df.loc[pid].sample_ids]) <= CAP)
pick = {"test": mc}
for split, n in (("train", N_TRAIN), ("val", N_VAL)):
    cand = df[(df.split == split) & ~df.index.isin(mc)].sample(frac=1.0, random_state=0)
    keep, used = [], 0
    for pid, r in cand.iterrows():
        if len(set(answers(pid))) >= 2:
            keep.append(pid)
            used += G * len(r.prompt_ids) + sum(min(len(s), CAP) for s in r.sample_ids)
        if len(keep) == n or used > BUDGET[split]:
            break
    pick[split] = keep
test_ans = np.array([answers(p) for p in mc], dtype=object)  # [P_test, G]
print("[fc] problems: " + " ".join(f"{k} {len(v)}" for k, v in pick.items()), flush=True)
(OUT / "problems.json").write_text(json.dumps(pick))
Tlen = {s: torch.tensor([[min(len(x), CAP) for x in df.loc[p].sample_ids] for p in pick[s]], dtype=torch.float32) for s in pick}


class _Rand:  # smoke: hidden_states[l] = a fresh random [1, L, H] tensor
    def __call__(self, input_ids, **kw):
        return SimpleNamespace(hidden_states=_Lazy(input_ids.shape[1]))


class _Lazy:
    def __init__(self, n):
        self.n = n

    def __getitem__(self, l):
        return torch.randn(1, self.n, H)


model = _Rand() if SMOKE else load_model("Qwen/Qwen3.5-4B").to(dev)
fwd = lambda ids: model(input_ids=torch.tensor([list(ids)], device=dev), use_cache=False, output_hidden_states=True,
                        logits_to_keep=1).hidden_states

# ---- test anchors first (fail fast): the Monte Carlo random-kind states (at pos - 1) of the branch tries (stage-A tries)
tst = ix[(ix.kind == "random") & ix.prompt_id.isin(mc)].copy()
v = tst.v_out.map(np.asarray)
tst["V"] = v.map(lambda x: float(x[x >= 0].mean()) if (x >= 0).any() else np.nan)
tst = tst[(v.map(lambda x: int((x >= 0).sum())) >= 2) & (tst.t < CAP)].reset_index(drop=True)
tst["y"] = ((tst.reward == 1) & (tst.trace_len <= CAP)).astype(float)
tst["rel"] = tst.t / np.minimum(tst.trace_len, CAP)
tst["pass_rate"] = tst.prompt_id.map({p: float(y_cap(p).mean()) for p in mc})  # class weights from the capped tries
tst["no_try_over_cap"] = tst.prompt_id.map({p: bool(max(len(x) for x in df.loc[p].sample_ids) <= CAP) for p in mc})
for p, s, y, pl, tl in zip(tst.prompt_id, tst.sample_idx, (tst.reward == 1).astype(float), tst.prompt_len, tst.trace_len):
    r = df.loc[p]
    assert float(r.sample_rewards[s] == 1) == y and len(r.prompt_ids) == pl and len(r.sample_ids[s]) == tl
tpath = OUT / "states_test_anchors.pt"
if not tpath.exists():
    Ht = torch.empty(len(tst), len(LAYERS), H, dtype=torch.float16)
    with torch.no_grad():
        for tid, g in tst.groupby("trace_id"):
            r = df.loc[g.prompt_id.iloc[0]]
            hs = fwd([*r.prompt_ids, *r.sample_ids[int(g.sample_idx.iloc[0])][:CAP]])
            pos = torch.as_tensor(g.pos.values - 1, device=dev)
            Ht[torch.as_tensor(g.index.values)] = torch.stack([hs[l][0, pos] for l in LAYERS], 1).half().cpu()
            del hs
    torch.save(Ht, tpath)
Htest = torch.load(tpath)
stored = torch.empty(len(tst), H)
for f, g in tst.groupby("states"):
    stored[torch.as_tensor(g.index.values)] = load_file(str(D / f))["h_v"][torch.as_tensor(g.row.values)].float()
cos = F.cosine_similarity(stored, Htest[:, LAYERS.index(32)].float(), dim=-1)
print(f"[fc] recomputed post-norm test anchors vs stored h_v: cosine mean {cos.mean():.5f} min {cos.min():.5f}", flush=True)
assert SMOKE or cos.mean() > 0.999


# ---- states of every try (cached per shard of 200 problems, so a requeued job resumes)
@torch.no_grad()
def encode(pids, split, anchors):
    """-> {A [P, G, K, L, D] anchor states and t [P, G, K] their response positions (None without anchors),
    T [P, G, L, D] terminal summaries (float16), y [P, G]}."""
    shards, S = [], 200
    for s0 in range(0, len(pids), S):
        sp = OUT / f"states_{split}_{s0:05d}.pt"
        if not sp.exists():
            A, T, Ts = [], [], []
            for pid in pids[s0:s0 + S]:
                r = df.loc[pid]
                a_g, t_g, ts_g = [], [], []
                for resp in (x[:CAP] for x in r.sample_ids):
                    P, Tn = len(r.prompt_ids), len(resp)
                    hs = fwd([*r.prompt_ids, *resp])
                    lo, hi = (P + max(Tn - TAIL, 0), P + Tn) if Tn else (P - 1, P)  # an empty response: the prompt's last state
                    t_g.append(torch.stack([hs[l][0, lo:hi].float().mean(0) for l in LAYERS]).half().cpu())
                    if anchors:
                        t = torch.as_tensor(((np.arange(K) + rng.random(K)) / K * Tn).astype(int))
                        a_g.append(torch.stack([hs[l][0, P - 1 + t.to(dev)] for l in LAYERS], 1).half().cpu())
                        ts_g.append(t)
                    del hs
                T.append(torch.stack(t_g))
                if anchors:
                    A.append(torch.stack(a_g))
                    Ts.append(torch.stack(ts_g))
            torch.save({"A": torch.stack(A) if anchors else None, "t": torch.stack(Ts) if anchors else None,
                        "T": torch.stack(T)}, sp)
            print(f"[fc] {split} states {min(s0 + S, len(pids))}/{len(pids)}", flush=True)
        shards.append(torch.load(sp))
    cat = lambda k: torch.cat([s[k] for s in shards]) if anchors else None
    return {"A": cat("A"), "t": cat("t"), "T": torch.cat([s["T"] for s in shards]),
            "y": torch.tensor(np.stack([y_cap(p) for p in pids]), dtype=torch.float32)}


data = {s: encode(pick[s], s, anchors=s != "test") for s in ("test", "val", "train")}
del model
torch.cuda.empty_cache()


# ---- scores f(a, T) -> [N, G] for anchors a [N, ...] against their problem's terminals T [N, G, ...]
def standardize(li):
    x = torch.cat([data["train"]["A"][..., li, :].flatten(0, 2), data["train"]["T"][..., li, :].flatten(0, 1)]).float()
    return x.mean(0).to(dev), x.std(0).add(1e-3).to(dev)


def fit_nce(enc_a, enc_t, mods, feats, steps, bs=8 if SMOKE else 32, tag=""):
    """Binary NCE within the problem: each anchor against its own terminal (label 1) and the G - 1 peers' (label 0).
    feats(split, sel, k) -> (anchor input [p, G, ...], terminal input [p, G, ...]); f = enc_a . enc_t / sqrt(Z) + b;
    mods: the trained modules inside enc_a and enc_t (early stopping on the validation loss)."""
    b = torch.nn.Parameter(torch.zeros((), device=dev))
    opt = torch.optim.AdamW([*(q for m in mods for q in m.parameters()), b], lr=3e-4, weight_decay=1e-4)
    logits = lambda a, t: torch.einsum("pgz,phz->pgh", enc_a(a), enc_t(t)) / Z ** 0.5 + b

    def loss_on(split, sel, k):
        f = logits(*feats(split, sel, k))
        return F.binary_cross_entropy_with_logits(f, torch.eye(G, device=dev).expand_as(f), reduction="sum") / (len(sel) * G)

    best, keep = float("inf"), None
    vk = rng.integers(K, size=len(pick["val"]))
    for step in range(steps):
        [m.train() for m in mods]
        loss = loss_on("train", rng.choice(len(pick["train"]), bs, replace=False), int(rng.integers(K)))
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 250 == 0 or step == steps - 1:
            [m.eval() for m in mods]
            with torch.no_grad():
                vl = float(np.mean([loss_on("val", np.nonzero(vk == k)[0], k).item() for k in range(K) if (vk == k).any()]))
            if vl < best:
                best, keep = vl, ([{n: x.clone() for n, x in m.state_dict().items()} for m in mods], b.item())
            print(f"[fc] {tag} step {step} loss {loss.item():.4f} val {vl:.4f}", flush=True)
    for m, sd in zip(mods, keep[0]):
        m.load_state_dict(sd)
        m.eval()
    torch.save({"mods": [{n: x.cpu() for n, x in sd.items()} for sd in keep[0]], "b": keep[1], "val_loss": best},
               OUT / f"nce_{tag.replace(' ', '_')}.pt")
    return (lambda a, t: torch.einsum("nz,ngz->ng", enc_a(a), enc_t(t)) / Z ** 0.5 + keep[1]), best


def train_new(li, steps=60 if SMOKE else 4000):
    mu, sd = standardize(li)
    phi, psi = mlp(H, 1024, Z).to(dev), mlp(H, 1024, Z).to(dev)
    feats = lambda s, sel, k: (data[s]["A"][sel, :, k, li].to(dev).float(), data[s]["T"][sel, :, li].to(dev).float())
    return fit_nce(lambda a: phi((a - mu) / sd), lambda t: psi((t - mu) / sd), [phi, psi], feats, steps,
                   tag=f"new layer {LAYERS[li]}")


def train_len(steps=60 if SMOKE else 4000):
    """the same loss on log(1 + t) of the anchor and log(1 + length) of each terminal's try only."""
    ea, et = mlp(1, 64, Z).to(dev), mlp(1, 64, Z).to(dev)
    feats = lambda s, sel, k: (data[s]["t"][sel, :, k, None].float().log1p().to(dev), Tlen[s][sel, :, None].log1p().to(dev))
    return fit_nce(ea, et, [ea, et], feats, steps, tag="len")


def train_traj(li, steps=60 if SMOKE else 4000, bs=64 if SMOKE else 256, tau=0.1):
    """loss_trajectory on these states: positive = the next anchor of the same try, negatives = other problems' anchors."""
    mu, sd = standardize(li)
    g = mlp(H, 1024, Z).to(dev)
    opt = torch.optim.AdamW(g.parameters(), lr=3e-4, weight_decay=1e-4)
    A = data["train"]["A"]
    for step in range(steps):
        g.train()
        p, t, k = rng.integers(len(pick["train"]), size=bs), rng.integers(G, size=bs), rng.integers(K - 1, size=bs)
        za = F.normalize(g((A[p, t, k, li].to(dev).float() - mu) / sd), dim=-1)
        zp = F.normalize(g((A[p, t, k + 1, li].to(dev).float() - mu) / sd), dim=-1)
        pr = torch.as_tensor(p, device=dev)
        same = (pr[:, None] == pr[None]) & ~torch.eye(bs, dtype=torch.bool, device=dev)
        logits = (za @ zp.T / tau).masked_fill(same, float("-inf"))
        lab = torch.arange(bs, device=dev)
        loss = (F.cross_entropy(logits, lab) + F.cross_entropy(logits.T, lab)) / 2
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 1000 == 0:
            print(f"[fc] traj layer {LAYERS[li]} step {step} loss {loss.item():.4f}", flush=True)
    g.eval()
    torch.save(g.state_dict(), OUT / f"traj_layer{LAYERS[li]}.pt")
    return lambda a, t: torch.einsum("nz,ngz->ng", F.normalize(g((a - mu) / sd), dim=-1), F.normalize(g((t - mu) / sd), dim=-1))


def raw(li):
    mu, sd = standardize(li)
    return lambda a, t: torch.einsum("nz,ngz->ng", F.normalize((a - mu) / sd, dim=-1), F.normalize((t - mu) / sd, dim=-1))


# ---- readouts
@torch.no_grad()
def baseline(score, a, T, y, own, kind, tau=1.0):
    """-> (V [N], peer weights w [N, G]: exp f for is, softmax for sn; 0 at the own try), in chunks."""
    V, W = [], []
    for c in range(0, len(a), 4096):
        s = score(a[c:c + 4096].to(dev).float(), T[c:c + 4096].to(dev).float())
        peer = ~F.one_hot(own[c:c + 4096].to(dev), G).bool()
        w = s.exp() * peer if kind == "is" else torch.softmax((s / tau).masked_fill(~peer, float("-inf")), 1)
        V.append((w * y[c:c + 4096].to(dev)).sum(1).clamp(0, 1).cpu())
        W.append(w.cpu())
    return torch.cat(V), torch.cat(W)


def loo(y, own):
    return (y * ~F.one_hot(own, G).bool()).sum(1) / (G - 1)


def permute_peers(y, own):
    """outcomes of each row's peers shuffled among the peer slots; the own slot kept."""
    peers = torch.arange(G).expand(len(y), G)[~F.one_hot(own, G).bool()].view(len(y), G - 1)
    shuf = peers.gather(1, torch.argsort(torch.rand(len(y), G - 1), 1))
    return y.clone().scatter_(1, peers, y.gather(1, shuf))


Pv = len(pick["val"])
v_p = torch.arange(Pv).repeat_interleave(G * K)
v_own = torch.arange(G).repeat_interleave(K).repeat(Pv)
v_y = data["val"]["y"][v_p]
v_yi = v_y.gather(1, v_own[:, None])[:, 0]
v_mixed = (v_y.mean(1) > 0) & (v_y.mean(1) < 1)


def val_ratio(V):
    """MSE / loo MSE over the anchors of mixed validation problems (all 8 tries: the natural class mix)."""
    return float(((v_yi - V) ** 2)[v_mixed].sum() / ((v_yi - loo(v_y, v_own)) ** 2)[v_mixed].sum())


tp = torch.as_tensor(tst.prompt_id.map({p: i for i, p in enumerate(pick["test"])}).values)
t_y, t_own = data["test"]["y"][tp], torch.as_tensor(tst.sample_idx.values)
tst["loo"] = loo(t_y, t_own).numpy()
ans = test_ans[tp.numpy()]
t_same = torch.as_tensor(ans == ans[np.arange(len(ans)), t_own.numpy()][:, None]) & ~F.one_hot(t_own, G).bool()


def ladder(V, W=None, group=True):
    """per relative-position bin: class-weighted advantage variance / loo over mixed problems (bootstrap over problems);
    within-problem AUROC and the pooled within-problem correlation with the Monte Carlo value, both of d = V - loo (a
    leave-one-out baseline is lower for a solved try than for a failed try of the same problem, so V itself ranks them
    backwards; d is the part that depends on the state, 0 for loo; d = V for a readout without peers, group=False; for
    the is readout the total weight and the clipping also move d, so read it against its null row); the mean total peer
    weight (1 when calibrated) and the share of the peer weight on peers with the same final answer, against the
    uniform share."""
    t = tst.assign(d=V.numpy() - (tst.loo if group else 0), e=(tst.y - V.numpy()) ** 2, e0=(tst.y - tst.loo) ** 2)
    if W is not None:
        t["W"] = W.sum(1).numpy()
        t["same_w"] = ((W * t_same).sum(1) / W.sum(1).clamp_min(1e-12)).numpy()
        t["same_u"] = (t_same.sum(1) / (G - 1)).numpy()
    out = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = t[(t.rel >= lo) & (t.rel < hi)]
        tr = b.groupby("trace_id").agg(pid=("prompt_id", "first"), y=("y", "first"), p=("pass_rate", "first"),
                                       d=("d", "mean"), e=("e", "mean"), e0=("e0", "mean"))
        rows = {}
        for pid, g in tr.groupby("pid"):
            s, f = g[g.y == 1], g[g.y == 0]
            if len(s) and len(f):
                q = g.p.iloc[0]
                au = ((s.d.values[:, None] > f.d.values[None]) + 0.5 * (s.d.values[:, None] == f.d.values[None])).mean()
                rows[pid] = {"e": q * s.e.mean() + (1 - q) * f.e.mean(), "e0": q * s.e0.mean() + (1 - q) * f.e0.mean(), "auroc": au}
        r = pd.DataFrame.from_dict(rows, orient="index")
        boot = [r.e.values[i].sum() / r.e0.values[i].sum() for i in (rng.integers(len(r), size=len(r)) for _ in range(1000))]
        c = b[["d", "V"]] - b.groupby("prompt_id")[["d", "V"]].transform("mean")
        out[f"{lo:.2f}-{hi:.2f}"] = {"n_problems": len(r), "ratio_to_loo": float(r.e.sum() / r.e0.sum()),
                                     "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                                     "auroc": float(r.auroc.mean()), "corr_with_mc": float(c.d.corr(c.V)),
                                     **({"peer_weight": float(b.W.mean()), "same_answer_weight": float(b.same_w.mean()),
                                         "same_answer_uniform": float(b.same_u.mean())} if W is not None else {}),
                                     "per_problem": {k: [x["e"], x["e0"]] for k, x in rows.items()}}
    return out


def paired_diff(la, lb):
    """per bin: ratio(a) - ratio(b) with a bootstrap interval over the problems both score."""
    out = {}
    for k in la:
        pa, pb = la[k]["per_problem"], lb[k]["per_problem"]
        ids = sorted(set(pa) & set(pb))
        ea, e0, eb = (np.array([v[ids_k][j] for ids_k in ids]) for v, j in ((pa, 0), (pa, 1), (pb, 0)))
        bs = [(ea[i].sum() - eb[i].sum()) / e0[i].sum() for i in (rng.integers(len(ids), size=len(ids)) for _ in range(1000))]
        out[k] = {"diff": float((ea.sum() - eb.sum()) / e0.sum()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    return out


# ---- fit, select on validation, score on the Monte Carlo problems
res = {"problems": {k: len(v) for k, v in pick.items()}, "test_rows": len(tst), "align_cos": float(cos.mean()),
       "nce_loss_no_information": float(np.log(G) - (G - 1) * np.log((G - 1) / G)), "val": {}, "test": {}}
inputs = {}  # name -> (val anchor, val terminals, test anchor, test terminals)
methods = {}  # key -> (score, kind, inputs name)
for li, l in enumerate(LAYERS):
    inputs[f"layer{l}"] = (data["val"]["A"][..., li, :].reshape(-1, H), data["val"]["T"][:, :, li][v_p],
                           Htest[:, li], data["test"]["T"][:, :, li][tp])
    sc, vloss = train_new(li)
    res["val"][f"new/layer{l}/nce_loss"] = vloss
    methods.update({f"new_is/layer{l}": (sc, "is", f"layer{l}"), f"new_sn/layer{l}": (sc, "sn", f"layer{l}"),
                    f"traj_sn/layer{l}": (train_traj(li), "sn", f"layer{l}"), f"raw_sn/layer{l}": (raw(li), "sn", f"layer{l}")})
inputs["len"] = (data["val"]["t"].reshape(-1, 1).float().log1p(), Tlen["val"][v_p][:, :, None].log1p(),
                 torch.as_tensor(tst.t.values, dtype=torch.float32)[:, None].log1p(), Tlen["test"][tp][:, :, None].log1p())
sc, vloss = train_len()
res["val"]["len/nce_loss"] = vloss
methods.update({"len_is": (sc, "is", "len"), "len_sn": (sc, "sn", "len")})
km = ValueHead.load(KM_HEAD).to(dev).eval() if KM_HEAD.exists() else None
if km is not None:
    kz = lambda a, t: torch.einsum("nz,ngz->ng", km.features(a), km.features(t))
    methods["km_sn/layer32"] = (kz, "sn", "layer32")
for key, (sc, kind, inp) in methods.items():
    va, vT = inputs[inp][:2]
    taus = [1.0] if key.startswith(("new", "len")) else [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    fit = {tau: val_ratio(baseline(sc, va, vT, v_y, v_own, kind, tau)[0]) for tau in taus}
    tau = min(fit, key=fit.get)
    res["val"][key] = {"tau": tau, "mse_over_loo": fit[tau]}
    methods[key] = (sc, kind, inp, tau)
    print(f"[fc] val {key}: tau {tau} mse/loo {fit[tau]:.4f}", flush=True)
res["primary"] = min((k for k in methods if k.startswith("new")), key=lambda k: res["val"][k]["mse_over_loo"])
print(f"[fc] primary (lowest validation MSE among new variants): {res['primary']}", flush=True)
nce = [res["val"][f"new/layer{l}/nce_loss"] for l in LAYERS]
res["primary_label_free"] = f"new_is/layer{LAYERS[int(np.argmin(nce))]}"
print(f"[fc] label-free pick (lowest validation NCE loss, is readout): {res['primary_label_free']}", flush=True)
preds, weights = {}, {}
show = lambda k: print(f"[fc] test {k}: " + " ".join(
    f"{b} {x['ratio_to_loo']:.3f} [{x['ci95'][0]:.3f},{x['ci95'][1]:.3f}] au {x['auroc']:.3f} r {x['corr_with_mc']:.3f}"
    + (f" w {x['peer_weight']:.2f} same {x['same_answer_weight']:.2f}/{x['same_answer_uniform']:.2f}" if "peer_weight" in x else "")
    for b, x in res["test"][k].items()), flush=True)
for key, (sc, kind, inp, tau) in methods.items():
    ta, tT = inputs[inp][2:]
    V, W = baseline(sc, ta, tT, t_y, t_own, kind, tau)
    preds[key], weights[key] = V.numpy(), W.numpy()
    res["test"][key] = ladder(V, W)
    show(key)
    if key.startswith(("new", "len")):
        res["test"][key + "/null"] = ladder(*baseline(sc, ta, tT, permute_peers(t_y, t_own), t_own, kind, tau))
        show(key + "/null")
if km is not None:
    with torch.no_grad():
        V = km.readout.value(km.features(Htest[:, LAYERS.index(32)].to(dev).float())).cpu()
    preds["km_global"] = V.numpy()
    res["test"]["km_global"] = ladder(V, group=False)
    show("km_global")
p = res["primary"]
res["primary_minus_len"] = paired_diff(res["test"][p], res["test"]["len_" + p.split("/")[0].split("_")[1]])
print(f"[fc] {p} minus len (same readout): " + " ".join(f"{b} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]"
                                                        for b, x in res["primary_minus_len"].items()), flush=True)
q = res["primary_label_free"]
res["primary_label_free_minus_len"] = paired_diff(res["test"][q], res["test"]["len_is"])
print(f"[fc] {q} minus len_is: " + " ".join(f"{b} {x['diff']:+.3f} [{x['ci95'][0]:+.3f},{x['ci95'][1]:+.3f}]"
                                          for b, x in res["primary_label_free_minus_len"].items()), flush=True)
np.savez(OUT / "weights.npz", t_y=t_y.numpy(), t_own=t_own.numpy(), **{k.replace("/", "."): v for k, v in weights.items()})
tst[["trace_id", "prompt_id", "split", "sample_idx", "t", "rel", "y", "pass_rate", "V", "loo", "no_try_over_cap"]].to_parquet(
    OUT / "test_rows.parquet")
np.savez(OUT / "preds.npz", trace_id=tst.trace_id.values, t=tst.t.values, **{k.replace("/", "."): v for k, v in preds.items()})
(OUT / "future_contrast.json").write_text(json.dumps(res, indent=1))
