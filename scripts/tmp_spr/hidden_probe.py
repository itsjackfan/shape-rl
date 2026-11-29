"""spr-attn-hidden-state-probe: can the state before a high-attention token tell whether that token is causal?
Labels (spr-attn-split-tests, correct traces, response index t of the cut response): loo-tokens gives each high-attention token
its own p_correct drop; shapley-tokens gives ridge credit on token membership. causal = loo drop >= 0.25 or (credit >= 0.05 and
some set holding it halves p_correct); not causal = loo drop <= 0, credit <= 0 and no halving set. Random tokens (loo-random)
with the same rule give a second, unselected pool.
Features (spr-attn-hidden-state-probe, states/): h[t-1] = state that predicts r_t (predictive), h[t] = state after r_t,
q_attn[t-1] = query attention stats of the previous position; baselines: position, token type, received attention of r_t
(spr-attn-reg-poc, future-dependent: a baseline only). SPR: encoder f, transition g, BYOL target f_ema; cos(g(f(h_t)), f_ema(h_t+k)),
k ~ U[1, K]; then the same probe on f(h[t-1]) and g(f(h[t-1])).
  python scripts/tmp_spr/hidden_probe.py [--spr]    (GPU used for --spr if present)
Shapes: N labeled tokens, D hidden, Z latent, B batch."""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from safetensors.numpy import load_file
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer

from shape_rl.attr import kept

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
SW, ST, AR = ROOT / "spr-attn-split-tests", ROOT / "spr-attn-hidden-state-probe", ROOT / "spr-attn-reg-poc"
p = argparse.ArgumentParser()
p.add_argument("--spr", action="store_true")
p.add_argument("--K", type=int, default=16)
p.add_argument("--epochs", type=int, default=3)
args = p.parse_args()


def sets(v):
    df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{SW}/{v}/attr/s*_c*.parquet"))), ignore_index=True)
    ref = df[df.starts.map(len) == 0].set_index("trace_id")
    d = df[df.starts.map(len) > 0].copy()
    d["dp"] = ref.p_correct.reindex(d.trace_id).values - d.p_correct
    return d


def labels():
    loo, sh, rnd = sets("loo-tokens"), sets("shapley-tokens"), sets("loo-random")
    rows = []
    for (tid, g), pool in [(x, "attn") for x in loo.groupby("trace_id")] + [(x, "random") for x in rnd.groupby("trace_id")]:
        for st, dp, T, pid in zip(g.starts, g.dp, g["T"], g.prompt_id):
            rows.append(dict(trace_id=tid, prompt_id=pid, t=int(st[0]), T=int(T), loo=dp, pool=pool))
    L = pd.DataFrame(rows)
    cred, halve = {}, {}
    for tid, g in sh.groupby("trace_id"):
        toks = sorted({s for st in g.starts for s in st}); ix = {s: i for i, s in enumerate(toks)}
        M = np.zeros((len(g), len(toks)))
        for k, st in enumerate(g.starts):
            M[k, [ix[s] for s in st]] = 1
        c = Ridge(alpha=1.0).fit(M, g.dp.values).coef_ if g.dp.std() > 0 else np.zeros(len(toks))
        for s, i in ix.items():
            cred[tid, s], halve[tid, s] = c[i], bool((g.dp.values[M[:, i] > 0] >= .5).any())
    L["credit"] = [cred.get((a, b), np.nan) for a, b in zip(L.trace_id, L.t)]
    L["halving"] = [halve.get((a, b), False) for a, b in zip(L.trace_id, L.t)]
    pos = (L.loo >= .25) | ((L.credit >= .05) & L.halving)
    neg = (L.loo <= 0) & ~L.halving & ((L.credit <= 0) | L.credit.isna())
    L["y"] = np.where(pos, 1, np.where(neg, 0, -1))
    return L[(L.y >= 0) & (L.t >= 1)].reset_index(drop=True)


L = labels()
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])
H, HC, Q, ids, ra, seqs = {}, {}, {}, {}, {}, {}
want = set(L.trace_id)
for f in sorted(glob.glob(f"{ST}/entropy/s*_c*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "ids", "T", "s_offset"])
    st = load_file(ST / "states" / f"{Path(f).stem}.safetensors")
    for r in df[df.trace_id.isin(want)].itertuples():
        h = st["h"][r.s_offset:r.s_offset + r.T]
        seqs[r.trace_id], ids[r.trace_id] = h, np.asarray(r.ids)
        Q[r.trace_id] = st["q_attn"][r.s_offset:r.s_offset + r.T].reshape(r.T, -1)
for f in sorted(glob.glob(f"{AR}/entropy/s*_c*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "P", "T", "offset"])
    a = load_file(AR / "heads" / f"{Path(f).stem}.safetensors")["dist"].astype(np.float32).mean((1, 2))
    for r in df[df.trace_id.isin(want)].itertuples():
        ra[r.trace_id] = a[r.offset + r.P:r.offset + r.P + r.T]
L = L[L.trace_id.isin(seqs.keys() & ra.keys())].reset_index(drop=True)
tt = lambda s: [s.isdigit(), s.strip() in {".", ",", ":", ";", "$.", "$,"}, "\n" in s, s.strip() == "", s.strip().isalpha()]
X = {"h[t-1] (predictive)": np.stack([seqs[a][b - 1] for a, b in zip(L.trace_id, L.t)]).astype(np.float32),
     "h[t] (the token itself)": np.stack([seqs[a][b] for a, b in zip(L.trace_id, L.t)]).astype(np.float32),
     "query attention of t-1": np.stack([Q[a][b - 1] for a, b in zip(L.trace_id, L.t)]).astype(np.float32)}
B = {"position": np.c_[L.t / L["T"], np.log(L["T"])],
     "token type": np.array([tt(texts[ids[a][b]]) for a, b in zip(L.trace_id, L.t)], float),
     "received attention of t (future)": np.array([[ra[a][b]] for a, b in zip(L.trace_id, L.t)])}
B["position + token type"] = np.c_[B["position"], B["token type"]]


def auroc(Xn, mask, wide):
    y, g = L.y.values[mask], L.prompt_id.values[mask]
    s = np.zeros(mask.sum())
    m = (lambda: make_pipeline(StandardScaler(), PCA(64), LogisticRegression(C=0.1, max_iter=3000))) if wide else \
        (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)))
    for a, b in GroupKFold(5).split(Xn[mask], y, g):
        s[b] = m().fit(Xn[mask][a], y[a]).predict_proba(Xn[mask][b])[:, 1]
    return roc_auc_score(y, s), s


R = {"counts": L.groupby(["pool", "y"]).size().astype(int).to_dict().__repr__()}
print(L.groupby(["pool", "y"]).size().rename("n").to_string())
for pool, mask in (("high-attention tokens", L.pool.values == "attn"), ("high-attention + random tokens", np.ones(len(L), bool))):
    R[pool] = {}
    for name, Xn in {**B, **X}.items():
        R[pool][name] = auroc(Xn, mask, Xn.shape[1] > 64)[0]
    _, sb = auroc(B["position + token type"], mask, False)
    sh = np.zeros(len(L)); sh[mask] = auroc(X["h[t-1] (predictive)"], mask, True)[1]  # out-of-fold state score
    R[pool]["h[t-1] stacked on position + token type"] = auroc(np.c_[B["position + token type"], sh], mask, False)[0]
    print(f"\n{pool}:"); [print(f"  AUROC {k:45s} {v:.3f}") for k, v in R[pool].items()]

if args.spr:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    D, Z = next(iter(seqs.values())).shape[1], 128
    mlp = lambda i, o: torch.nn.Sequential(torch.nn.Linear(i, 512), torch.nn.GELU(), torch.nn.Linear(512, o))
    f, g, pred = mlp(D, Z).to(dev), mlp(Z, Z).to(dev), mlp(Z, Z).to(dev)
    f_ema = mlp(D, Z).to(dev); f_ema.load_state_dict(f.state_dict()); f_ema.requires_grad_(False)
    opt = torch.optim.AdamW([*f.parameters(), *g.parameters(), *pred.parameters()], lr=3e-4)
    tr = list(seqs)
    for ep in range(args.epochs):
        tot, n = 0.0, 0
        for i in np.random.default_rng(ep).permutation(len(tr)):
            h_TD = torch.tensor(seqs[tr[i]], dtype=torch.float32, device=dev)
            T = len(h_TD)
            if T <= args.K + 1:
                continue
            t_B = torch.randint(0, T - args.K, (256,), device=dev); k_B = torch.randint(1, args.K + 1, (256,), device=dev)
            p_BZ = pred(g(f(h_TD[t_B])))
            with torch.no_grad():
                y_BZ = f_ema(h_TD[t_B + k_B])
            loss = 2 - 2 * torch.nn.functional.cosine_similarity(p_BZ, y_BZ, -1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                for a, b in zip(f_ema.parameters(), f.parameters()):
                    a.mul_(0.99).add_(b, alpha=0.01)
            tot, n = tot + loss.item(), n + 1
        print(f"[spr] epoch {ep + 1}: loss {tot / n:.4f}", flush=True)
    with torch.no_grad():
        hp = torch.tensor(X["h[t-1] (predictive)"], device=dev)
        Zs = {"SPR f(h[t-1])": f(hp).cpu().numpy(), "SPR g(f(h[t-1])) (predicted next latent)": g(f(hp)).cpu().numpy()}
    for pool, mask in (("high-attention tokens", L.pool.values == "attn"), ("high-attention + random tokens", np.ones(len(L), bool))):
        for name, Xn in Zs.items():
            R[pool][name] = auroc(Xn, mask, True)[0]
            print(f"  [{pool}] AUROC {name:45s} {R[pool][name]:.3f}")
(ROOT / "spr-compile" / "hidden_probe.json").write_text(json.dumps(R, indent=1))
