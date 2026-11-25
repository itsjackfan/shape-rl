"""Token-level ending targets on fresh problems (branch ssl-diag, exploratory, CPU; registered in STATE.md 2026-11-11
before it ran). The parsed answers only grade; the oracle row is the excluded parsed-answer target, for reference.

Fresh problems: the cf-data test split without the 272 Monte Carlo problems (never used before), graded at 8,192 tokens.
Similarity of two tries' endings (both finished with a boxed answer within the cap):
  last8      Jaccard of the multisets of the last 8 response tokens
  tfidf64    cosine of TF-IDF vectors of the last 64 response tokens, IDF within the problem over its 8 endings and its
             prompt, idf = log(10 / (1 + document frequency)): tokens in every ending (box, stop token) get about 0
  consensus  Jaccard of the token 3-grams of the last 64 response tokens that 2 to 6 of the problem's 8 tries contain
             (registered 2026-11-11 04:08 EST): content that splits the group into clusters, with no position chosen
Metrics: same-answer AUROC per finished anchor try (all; shared wrong answer, the primary); the readout ratio over loo
(class-weighted, finished anchor tries of mixed problems) with a perfect forecast of the own ending, for
  softmax   w_j = softmax_j(sim_ij / temp) over the 7 peers
  slot      the same plus a "no peer matches" slot exp(theta / temp) with value 0: V = sum_j e_j y_j / (sum_j e_j + e_0)
  (best over a small grid of temp and theta: a capacity check, not a fit), and the answer oracle (mean reward of the
  same-answer peers, 0 if none).
Usage: python token_target_check.py D OUT
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from ft_common import CAP, G, load_tries, try_meta

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
fresh = df[(df.split == "test") & ~df.index.isin(mc)].index.tolist()
meta = try_meta(df, fresh, tok)
y, fin, ans = meta["y"], meta["fin"], meta["ans"]
print(f"[token] fresh problems {len(fresh)}; mixed {int(((y.mean(1) > 0) & (y.mean(1) < 1)).sum())}", flush=True)


def sims(p):
    """-> {name: [G, G] similarity of the endings of problem p's tries}."""
    r = df.loc[p]
    ends = [list(s[:CAP]) for s in r.sample_ids]
    last8 = [Counter(e[-8:]) for e in ends]
    J = np.array([[sum((last8[a] & last8[b]).values()) / max(sum((last8[a] | last8[b]).values()), 1) for b in range(G)] for a in range(G)])
    docs = [Counter(e[-64:]) for e in ends]
    dfreq = Counter(t for d in docs + [Counter(r.prompt_ids)] for t in d)
    idf = {t: np.log(10 / (1 + n)) for t, n in dfreq.items()}
    vocab = sorted(set(t for d in docs for t in d))
    ix = {t: k for k, t in enumerate(vocab)}
    V = np.zeros((G, len(vocab)))
    for a, d in enumerate(docs):
        for t, c in d.items():
            V[a, ix[t]] = c * max(idf[t], 0.0)
    V /= np.linalg.norm(V, axis=1, keepdims=True).clip(1e-12)
    grams = [set(tuple(e[-64:][k:k + 3]) for k in range(max(len(e[-64:]) - 2, 0))) for e in ends]
    gdf = Counter(gm for gs in grams for gm in gs)
    keep = [{gm for gm in gs if 2 <= gdf[gm] <= G - 2} for gs in grams]
    C = np.array([[len(keep[a] & keep[b]) / max(len(keep[a] | keep[b]), 1) for b in range(G)] for a in range(G)])
    return {"last8": J, "tfidf64": V @ V.T, "consensus": C}


temps, thetas = [0.02, 0.05, 0.1, 0.2], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
stats = {n: {"au_all": [], "au_ws": [], "E": {}, "E0": 0.0} for n in ("last8", "tfidf64", "consensus")}
oracle = {"E": 0.0}
for i, p in enumerate(fresh):
    S = sims(p)
    mixed = 0 < y[i].mean() < 1
    q = y[i].mean()
    for name, M in S.items():
        st = stats[name]
        e = {}  # (kind, temp, theta) -> {class: [squared errors]}
        e0, eo = {1: [], 0: []}, {1: [], 0: []}
        for g in range(G):
            if not fin[i, g]:
                continue
            pj = np.array([j for j in range(G) if j != g])
            fj = fin[i, pj]
            same, diff = (ans[i, pj] == ans[i, g]) & fj, (ans[i, pj] != ans[i, g]) & fj
            sc = M[g, pj]
            if same.any() and diff.any():
                a_ = float(((sc[same][:, None] > sc[diff][None]) + 0.5 * (sc[same][:, None] == sc[diff][None])).mean())
                st["au_all"].append(a_)
                if y[i, g] == 0:
                    st["au_ws"].append(a_)
            if not mixed:
                continue
            yj = y[i, pj]
            c = int(y[i, g])
            e0[c].append((y[i, g] - yj.mean()) ** 2)
            if name == "last8":
                sm = ans[i, pj] == ans[i, g]
                eo[c].append((y[i, g] - (yj[sm].mean() if sm.any() else 0.0)) ** 2)
            for tp in temps:
                w = np.exp((sc - sc.max()) / tp)
                e.setdefault(("softmax", tp, None), {1: [], 0: []})[c].append((y[i, g] - (w * yj).sum() / w.sum()) ** 2)
                for th in thetas:
                    w = np.exp(sc / tp)
                    e.setdefault(("slot", tp, th), {1: [], 0: []})[c].append((y[i, g] - (w * yj).sum() / (w.sum() + np.exp(th / tp))) ** 2)
        if mixed and e0[1] and e0[0]:
            st["E0"] += q * np.mean(e0[1]) + (1 - q) * np.mean(e0[0])
            for k, v in e.items():
                st["E"][k] = st["E"].get(k, 0.0) + q * np.mean(v[1]) + (1 - q) * np.mean(v[0])
            if name == "last8":
                oracle["E"] += q * np.mean(eo[1]) + (1 - q) * np.mean(eo[0])
                oracle["E0"] = oracle.get("E0", 0.0) + q * np.mean(e0[1]) + (1 - q) * np.mean(e0[0])
res = {"fresh_problems": len(fresh), "oracle_ratio": oracle["E"] / oracle["E0"]}
for name, st in stats.items():
    r = {k: v / st["E0"] for k, v in st["E"].items()}
    best_soft = min((v, k) for k, v in r.items() if k[0] == "softmax")
    best_slot = min((v, k) for k, v in r.items() if k[0] == "slot")
    res[name] = {"auroc_all": float(np.mean(st["au_all"])), "auroc_wrong_shared": float(np.mean(st["au_ws"])), "n_wrong_shared": len(st["au_ws"]),
                 "readout_softmax_best": [best_soft[0], list(best_soft[1])], "readout_slot_best": [best_slot[0], list(best_slot[1])]}
    print(f"[token] {name}: AUROC all {res[name]['auroc_all']:.3f}, shared wrong answer {res[name]['auroc_wrong_shared']:.3f} (n {len(st['au_ws'])}); "
          f"readout with a perfect own-ending forecast: softmax {best_soft[0]:.3f} {best_soft[1][1:]}, with the no-match slot {best_slot[0]:.3f} {best_slot[1][1:]}", flush=True)
print(f"[token] answer oracle {res['oracle_ratio']:.3f}", flush=True)
(OUT / "token_target_check.json").write_text(json.dumps(res, indent=1, default=str))
