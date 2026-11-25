"""Can the other tries of a problem, weighted by how close their states are to this try's state, give a better
per-state baseline than their plain mean? (branch ssl-diag, exploratory: a Hista-style check, arXiv 2605.29782, held to
the baseline ladder of difficulty_probe.py.)

Data: cf-data stage-A tries, 8 per problem, of one split; problems with >= 1 solved and >= 1 failed try ("mixed"), all
8 tries used (the permutation nulls stay valid under this selection); the forward pass reads each try's first max_len
response tokens. Nothing is fit.
State of try i at position t: the prompt and its first t response tokens (t = 0: the prompt, the same for all tries).
Try i is scored at t when it is still running there (longer than t tokens). Its baseline V_i(t) uses the other 7 tries
only: try i's own prefixes would leak y_i (and the tokens after t) into its own baseline.
Estimators (rows of a weight matrix W with zero diagonal, V = W y):
  uniform        the other 7 tries' mean outcome: 8-try leave-one-out, the null rung of the ladder
  survivors      the mean outcome of the other tries still running at t (a length-so-far value; uniform when none)
  <f>/knn{k}     the mean outcome of the k nearest other tries still running at t by distance f (ties at the k-th
                 distance included; all other tries when none still runs)
  <f>/inv        Hista's weights 1 / d over the same candidates
  hista_exact    Hista's weights 1 / MD over all 7 other tries, on the unscaled post-norm state
Distances between two prefixes at t (MD = Hista's MinDistance of two vector sets: the sum over the larger set, or over
the first set when the sizes are equal, of each vector's distance to the nearest vector of the other set):
  embed, layer<l>, post  MD of 16-token means of the states after each response token, each mean scaled to unit
                 length (embed: the input token embeddings, i.e. token content without context; post: post-norm)
  ngram          1 - Jaccard of the sets of token 4-grams
  numbers        1 - Jaccard of the sets of numbers in the decoded text (Numca's milestones)
Score: MSE of y_i - V_i(t) over scored states (the advantage variance, as in the ladder). Nulls, by permuting outcomes
with the states fixed: "problem" within each problem; "survival" within each problem and survival class at t (it keeps
the length signal and removes only the distance signal; uniform and survivors do not change under it).
Built-in control: at t = 0 all distances are 0, so every estimator equals uniform.

Shapes: N = tries of a problem (8), W = pooled windows, D = hidden size, K = permutations, P = problems.
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from shape_rl.hidden import load_model

POS = [0, 64, 256, 1024, 2048, 4096]
POOL = 16
LAYERS = [8, 16, 24]
FEATS = ["embed"] + [f"layer{l}" for l in LAYERS] + ["post", "post_raw", "ngram", "numbers"]
NUMBER = re.compile(r"\d+(?:[./]\d+)?")


def problems(rollouts, split, n, seed):
    df = pd.concat([pd.read_parquet(f, columns=["prompt_id", "split", "prompt_ids", "sample_ids", "sample_rewards"])
                    for f in sorted(glob.glob(f"{rollouts}/rollout/s*.prompts.parquet"))])
    df = df[(df.split == split) & (df.sample_rewards.map(len) == 8)]
    df = df[df.sample_rewards.map(lambda r: 0 < int((np.asarray(r) == 1).sum()) < len(r))]
    return df.sample(frac=1.0, random_state=seed).head(n).reset_index(drop=True)


@torch.no_grad()
def pooled(model, prompt_ids, resp_ids):
    """-> {name: [W, D] cuda float}: 16-token means of the states after each response token (the last window partial)."""
    ids = torch.tensor([[*prompt_ids, *resp_ids]], device="cuda")
    P, T = len(prompt_ids), len(resp_ids)
    hs = model(input_ids=ids, use_cache=False, output_hidden_states=True, logits_to_keep=1).hidden_states
    W = -(-T // POOL)
    cnt = torch.full((W, 1), float(POOL), device="cuda")
    cnt[-1] = T - POOL * (W - 1)
    out = {}
    for name, l in [("embed", 0)] + [(f"layer{l}", l) for l in LAYERS] + [("post", len(hs) - 1)]:
        x = torch.nn.functional.pad(hs[l][0, P:].float(), (0, 0, 0, W * POOL - T)).view(W, POOL, -1).sum(1) / cnt
        out[name] = torch.nn.functional.normalize(x, dim=-1)
        if name == "post":
            out["post_raw"] = x
    return out


def md(C):
    """Hista's MinDistance from the pairwise distance block C [a, b] of the two sets."""
    return float(C.min(1).values.sum()) if C.shape[0] >= C.shape[1] else float(C.min(0).values.sum())


def jaccard_dist(a, b):
    return 0.0 if not (a or b) else 1.0 - len(a & b) / len(a | b)


def distances(model, tok, r, max_len):
    """-> D [len(POS), len(FEATS), N, N] (row = the scored try), lengths [N]."""
    resp = [list(s) for s in r.sample_ids]
    L = np.array([len(s) for s in resp])
    X = [pooled(model, list(r.prompt_ids), s[:max_len]) for s in resp]
    N = len(resp)
    D = np.zeros((len(POS), len(FEATS), N, N), np.float32)
    for f, name in enumerate(FEATS[:-2]):
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                C = torch.cdist(X[i][name], X[j][name])
                for p, t in enumerate(POS[1:], 1):
                    ni, nj = -(-min(t, L[i], max_len) // POOL), -(-min(t, L[j], max_len) // POOL)
                    D[p, f, i, j] = md(C[:ni, :nj])
    for p, t in enumerate(POS[1:], 1):
        grams = [{tuple(s[k:k + 4]) for k in range(min(t, len(s)) - 3)} for s in resp]
        nums = [set(NUMBER.findall(tok.decode(s[:t]))) for s in resp]
        for i in range(N):
            for j in range(N):
                if i != j:
                    D[p, -2, i, j] = jaccard_dist(grams[i], grams[j])
                    D[p, -1, i, j] = jaccard_dist(nums[i], nums[j])
    return D, L


def weights(D_NN, surv_N, rule, k=0):
    """-> W [N, N]: rows sum to 1, zero diagonal (D_NN is None for uniform and survivors)."""
    N = len(surv_N)
    W = np.zeros((N, N))
    for i in range(N):
        others = np.array([j for j in range(N) if j != i])
        c = others if rule in ("uniform", "hista") or not surv_N[others].any() else others[surv_N[others]]
        if rule in ("uniform", "survivors"):
            W[i, c] = 1 / len(c)
        elif rule == "knn":
            d = D_NN[i, c].astype(float)
            sel = c[d <= np.sort(d)[min(k, len(c)) - 1]]
            W[i, sel] = 1 / len(sel)
        else:  # inv, hista
            d = D_NN[i, c].astype(float)
            w = 1 / (d + 1e-8 + 1e-6 * d.max())
            W[i, c] = w / w.sum()
    return W


def estimators():
    out = [("uniform", "uniform", None, 0), ("survivors", "survivors", None, 0)]
    for f in FEATS:
        if f != "post_raw":
            out += [(f"{f}/knn1", "knn", f, 1), (f"{f}/knn3", "knn", f, 3), (f"{f}/inv", "inv", f, 0)]
    return out + [("hista_exact", "hista", "post_raw", 0)]


def perms(y_PN, cls_PN, K, rng):
    """-> y_PKN: outcomes permuted within each problem and class."""
    P, N = y_PN.shape
    out = np.empty((P, K, N))
    for p in range(P):
        base = np.argsort(cls_PN[p], kind="stable")
        order = np.argsort(rng.random((K, N)) + 10 * cls_PN[p][base][None], axis=1)
        out[p][:, base] = y_PN[p][base][order]
    return out


def ladder(D_PTFNN, L_PN, y_PN, K=500, seed=0):
    rng = np.random.default_rng(seed)
    res = {}
    for p_i, t in enumerate(POS):
        surv = L_PN > t
        m = surv.astype(float)  # scored: still running at t
        nulls = {"problem": perms(y_PN, np.zeros_like(L_PN), K, rng), "survival": perms(y_PN, surv.astype(int), K, rng)}
        row = {"n_scored": int(m.sum()), "share_solved": float((y_PN * m).sum() / m.sum())}
        for name, rule, f, k in estimators():
            W = np.stack([weights(D_PTFNN[p, p_i, FEATS.index(f)] if f else None, surv[p], rule, k) for p in range(len(y_PN))])
            mse = lambda Y: (((Y - np.einsum("pij,p...j->p...i", W, Y)) ** 2) * (m if Y.ndim == 2 else m[:, None])).sum((0, -1)) / m.sum()
            obs = float(mse(y_PN))
            row[name] = {"mse": obs}
            for nl, Y in nulls.items():
                z = mse(Y)
                row[name][f"null_{nl}"] = float(z.mean())
                row[name][f"p_{nl}"] = float((1 + (z <= obs).sum()) / (1 + K))
        res[t] = row
        print(f"[group] t {t}: scored {row['n_scored']} solved {row['share_solved']:.3f} "
              + " ".join(f"{n} {row[n]['mse']:.4f}(p {row[n]['p_survival']:.3f})" for n, *_ in estimators()), flush=True)
    bad = {n: res[0][n]["mse"] for n, *_ in estimators() if abs(res[0][n]["mse"] - res[0]["uniform"]["mse"]) > 1e-9}
    assert not bad, f"t = 0 control failed: uniform {res[0]['uniform']['mse']} vs {bad}"
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=10 ** 9)
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--max_len", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df = problems(a.rollouts, a.split, a.n, a.seed)
    model, tok = load_model(a.model).cuda(), AutoTokenizer.from_pretrained(a.model)
    Ds, Ls = [], []
    for k, r in enumerate(df.itertuples()):
        D, L = distances(model, tok, r, a.max_len)
        Ds.append(D)
        Ls.append(L)
        if k % 50 == 0:
            print(f"[group] {k}/{len(df)} problems", flush=True)
    D, L = np.stack(Ds), np.stack(Ls)
    y = np.stack([np.asarray(r) == 1 for r in df.sample_rewards]).astype(float)
    np.savez(out / "distances.npz", D=D, L=L, y=y, prompt_id=df.prompt_id.values, pos=np.array(POS), feats=np.array(FEATS))
    res = {"split": a.split, "n_problems": len(df), "max_len": a.max_len, "ladder": ladder(D, L, y)}
    (out / "group_value_probe.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
