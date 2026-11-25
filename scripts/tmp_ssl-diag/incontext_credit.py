"""In-context credit from the other tries (branch ssl-diag, exploratory diagnostic; registered in STATE.md 2026-11-11
before it ran; the Fable adviser's bets 1 and 3). Not a method: a training-free ceiling for "a forward pass that can
see the other tries carries the value mid-response".

Fresh problems: the cf-data test split without the 272 Monte Carlo problems, graded at 8,192 tokens, mixed only.
For try g of problem i, C(S) = the problem's chat prompt with the responses of the tries in S inserted into the user
turn as "earlier attempts" (no outcome shown); r_t(S) = log pi(x_t | C(S), x_<t) for the try's own response tokens x
(vLLM prompt log-probabilities). Contexts per try (seeded per problem):
  pos, neg     k solved / k failed other tries, k = min(2, #solved peers, #failed peers); none when k = 0
  spos, sneg   the same after permuting the peers' rewards within the problem (shuffled control)
  cpos, cneg   pos / neg with each attempt cut at 75% of its tokens (no boxed answer in context)
  cons, null   4 random other tries of the problem / 4 random tries of another mixed problem (no reward used)
Bet 1: a_t = r_t(pos) - r_t(neg); S(t) = sum_{t' < t} a_t'; V = sigmoid(logit(loo) + beta S(t)), loo = the plain mean
  of the 7 other tries' rewards; one beta per position bin, chosen on one half of the problems and scored on the other
  (both ways). Controls: shuffled, cut (the same with spos/sneg, cpos/cneg) and length (beta t instead of beta S).
  Tries with k = 0 keep V = loo in every variant.
Bet 3: c_t = r_t(cons) - r_t(null); within-problem AUROC of the mean of c over the prefix (and of its sum), solved
  against failed tries.
Anchors: 8 stratified positions per try. Score: the class-weighted squared-error ratio over loo per relative-position
bin (per-try means first), finished anchor tries (primary) and all anchor tries; the point estimate averages 20 random
halvings; 95% intervals from 200 problem bootstraps of the whole cross-fit. A planted-signal test passed (2026-11-11).
Usage: python incontext_credit.py D OUT score SHARD NSHARDS [N]   (OUT/shard{SHARD}.pt, resumable; N = smoke limit)
       python incontext_credit.py D OUT analyze NSHARDS              (OUT/incontext_credit.json)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from ft_common import CAP, G, load_tries, try_meta

D, OUT, MODE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
OUT.mkdir(parents=True, exist_ok=True)
BINS, K, KCONS, MAXLEN, MAXQ = [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0], 8, 4, 49152, 48
CTX = ("pos", "neg", "spos", "sneg", "cpos", "cneg", "cons", "null")
SEP = "<|im_end|>\n<|im_start|>assistant\n"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
fresh = df[(df.split == "test") & ~df.index.isin(mc)].index.tolist()
meta = try_meta(df, fresh, tok)
mixed = [i for i in range(len(fresh)) if 0 < meta["y"][i].mean() < 1]


def response(i, g):
    return [int(x) for x in df.loc[fresh[i]].sample_ids[g][:CAP]]


def plan(i):
    """-> {g: {context name: [(problem, try, kept fraction)]}} for the 8 tries of problem i (seeded by i)."""
    rng = np.random.default_rng(i)
    y = meta["y"][i]
    other = mixed[(mixed.index(i) + 1 + int(rng.integers(len(mixed) - 1))) % len(mixed)]
    out = {}
    for g in range(G):
        peers = np.array([j for j in range(G) if j != g])
        lab = y[peers]
        perm = rng.permutation(lab)
        k = int(min(2, lab.sum(), (1 - lab).sum()))
        pick = lambda labels, v: [int(j) for j in rng.permutation(peers[labels == v])[:k]]
        pos, neg, spos, sneg = pick(lab, 1), pick(lab, 0), pick(perm, 1), pick(perm, 0)
        c = {}
        if k:
            c = {"pos": [(i, j, 1.0) for j in pos], "neg": [(i, j, 1.0) for j in neg], "spos": [(i, j, 1.0) for j in spos],
                 "sneg": [(i, j, 1.0) for j in sneg], "cpos": [(i, j, 0.75) for j in pos], "cneg": [(i, j, 0.75) for j in neg]}
        c["cons"] = [(i, int(j), 1.0) for j in rng.choice(peers, KCONS, replace=False)]
        c["null"] = [(other, int(j), 1.0) for j in rng.choice(G, KCONS, replace=False)]
        out[g] = c
    return out


def context(i, attempts, room):
    """token ids of problem i's chat prompt with the attempts in its user turn, up to the response; all attempts are cut
    by the same factor when the context would exceed `room` tokens."""
    user, rest = tok.decode(df.loc[fresh[i]].prompt_ids).split(SEP)
    ids = [response(p, j) for p, j, _ in attempts]
    keep = [int(f * len(x)) for (_, _, f), x in zip(attempts, ids)]
    shrink = 1.0
    while True:
        texts = [tok.decode(x[: int(n * shrink)], skip_special_tokens=True) for x, n in zip(ids, keep)]
        att = "".join(f"\n\nAttempt {n + 1}:\n{s}" for n, s in enumerate(texts))
        out = tok.encode(f"{user}\n\nHere are {len(texts)} earlier attempts at this problem.{att}\n\nNow write your own solution.{SEP}{rest}",
                         add_special_tokens=False)
        if len(out) <= room:
            return out
        shrink *= 0.9


def score(shard, nshards, limit):
    from vllm import LLM, SamplingParams, TokensPrompt
    from vllm.sampling_params import RequestOutputKind
    from shape_rl.hidden import load_model

    # longest problems first, so that a memory limit shows in the first minutes
    mine = sorted([i for n, i in enumerate(mixed) if n % nshards == shard], key=lambda i: -int(meta["L"][i].sum()))[:limit]
    f = OUT / f"shard{shard}.pt"
    res = torch.load(f, weights_only=False) if f.exists() else {}
    llm = LLM(model="Qwen/Qwen3.5-4B", dtype="bfloat16", max_model_len=MAXLEN, enable_prefix_caching=False, seed=0,
              gpu_memory_utilization=0.75, max_num_batched_tokens=8192, max_num_seqs=32, limit_mm_per_prompt={"image": 0, "video": 0})
    sp = SamplingParams(max_tokens=1, prompt_logprobs=0, detokenize=False, output_kind=RequestOutputKind.FINAL_ONLY)
    eng = llm.llm_engine
    # fail fast: the chat template round-trips, and vLLM's prompt log-probabilities line up with a plain HF forward. The HF
    # model loads after vLLM's engine process has started, so CUDA is not yet initialized when vLLM forks it.
    i0 = mixed[0]
    assert tok.encode(tok.decode(df.loc[fresh[i0]].prompt_ids), add_special_tokens=False) == [int(x) for x in df.loc[fresh[i0]].prompt_ids]
    g0 = int(np.argmin(meta["L"][i0]))
    n0 = len(df.loc[fresh[i0]].prompt_ids)
    ids0 = [int(x) for x in df.loc[fresh[i0]].prompt_ids] + response(i0, g0)
    model = load_model("Qwen/Qwen3.5-4B").to("cuda")
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=torch.tensor([ids0], device="cuda")).logits[0].float(), -1)
    hf = lp[torch.arange(n0 - 1, len(ids0) - 1), torch.tensor(ids0[n0:])].cpu().numpy()
    del model, lp
    torch.cuda.empty_cache()

    def logprobs(out, ids, n):
        return np.array([out.prompt_logprobs[p][ids[p]].logprob for p in range(n, len(ids))], dtype=np.float32)

    eng.add_request("check", TokensPrompt(prompt_token_ids=ids0), sp)
    while eng.has_unfinished_requests():
        for out in eng.step():
            v = logprobs(out, ids0, n0)
    diff = np.abs(v - hf)
    print(f"[ic] alignment check on {len(hf)} tokens: mean |vLLM - HF| {diff.mean():.4f}, max {diff.max():.3f}", flush=True)
    assert diff.mean() < 0.1, diff.mean()  # a shifted position gives several nats

    todo = [(i, g, name, att) for i in mine for g, c in plan(i).items() if (i, g) not in res for name, att in c.items()]
    print(f"[ic] shard {shard}/{nshards}: {len(mine)} problems, {len(todo)} contexts to score ({len(res)} tries done)", flush=True)
    part, need = {}, {(i, g): len(plan(i)[g]) for i in mine for g in range(G)}
    live, it, last, t0, done = {}, iter(todo), time.time(), time.time(), 0
    while True:
        while len(live) < MAXQ:
            nxt = next(it, None)
            if nxt is None:
                break
            i, g, name, att = nxt
            resp = response(i, g)
            ctx = context(i, att, MAXLEN - len(resp) - 8)
            rid = f"{i}/{g}/{name}"
            live[rid] = (i, g, name, ctx + resp, len(ctx))
            eng.add_request(rid, TokensPrompt(prompt_token_ids=ctx + resp), sp)
        if not live:
            break
        for out in eng.step():
            i, g, name, ids, n = live.pop(out.request_id)
            part.setdefault((i, g), {})[name] = logprobs(out, ids, n).astype(np.float16)
            done += 1
            if len(part[(i, g)]) == need[(i, g)]:
                res[(i, g)] = part.pop((i, g))
        if time.time() - last > 300:
            torch.save(res, f.with_suffix(".tmp"))
            f.with_suffix(".tmp").rename(f)
            last = time.time()
            print(f"[ic] {done}/{len(todo)} contexts, {len(res)} tries, {(time.time() - t0) / 60:.1f} min", flush=True)
    torch.save(res, f.with_suffix(".tmp"))
    f.with_suffix(".tmp").rename(f)
    print(f"[ic] shard {shard} done: {len(res)} tries in {(time.time() - t0) / 60:.1f} min", flush=True)


def analyze(nshards):
    res = {}
    for s in range(nshards):
        res.update(torch.load(OUT / f"shard{s}.pt", weights_only=False))
    cols = {k: [] for k in ("p", "g", "fin", "b", "y", "q", "loo", "t", "has", "S_main", "S_shuf", "S_cut", "c_sum", "c_mean")}
    cs = lambda a, b: np.concatenate([[0.0], np.cumsum(a.astype(np.float64) - b.astype(np.float64))])
    complete = [i for i in mixed if all((i, g) in res for g in range(G))]
    print(f"[ic] {len(complete)} of {len(mixed)} problems fully scored", flush=True)
    for i in complete:
        y, fin, L = meta["y"][i], meta["fin"][i], meta["L"][i]
        rng = np.random.default_rng(10_000 + i)
        for g in range(G):
            r = res[(i, g)]
            has = "pos" in r
            S = {v: cs(r[a], r[b]) if has else np.zeros(L[g] + 1) for v, (a, b) in
                 {"main": ("pos", "neg"), "shuf": ("spos", "sneg"), "cut": ("cpos", "cneg")}.items()}
            C = cs(r["cons"], r["null"])
            assert len(C) == L[g] + 1, (i, g, len(C), L[g])
            for t in np.minimum(((np.arange(K) + rng.random(K)) / K * L[g]).astype(int), L[g] - 1):
                vals = dict(p=i, g=g, fin=bool(fin[g]), b=int(np.searchsorted(BINS, t / L[g], side="right") - 1), y=float(y[g]),
                            q=float(y.mean()), loo=float(np.delete(y, g).mean()), t=int(t), has=has, S_main=S["main"][t],
                            S_shuf=S["shuf"][t], S_cut=S["cut"][t], c_sum=C[t], c_mean=C[t] / max(int(t), 1))
                for k, v in vals.items():
                    cols[k].append(v)
    A = {k: np.array(v) for k, v in cols.items()}
    probs = np.array(sorted(set(A["p"].tolist())))
    pix = np.searchsorted(probs, A["p"])  # problem index per anchor
    tid = pix * G + A["g"]  # try index per anchor
    logit = np.log(np.clip(A["loo"], 1e-6, 1 - 1e-6) / np.clip(1 - A["loo"], 1e-6, 1))
    grid = np.concatenate([[0.0], np.geomspace(1e-5, 10, 31), -np.geomspace(1e-5, 10, 31)])
    feats = {"main": A["S_main"], "shuffled": A["S_shuf"], "cut": A["S_cut"], "length": A["t"].astype(float)}
    rng = np.random.default_rng(0)
    NB = 200

    def per_problem(err, m):
        """class-weighted error per problem from per-anchor errors on mask m; NaN where a class is missing."""
        n = np.bincount(tid[m], minlength=len(probs) * G)
        e = np.bincount(tid[m], err, minlength=len(probs) * G) / np.maximum(n, 1)
        yt = np.bincount(tid[m], A["y"][m], minlength=len(probs) * G) / np.maximum(n, 1)
        q = np.bincount(pix[m], A["q"][m], minlength=len(probs)) / np.maximum(np.bincount(pix[m], minlength=len(probs)), 1)
        e, yt, n = e.reshape(-1, G), yt.reshape(-1, G), n.reshape(-1, G)
        s1, s0 = (n > 0) & (yt == 1), (n > 0) & (yt == 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            E = q * (e * s1).sum(1) / s1.sum(1) + (1 - q) * (e * s0).sum(1) / s0.sum(1)
        return np.where(s1.any(1) & s0.any(1), E, np.nan)

    def ratio(Ep, E0p, w):
        ok = ~np.isnan(E0p)
        return float((w * np.nan_to_num(Ep))[ok].sum() / (w * E0p)[ok].sum())

    def crossfit(Eg, E0p, w, rng):
        """Eg: [grid, problems]; the mean over two halves of the ratio with beta chosen on the other half."""
        idx = np.repeat(np.arange(len(w)), w.astype(int))
        perm = rng.permutation(idx)
        out = []
        for a, b in ((perm[: len(perm) // 2], perm[len(perm) // 2:]), (perm[len(perm) // 2:], perm[: len(perm) // 2])):
            wa, wb = np.bincount(a, minlength=len(w)), np.bincount(b, minlength=len(w))
            k = int(np.argmin([ratio(Eg[j], E0p, wa) for j in range(len(grid))]))
            out.append((ratio(Eg[k], E0p, wb), float(grid[k])))
        return float(np.mean([o[0] for o in out])), [o[1] for o in out]

    def auroc_pp(x, m):
        vals = np.full(len(probs), np.nan)
        for k in range(len(probs)):
            mm = m & (pix == k)
            if not mm.any():
                continue
            tr = np.unique(A["g"][mm])
            s = np.array([x[mm][A["g"][mm] == g].mean() for g in tr])
            yy = np.array([A["y"][mm][A["g"][mm] == g][0] for g in tr])
            if (yy == 1).any() and (yy == 0).any():
                a, c = s[yy == 1], s[yy == 0]
                vals[k] = ((a[:, None] > c[None]) + 0.5 * (a[:, None] == c[None])).mean()
        return vals

    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    out = {"problems": len(probs), "anchors": int(len(A["p"])), "tries_without_contexts": float(np.mean(~A["has"]))}
    for name, rows in (("finished", A["fin"]), ("all", np.ones(len(A["p"]), bool))):
        out[name] = {}
        for b in range(len(BINS) - 1):
            key, m = f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}", rows & (A["b"] == b)
            E0p = per_problem((A["y"][m] - A["loo"][m]) ** 2, m)
            r = {}
            for v, x in feats.items():
                V = lambda beta: np.where(A["has"][m], 1 / (1 + np.exp(-(logit[m] + beta * x[m]))), A["loo"][m])
                Eg = np.stack([per_problem((A["y"][m] - V(beta)) ** 2, m) for beta in grid])
                fits = [crossfit(Eg, E0p, np.ones(len(probs)), np.random.default_rng(s)) for s in range(20)]  # 20 random splits
                est, betas = float(np.mean([f[0] for f in fits])), fits[0][1]
                boot = [crossfit(Eg, E0p, np.bincount(rng.integers(len(probs), size=len(probs)), minlength=len(probs)).astype(float), rng)[0] for _ in range(NB)]
                r[f"bet1_{v}"] = {"ratio": est, "ci95": ci(boot), "betas": betas}
            for v, x in (("bet3_mean", A["c_mean"]), ("bet3_sum", A["c_sum"]), ("bet1_S_auroc", A["S_main"])):
                pp = auroc_pp(x, m)
                ok = pp[~np.isnan(pp)]
                r[v] = {"auroc": float(ok.mean()), "ci95": ci([rng.choice(ok, len(ok)).mean() for _ in range(NB)]), "n": int(len(ok))}
            out[name][key] = r
            print(f"[ic] {name} {key}: " + " | ".join(f"{k} {v.get('ratio', v.get('auroc')):.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]"
                                                   for k, v in r.items()), flush=True)
    (OUT / "incontext_credit.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    if MODE == "score":
        score(int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6]) if len(sys.argv) > 6 else None)
    else:
        analyze(int(sys.argv[4]))
