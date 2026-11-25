"""Forced-answer probe (branch ssl-diag, exploratory control; registered in STATE.md 2026-11-11 before it ran). Not a
method candidate: it uses parsed answer strings and a cue. Question: does the full model, asked mid-response, already
favor the answer its own try will reach?

Held-out validation problems that are mixed at the 8,192-token cap (the first N); 8 stratified anchors per finished try
(finished = ends with a boxed answer within the cap). At an anchor, prefix = the prompt and the try's first t tokens; the
cue "\\n\\nSo the final answer is \\boxed{" is appended and each distinct finished answer a of the problem (its raw boxed
string) is scored by log P(a + "}" | prefix + cue) - log P(a + "}" | prompt + cue). The second term removes the answer's
prior (majority, string length).
Metric: per anchor, AUROC that the finished peers with the same normalized answer outscore those with a different one
(bootstrap over problems), by relative-position bin: all finished anchors; the shared wrong-answer subset (a wrong answer
that another finished try shares); the swap null (the anchor's scores replaced by those of a different-answer try of
the problem at the same anchor index), which must fall below 0.5. Also the ratio over loo of V = softmax_j(s_j) . y_j
on finished anchors with finished peers (descriptive).
Usage: python fa_probe.py D OUT N   (writes OUT/fa_probe.json)
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from ft_common import CAP, G, load_tries, try_meta
from shape_rl.hidden import load_model
from shape_rl.rewards import last_boxed

D, OUT, N = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)
dev, K, BINS = "cuda", 8, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
val = df[(df.split == "val") & ~df.index.isin(mc)].index.tolist()
meta = try_meta(df, val, tok)
mixed = [i for i in range(len(val)) if 0 < meta["y"][i].mean() < 1][:N]
cue = tok.encode("\n\nSo the final answer is \\boxed{", add_special_tokens=False)
model = load_model("Qwen/Qwen3.5-4B").to(dev)
print(f"[fa] {len(mixed)} mixed validation problems; cue {len(cue)} tokens", flush=True)


@torch.no_grad()
def score(prefix, answers):
    """-> {a: log P(a + "}" | prefix + cue)}: one cached forward of prefix + cue, then one short forward per answer."""
    out = model(input_ids=torch.tensor([prefix + cue], device=dev), use_cache=True, logits_to_keep=1)
    first = torch.log_softmax(out.logits[0, -1].float(), -1)
    res = {}
    for a in answers:
        ids = tok.encode(a + "}", add_special_tokens=False)
        lp = float(first[ids[0]])
        if len(ids) > 1:
            o = model(input_ids=torch.tensor([ids[:-1]], device=dev), past_key_values=copy.deepcopy(out.past_key_values), use_cache=True)
            lp += float(torch.log_softmax(o.logits[0].float(), -1)[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].sum())
        res[a] = lp
    return res


@torch.no_grad()
def score_full(prefix, a):
    """the same score from one uncached forward (fail-fast check of the cache path)."""
    ids = tok.encode(a + "}", add_special_tokens=False)
    x = prefix + cue + ids
    lp = torch.log_softmax(model(input_ids=torch.tensor([x], device=dev), use_cache=False).logits[0].float(), -1)
    n = len(prefix) + len(cue)
    return float(lp[torch.arange(n - 1, len(x) - 1), torch.tensor(ids)].sum())


raw = lambda p, g: last_boxed(tok.decode(df.loc[p].sample_ids[g][:CAP]))
p0 = val[mixed[0]]
g0 = int(np.nonzero(meta["fin"][mixed[0]])[0][0])
pre = [*df.loc[p0].prompt_ids, *df.loc[p0].sample_ids[g0][:200]]
check = (score(pre, [raw(p0, g0)])[raw(p0, g0)], score_full(pre, raw(p0, g0)))
print(f"[fa] cache path check: cached {check[0]:.3f} vs full {check[1]:.3f}", flush=True)
# bf16: the cached (recurrent) and full (chunked) linear-attention paths differ by rounding; in float32 they agree to
# 0.000 per token (fa_check.py, job 59686439: bf16 max token diff 0.084 nats), so the bound is 0.25 nats in total
assert abs(check[0] - check[1]) < 0.25, check

rows = []  # (problem, try, anchor index, rel, {raw answer: score - prior}, {try: raw answer})
saved = OUT / "fa_probe_rows.pt"
if saved.exists():  # the scoring is the expensive part: keep it, so a fix of the analysis does not redo it
    rows = torch.load(saved, weights_only=False)
for n_done, i in enumerate(mixed if not rows else []):
    p, r = val[i], df.loc[val[i]]
    fin = meta["fin"][i]
    rw = {g: raw(p, g) for g in range(G) if fin[g]}
    answers = sorted(set(rw.values()))
    prior = score(list(r.prompt_ids), answers)
    for g in rw:
        L = int(meta["L"][i, g])
        for k, t in enumerate(np.minimum(((np.arange(K) + rng.random(K)) / K * L).astype(int), L - 1)):
            sc = score([*r.prompt_ids, *r.sample_ids[g][:t]], answers)
            rows.append((i, g, k, t / L, {a: sc[a] - prior[a] for a in answers}, rw))
    if n_done % 20 == 0:
        print(f"[fa] {n_done + 1}/{len(mixed)} problems, {len(rows)} anchors", flush=True)
if not saved.exists():
    torch.save(rows, saved)

by_key = {(i, g, k): (rel, s) for i, g, k, rel, s, _ in rows}
recs = []
for i, g, k, rel, s, rw in rows:
    ans, y = meta["ans"][i], meta["y"][i]
    peers = [j for j in rw if j != g]
    if not peers:  # every other try ran out of tokens or has no box: nothing to compare
        continue
    same = np.array([ans[j] == ans[g] for j in peers])
    sc = np.array([s[rw[j]] for j in peers])
    rec = {"pid": i, "trace": f"{i}/{g}", "rel": rel, "y": float(y[g]), "q": float(y.mean()),
           "wrong_shared": bool(y[g] == 0 and same.any()), "au": np.nan, "au_swap": np.nan}
    if same.any() and (~same).any():
        rec["au"] = float(((sc[same][:, None] > sc[~same][None]) + 0.5 * (sc[same][:, None] == sc[~same][None])).mean())
        other = [m for m in peers if ans[m] != ans[g] and (i, m, k) in by_key]
        if other:  # swap: the scores of another try's prefix; that try is dropped from the comparison
            m = int(rng.choice(other))
            so, keep = by_key[(i, m, k)][1], np.array([j != m for j in peers])
            sc2, same2 = np.array([so[rw[j]] for j in peers])[keep], same[keep]
            if same2.any() and (~same2).any():
                rec["au_swap"] = float(((sc2[same2][:, None] > sc2[~same2][None]) + 0.5 * (sc2[same2][:, None] == sc2[~same2][None])).mean())
    w = np.exp(sc - sc.max())
    rec["V"], rec["loo"] = float((w / w.sum() * y[peers]).sum()), float(y[peers].mean())
    recs.append(rec)
d = pd.DataFrame(recs)
d.to_parquet(OUT / "fa_probe_anchors.parquet")


def binned(col, mask):
    out = {}
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = d[mask & (d.rel >= lo) & (d.rel < hi) & d[col].notna()].groupby("pid")[col].mean()
        boot = [b.values[rng.integers(len(b), size=len(b))].mean() for _ in range(1000)] if len(b) else [np.nan]
        out[f"{lo:.2f}-{hi:.2f}"] = {"mean": float(b.mean()) if len(b) else float("nan"),
                                     "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], "n": len(b)}
    return out


def ratio():
    out = {}
    t = d.assign(e=(d.y - d.V) ** 2, e0=(d.y - d.loo) ** 2)
    for lo, hi in zip(BINS[:-1], BINS[1:]):
        b = t[(t.rel >= lo) & (t.rel < hi)].groupby("trace").agg(pid=("pid", "first"), y=("y", "first"), q=("q", "first"), e=("e", "mean"), e0=("e0", "mean"))
        E, E0 = [], []
        for _, gp in b.groupby("pid"):
            s_, f_ = gp[gp.y == 1], gp[gp.y == 0]
            if len(s_) and len(f_):
                E.append(gp.q.iloc[0] * s_.e.mean() + (1 - gp.q.iloc[0]) * f_.e.mean())
                E0.append(gp.q.iloc[0] * s_.e0.mean() + (1 - gp.q.iloc[0]) * f_.e0.mean())
        out[f"{lo:.2f}-{hi:.2f}"] = float(np.sum(E) / np.sum(E0)) if E else float("nan")
    return out


everyone = np.ones(len(d), bool)
res = {"problems": len(mixed), "anchors": len(d), "cache_check": check,
       "auroc_all": binned("au", everyone), "auroc_wrong_shared": binned("au", d.wrong_shared.values),
       "auroc_swap_null": binned("au_swap", everyone), "readout_ratio": ratio()}
for k in ("auroc_all", "auroc_wrong_shared", "auroc_swap_null"):
    print(f"[fa] {k}: " + " ".join(f"{b} {x['mean']:.3f} n{x['n']}" for b, x in res[k].items()), flush=True)
print("[fa] readout ratio over loo: " + " ".join(f"{b} {x:.3f}" for b, x in res["readout_ratio"].items()), flush=True)
(OUT / "fa_probe.json").write_text(json.dumps(res, indent=1))
