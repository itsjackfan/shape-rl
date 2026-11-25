"""Post-hoc checks of the supervised trunk ceiling (branch ssl-diag, exploratory CONTROL; the Fable adviser's checks;
registered in STATE.md 2026-11-11 before it ran). Reads the selected adapter of value_ceiling.py (OUT/run/adapter.pt).
(1) Memorization: the same class-weighted ratio over loo on 300 of its own training problems (in-sample), to set beside
    the held-out ratio of value_ceiling.json: a low training ratio with a held-out ratio near 1 means a data limit.
(2) What it learned (read only if it passed): on the 272 Monte Carlo problems (graded at 16,384 tokens; the reader was
    trained at 8,192), at each try's 16 measured states, the within-try Pearson correlation of V = sigmoid(logit(loo) + h)
    with the sampled state value, and the share of the reader's total movement along a try that sits in its largest
    step between consecutive states (abrupt error events give a large share; drift gives a small one), next to the
    same share for the sampled values.
(3) For the step-credit bench (added 2026-11-11 before it ran, the adviser's request): the reader's V at the 16
    states of every Monte Carlo try whose loo is neither 0 nor 1 (OUT/run/mc_states_V.npz: trace_id, t, V).
Usage: python value_ceiling_score.py D OUT   (writes OUT/run/value_ceiling_score.json and OUT/run/mc_states_V.npz)
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoTokenizer

from ft_common import CAP, G, H, build_trunk, load_tries, trunk_states, try_meta
from shape_rl.hidden import load_model

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
RUN, dev, K, BINS = OUT / "run", "cuda", 8, [0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
log = lambda *a: print("[vcs]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
df, mc = load_tries(D)
rest = df[~df.index.isin(mc)]
solved = lambda p: (np.asarray(df.loc[p].sample_rewards) == 1) & (np.array([len(x) for x in df.loc[p].sample_ids]) <= CAP)
train = [p for p in rest[rest.split == "train"].index if 0 < solved(p).mean() < 1][:300]  # the first 300 of the run's list
meta = try_meta(df, train, tok)

model = load_model("Qwen/Qwen3.5-4B").to(dev)
dec, loras = build_trunk(model, adapters=True)
head = nn.Linear(H, 1).to(dev)
ad = torch.load(RUN / "adapter.pt", map_location="cpu", weights_only=False)
with torch.no_grad():
    for q, v in zip([q for lo in loras for q in (lo.A, lo.B)], ad["lora"]):
        q.data.copy_(v)
    head.load_state_dict(ad["head"])
dec.eval()
log(f"adapter from step {ad['best_step']}; {len(train)} training problems")


@torch.no_grad()
def h_all(ids, plen):
    return head(trunk_states(dec, ids, dev)[plen - 1: len(ids) - 1].float())[:, 0].cpu().numpy()


# (1) in-sample ratio on training problems, scored exactly as value_ceiling.py scores the test problems (trained scale)
rows = {k: [] for k in ("p", "g", "fin", "b", "y", "loo", "h")}
for i, p in enumerate(train):
    y, rng = meta["y"][i], np.random.default_rng(10_000 + i)
    for g in range(G):
        L = int(meta["L"][i, g])
        h = h_all([*df.loc[p].prompt_ids, *df.loc[p].sample_ids[g][:CAP]], len(df.loc[p].prompt_ids))
        for t in np.minimum(((np.arange(K) + rng.random(K)) / K * L).astype(int), L - 1):
            for k, v in (("p", i), ("g", g), ("fin", bool(meta["fin"][i, g])), ("b", int(np.searchsorted(BINS, t / L, side="right") - 1)),
                         ("y", float(y[g])), ("loo", float(np.delete(y, g).mean())), ("h", float(h[t]))):
                rows[k].append(v)
A = {k: np.array(v) for k, v in rows.items()}
with np.errstate(divide="ignore", over="ignore"):
    V = 1 / (1 + np.exp(-(np.log(A["loo"] / (1 - A["loo"])) + A["h"])))


def class_ratio(m):
    E = E0 = 0.0
    for p in np.unique(A["p"][m]):
        mm = m & (A["p"] == p)
        tr = np.unique(A["g"][mm])
        e = np.array([((A["y"] - V) ** 2)[mm][A["g"][mm] == g].mean() for g in tr])
        e0 = np.array([((A["y"] - A["loo"]) ** 2)[mm][A["g"][mm] == g].mean() for g in tr])
        yy = np.array([A["y"][mm][A["g"][mm] == g][0] for g in tr])
        if (yy == 1).any() and (yy == 0).any():
            q = meta["y"][p].mean()
            E += q * e[yy == 1].mean() + (1 - q) * e[yy == 0].mean()
            E0 += q * e0[yy == 1].mean() + (1 - q) * e0[yy == 0].mean()
    return E / E0


res = {"best_step": ad["best_step"], "train_in_sample": {}}
for name, rows_m in (("finished", A["fin"]), ("all", np.ones(len(A["p"]), bool))):
    res["train_in_sample"][name] = {f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}": class_ratio(rows_m & (A["b"] == b)) for b in range(len(BINS) - 1)}
    log(f"training problems (in-sample), {name}: " + " ".join(f"{k} {v:.3f}" for k, v in res["train_in_sample"][name].items()))

# (2) against the sampled values at the Monte Carlo states
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "prompt_len", "t", "v_out", "states"])
ix["Vmc"] = ix.v_out.map(lambda x: float(np.asarray(x)[np.asarray(x) >= 0].mean()) if (np.asarray(x) >= 0).any() else np.nan)
seqs = {}
for f in ix.states.unique():
    tr = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
    seqs.update(zip(tr.trace_id, tr.token_ids))
corr, jump_reader, jump_mc, dump = [], [], [], {"trace_id": [], "t": [], "V": []}
for tid, d in ix.groupby("trace_id"):
    d = d.sort_values("t")
    y8 = (np.asarray(df.loc[d.prompt_id.iloc[0]].sample_rewards) == 1).astype(float)
    loo = float(np.delete(y8, d.sample_idx.iloc[0]).mean())
    if loo in (0.0, 1.0):
        continue
    h = h_all(list(seqs[tid]), int(d.prompt_len.iloc[0]))
    Vr = 1 / (1 + np.exp(-(math.log(loo / (1 - loo)) + h[np.minimum(d.t.values, len(h) - 1)])))
    for k, x in (("trace_id", tid), ("t", d.t.values), ("V", Vr)):  # for the step-credit bench (lone tries absent)
        dump[k].append(x)
    Vm = d.Vmc.values
    ok = ~np.isnan(Vm)
    if ok.sum() >= 4 and Vr[ok].std() > 0 and Vm[ok].std() > 0:
        corr.append(float(np.corrcoef(Vr[ok], Vm[ok])[0, 1]))
        for v_, out in ((Vr[ok], jump_reader), (Vm[ok], jump_mc)):
            steps = np.abs(np.diff(v_))
            if steps.sum() > 0:
                out.append(float(steps.max() / steps.sum()))
res["mc_states"] = {"tries": len(corr), "within_try_corr_mean": float(np.mean(corr)), "within_try_corr_median": float(np.median(corr)),
                    "largest_step_share_reader": float(np.mean(jump_reader)), "largest_step_share_sampled": float(np.mean(jump_mc))}
log(f"Monte Carlo states: within-try correlation with the sampled value mean {np.mean(corr):.3f} (median {np.median(corr):.3f}, {len(corr)} tries); "
    f"largest-step share of total movement: reader {np.mean(jump_reader):.3f}, sampled values {np.mean(jump_mc):.3f}")
(RUN / "value_ceiling_score.json").write_text(json.dumps(res, indent=1))
np.savez(RUN / "mc_states_V.npz", trace_id=np.array(dump["trace_id"]), t=np.stack(dump["t"]), V=np.stack(dump["V"]))
