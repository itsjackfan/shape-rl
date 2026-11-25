"""Which steps matter? Step scores from the hidden-state geometry (branch ssl-diag, exploratory; registered in STATE.md
on 2026-11-12 before it ran; Kaden's question: credit only on certain steps, picked by the hidden-state geometry;
amendment 3 of the proposal).

Data: the 272 benchmark problems of cf-data/full, all 8 tries of each. One forward pass per try; the layer-24 state
after each response token (the fate cache's convention) and, as the control for shared wording, the input embedding of
each response token. For each of the 925 tries with sampled values and each of its 17 segments (between the start, its
16 measured states and the end), per-token means of:
  move          speed of the layer-24 state: |difference of consecutive 32-token stretch means|
  set_apart     distance to the nearest token state of ANY sibling try (nearest-token matching, no position alignment)
  set_contrast  distance to the nearest token state among the siblings with the OTHER outcome (PRIMARY; the published
                style of SHEAR and Hista: a token-set distance, here the one-sided nearest-neighbour form)
  set_net       set_contrast minus the same distance to the siblings with the SAME outcome (0 if there is none)
  band_contrast, band_net   the same with matches restricted to sibling tokens within 0.15 of the same relative position
  lex_apart, lex_contrast, lex_net   the same three on the input embeddings (token identity, no context)
and per segment: apart_mean = 1 - the highest cosine between the segment's mean state and any 32-token stretch mean of
a sibling, after removing the problem's mean (the simple form that the published ablations report as failing).
Distances are L2, divided by the problem's mean norm of the feature. A sibling's outcome is its stored reward (a
cut-off counts as a failure), so the group's rewards choose the reference set; no reward enters any state.
Gate: does a 32-token stretch mean find its OWN try's next stretch among the tries that have one (cosine, the mean over
those tries removed)? Top-1 rate against 1 / (tries compared), by position.
Usage: python where_encode.py D OUT SHARD NSHARDS   (writes OUT/where_{SHARD}.pt: {"scores": {trace_id: {name: [17]}},
       "gate": [(position bucket, hits, trials, sum of 1/tries)]})
Shapes: T = response tokens of one try, D = hidden size, K = 17 segments.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shape_rl.hidden import load_model

D_, OUT, SHARD, NSH = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
dev, STRETCH, BAND, CH = "cuda", 32, 0.15, 1024
log = lambda *a: print(f"[where{SHARD}]", *a, flush=True)
ix = pd.read_parquet(D_ / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "trace_len", "t"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "sample_ids", "sample_rewards"])
                     for f in sorted((D_ / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
pids = sorted(ix.prompt_id.unique())
cost = np.array([sum(len(s) for s in prompts.loc[p].sample_ids) for p in pids])
mine = [pids[i] for i in np.argsort(-cost, kind="stable")[SHARD::NSH]]
log(f"{len(mine)} of {len(pids)} problems; {cost[np.argsort(-cost, kind='stable')[SHARD::NSH]].sum() / 1e6:.2f}M response tokens")
model = load_model("Qwen/Qwen3.5-4B").to(dev).eval()
dec, emb = model.get_decoder(), model.get_input_embeddings()
tap = {}
dec.layers[23].register_forward_hook(lambda m, i, o: tap.__setitem__("h", o[0] if isinstance(o, tuple) else o))


@torch.no_grad()
def encode(prompt_ids, resp):
    """-> S [T, D] the layer-24 state after each response token, E [T, D] the input embedding of each response token."""
    x = torch.as_tensor(np.concatenate([prompt_ids, resp]).astype(np.int64), device=dev)
    dec(input_ids=x[None], use_cache=False)
    return tap["h"][0][len(prompt_ids):].float(), emb(x[len(prompt_ids):]).float()


@torch.no_grad()
def nearest(X, Y, band):
    """X [n, D], Y [m, D] -> [n] distance of each row of X to its nearest row of Y; with band, only rows of Y within
    BAND of the same relative position count (inf if none)."""
    out, y2 = [], (Y * Y).sum(1)
    rv = (torch.arange(len(Y), device=dev) + 0.5) / len(Y)
    for a in range(0, len(X), CH):
        x = X[a: a + CH]
        d2 = (x * x).sum(1)[:, None] + y2[None, :] - 2 * x @ Y.T
        if band:
            ru = (torch.arange(a, a + len(x), device=dev) + 0.5) / len(X)
            d2 = d2.masked_fill((ru[:, None] - rv[None, :]).abs() > BAND, float("inf"))
        out.append(d2.min(1).values.clamp(min=0).sqrt())
    return torch.cat(out)


part = OUT / f"where_{SHARD}.partial.pt"
done = torch.load(part, weights_only=False) if part.exists() else {"scores": {}, "gate": [], "problems": []}
log(f"resuming with {len(done['problems'])} problems done" if done["problems"] else "fresh start")
t0 = last = time.time()
for n, pid in enumerate(mine):
    if pid in done["problems"]:
        continue
    r = prompts.loc[pid]
    y8 = np.asarray(r.sample_rewards) == 1
    S, E = zip(*[encode(np.asarray(r.prompt_ids), np.asarray(s)) for s in r.sample_ids])
    sc = {"S": float(torch.cat([s.norm(dim=1) for s in S]).mean()), "E": float(torch.cat([e.norm(dim=1) for e in E]).mean())}
    means = [s[: len(s) // STRETCH * STRETCH].reshape(-1, STRETCH, s.shape[1]).mean(1) for s in S]  # [stretches, D] per try
    allm = torch.cat(means)
    cm = torch.nn.functional.normalize(allm - allm.mean(0), dim=1)
    owner = torch.cat([torch.full((len(m),), g, device=dev) for g, m in enumerate(means)])
    for s in range(max(len(m) for m in means) - 1):  # the gate
        have = [g for g, m in enumerate(means) if len(m) > s + 1]
        if len(have) < 2:
            break
        a, b = torch.stack([means[g][s] for g in have]), torch.stack([means[g][s + 1] for g in have])
        sim = torch.nn.functional.normalize(a - a.mean(0), dim=1) @ torch.nn.functional.normalize(b - b.mean(0), dim=1).T
        bucket = 0 if (s + 1) * STRETCH <= 256 else 1 if (s + 1) * STRETCH <= 1024 else 2
        done["gate"].append((bucket, int((sim.argmax(1) == torch.arange(len(have), device=dev)).sum()), len(have), 1.0))
    for tid, d in ix[ix.prompt_id == pid].groupby("trace_id"):
        g, T = int(d.sample_idx.iloc[0]), int(d.trace_len.iloc[0])
        assert T == len(S[g]), tid
        b = np.concatenate([[0], np.sort(d.t.values), [T]]).astype(int)  # a state at t has read t tokens (bench_alignment.json)
        seg = lambda v: np.array([float(v[a:c].mean()) if c > a else 0.0 for a, c in zip(b[:-1], b[1:])])
        others = [j for j in range(8) if j != g and len(S[j])]
        opp, same = [j for j in others if y8[j] != y8[g]], [j for j in others if y8[j] == y8[g]]
        res = {"len": np.diff(b).astype(float)}
        for key, F, bands in (("set", S, (False, True)), ("lex", E, (False,))):
            for band in bands:
                dist = {j: nearest(F[g], F[j], band) / sc["S" if key == "set" else "E"] for j in others}
                pick = lambda js: torch.stack([dist[j] for j in js]).min(0).values if js else None
                dopp, dsame, dall = pick(opp), pick(same), pick(others)
                fin = lambda v: torch.nan_to_num(v, posinf=float(v[torch.isfinite(v)].max()) if torch.isfinite(v).any() else 0.0).cpu().numpy()
                name = "band" if band else key
                if not band:
                    res[f"{key}_apart"] = seg(fin(dall))
                res[f"{name}_contrast"] = seg(fin(dopp)) if dopp is not None else np.zeros(len(b) - 1)
                res[f"{name}_net"] = seg(fin(dopp) - fin(dsame)) if dopp is not None and dsame is not None else np.zeros(len(b) - 1)
        m = means[g]
        speed = (m[1:] - m[:-1]).norm(dim=1) / sc["S"] if len(m) > 1 else torch.zeros(1, device=dev)
        res["move"] = seg(speed[torch.clamp(torch.arange(T, device=dev) // STRETCH, max=len(speed) - 1)].cpu().numpy())
        sib = cm[owner != g]
        segm = torch.stack([S[g][a:c].mean(0) if c > a else S[g][:1].mean(0) for a, c in zip(b[:-1], b[1:])])
        res["apart_mean"] = (1 - (torch.nn.functional.normalize(segm - allm.mean(0), dim=1) @ sib.T).max(1).values).cpu().numpy() if len(sib) else np.zeros(len(b) - 1)
        done["scores"][tid] = res
    done["problems"].append(pid)
    del S, E, means, allm, cm
    if time.time() - last > 300:
        torch.save(done, part)
        last = time.time()
        log(f"problem {n + 1} of {len(mine)} after {(last - t0) / 60:.1f} min; {len(done['scores'])} tries scored")
torch.save(done, OUT / f"where_{SHARD}.pt")
part.unlink(missing_ok=True)
g = np.array([(b, h, k) for b, h, k, _ in done["gate"]])
for bk, name in enumerate(("up to 256 tokens", "257 to 1,024", "after 1,024")):
    q = g[g[:, 0] == bk]
    if len(q):
        log(f"gate, {name}: a stretch finds its own try's next stretch in {q[:, 1].sum() / q[:, 2].sum():.3f} of cases; chance {len(q) / q[:, 2].sum():.3f}")
log(f"wrote {len(done['scores'])} tries of {len(done['problems'])} problems in {(time.time() - t0) / 60:.1f} min")
