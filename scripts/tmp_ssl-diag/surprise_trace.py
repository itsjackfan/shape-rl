"""The policy's own surprise along each try (branch ssl-diag, exploratory; registered in STATE.md on 2026-11-12 before
it ran). One teacher-forced forward of the frozen policy per try, no training, no sampling. The tries were sampled at
temperature 1 without top-p or top-k (rollout.py), so the model's softmax is the distribution they were drawn from.

For every response token x_u that is scored (u = 0 .. L-1), from the state that has read the prompt and x_0 .. x_{u-1}:
  lp     log-probability of x_u                         pmax   probability of the most likely token
  top1   id of the most likely token                    p2     probability of the second most likely token
  ent    entropy of the next-token distribution (nats)  rank   rank of x_u (0 = the most likely token), capped at 30,000
  lp16, lp24   log-probability of x_u read from the output of decoder layers 16 and 24 through the final norm and
               the output head (the "logit lens");  kl16, kl24   KL(final distribution || that reading)
SET hard:   the 21,272 tries of ssl-diag/bet/tries.parquet (the problems whose 8 tries end differently, MATH train
            and competition math); the response is cut at min(T1, CAP), T1 = tokens before the first boxed answer.
            Also hidden states, for a diagnostic of the frozen geometry (path_chart.py), at the positions t of GT that
            the try reaches and at t = T1 when the first answer comes inside the cap ("end"), with the fate cache's
            convention (the state at t has read response tokens [0, t); raw layer outputs), four slots [4, D] float16:
              0 point24  the layer-24 state at t (the control: the chart's single-state reader)
              1 mean24   the mean of the layer-24 states at 1 .. t (the path so far)
              2 mean16   the same for layer 16
              3 viol24   the mean of the layer-24 states that have just read a confident violation among tokens
                         [0, t) (sampled token not the most likely one, whose probability was >= 0.9); zero if none
SET bench:  the 925 tries of cf-data/full that have sampled values; the whole response. Fail-fast check: at the 16
            measured states of the first tries, lp against the log-probability stored at generation time
            (index.parquet, logprob_prev); the offset between a state's t and the token it refers to is found among
            -2, -1, 0 and written to OUT/bench_alignment.json.
Usage: python surprise_trace.py SET OUT SHARD NSHARDS [CAP]
Writes OUT/trace_{SET}_{SHARD}.npz: key [n] (row of tries.parquet, or the trace id), n_tok [n], and each field
concatenated over the tries in that order; SET hard also OUT/states_hard_{SHARD}.npz: st [states, 4, D], st_key,
st_t, st_end (the row is the try's end column). Resumes from OUT/trace_{SET}_{SHARD}.partial.pt. A try that does not fit
the GPU's memory is left out of the partial file and the job exits with code 3 (rerun the shard on a larger GPU).
Shapes: L = scored tokens of one try, V = vocabulary, D = hidden size.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import glob  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from bet_common import SETS  # noqa: E402
from shape_rl.hidden import load_model  # noqa: E402

SET, OUT, SHARD, NSH = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CAP = int(sys.argv[5]) if len(sys.argv) > 5 else 8192
assert SET in ("hard", "bench")
R = Path(os.environ["O"])
OUT.mkdir(parents=True, exist_ok=True)
dev, CH, LAYERS, GT = "cuda", 256, (16, 24), (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
FIELDS = {"lp": np.float16, "pmax": np.float16, "p2": np.float16, "ent": np.float16, "top1": np.int32, "rank": np.int16,
          "lp16": np.float16, "kl16": np.float16, "lp24": np.float16, "kl24": np.float16}
log = lambda *a: print(f"[surprise {SET}{SHARD}]", *a, flush=True)

if SET == "hard":
    tr = pd.read_parquet(R / "ssl-diag/bet/tries.parquet", columns=["set", "prompt_id", "g", "T1", "plen", "prompt_ids", "resp_ids"])
    full = {}  # tries.parquet keeps only the first 1,024 response tokens: the whole responses come from the rollout folders (as bet_prep.py)
    for name, (_, rolls) in SETS.items():
        need = list(tr.prompt_id[tr.set == name].unique())
        for d in rolls:
            for f in sorted(glob.glob(f"{R / d}/rollout/s*.prompts.parquet")):
                for r in pq.read_table(f, columns=["prompt_id", "sample_ids"], filters=[("prompt_id", "in", need)]).to_pandas().itertuples():
                    full.setdefault((name, r.prompt_id), r.sample_ids)
    tries = []
    for i, r in enumerate(tr.itertuples()):
        resp = np.asarray(full[(r.set, r.prompt_id)][r.g][: min(int(r.T1), CAP)], dtype=np.int64)
        assert (resp[: len(r.resp_ids)] == r.resp_ids).all() and len(r.prompt_ids) == r.plen, i  # the same try as the stored cut
        tries.append((i, np.concatenate([np.asarray(r.prompt_ids, dtype=np.int64), resp]), int(r.plen)))
    T1 = dict(enumerate(tr.T1.astype(int)))
    del full
else:
    D = R / "cf-data/full"
    ix = pd.read_parquet(D / "index.parquet", columns=["trace_id", "prompt_len", "trace_len", "t", "logprob_prev", "states"])
    seqs = {}
    for f in ix.states.unique():
        t_ = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
        seqs.update(zip(t_.trace_id, t_.token_ids))
    tries = []
    for tid, d in ix.groupby("trace_id"):
        ids = np.asarray(seqs[tid], dtype=np.int64)
        assert len(ids) == int(d.prompt_len.iloc[0]) + int(d.trace_len.iloc[0]), tid
        tries.append((tid, ids, int(d.prompt_len.iloc[0])))
tries = [x for x in tries if len(x[1]) > x[2]]  # at least one response token to score
cost = np.array([len(ids) for _, ids, _ in tries])
mine = [tries[i] for i in np.argsort(-cost, kind="stable")[SHARD::NSH]]
log(f"{len(mine)} of {len(tries)} tries; {sum(len(ids) - pl for _, ids, pl in mine) / 1e6:.2f}M response tokens to score; cap {CAP if SET == 'hard' else 'none'}")

model = load_model("Qwen/Qwen3.5-4B").to(dev).eval()
dec, head = model.get_decoder(), model.lm_head
taps = {}
hooks = [dec.layers[l - 1].register_forward_hook(lambda m, i, o, l=l: taps.__setitem__(l, o[0] if isinstance(o, tuple) else o)) for l in LAYERS]


@torch.no_grad()
def trace(ids, plen, t1=None):
    """ids [plen + L] (prompt, then the scored response tokens) -> {field: [L]}; with t1 (tokens before the first
    answer) also st [k, 4, D], st_t [k], st_end [k]: the hidden-state slots at the positions of GT and at the end."""
    x = torch.as_tensor(ids, device=dev)
    hF = dec(input_ids=x[None], use_cache=False).last_hidden_state[0]  # post-norm states [plen + L, D]
    rows, tgt = slice(plen - 1, len(ids) - 1), x[plen:]
    hs = {l: dec.norm(taps[l][0][rows]) for l in LAYERS}
    hF, out = hF[rows], {f: [] for f in FIELDS}
    for a in range(0, len(tgt), CH):
        t = tgt[a: a + CH, None]
        ls = torch.log_softmax(head(hF[a: a + CH]).float(), -1)  # [c, V]
        p, top = ls.exp(), ls.topk(2, -1)
        lp = ls.gather(1, t)
        out["lp"].append(lp[:, 0])
        out["pmax"].append(top.values[:, 0].exp())
        out["p2"].append(top.values[:, 1].exp())
        out["top1"].append(top.indices[:, 0])
        out["ent"].append(-(p * ls).sum(-1))
        out["rank"].append((ls > lp).sum(-1).clamp(max=30000))
        for l in LAYERS:
            ll = torch.log_softmax(head(hs[l][a: a + CH]).float(), -1)
            out[f"lp{l}"].append(ll.gather(1, t)[:, 0])
            out[f"kl{l}"].append((p * (ls - ll)).sum(-1))
    res = {f: torch.cat(v).cpu().numpy().astype(FIELDS[f]) for f, v in out.items()}
    if t1 is not None:
        L = len(tgt)
        ts = [t for t in GT if t <= L] + ([L] if L == t1 and L not in GT else [])
        if ts:
            S24, S16 = taps[24][0][plen: plen + L].float(), taps[16][0][plen: plen + L].float()  # the states at t = 1 .. L
            viol = torch.as_tensor((res["rank"] > 0) & (res["pmax"].astype(np.float32) >= 0.9), device=dev).float()[:, None]
            at = torch.as_tensor(ts, device=dev) - 1
            n = torch.as_tensor(ts, device=dev, dtype=torch.float32)[:, None]
            st = torch.stack([S24[at], S24.cumsum(0)[at] / n, S16.cumsum(0)[at] / n,
                              (viol * S24).cumsum(0)[at] / viol.cumsum(0)[at].clamp(min=1)], 1)
            res.update(st=st.cpu().numpy().astype(np.float16), st_t=np.array(ts, np.int32), st_end=np.array([t == t1 for t in ts]))
    return res


if SET == "bench" and SHARD == 0:  # fail fast: this forward against the log-probabilities stored at generation time
    diffs = {o: [] for o in (-2, -1, 0)}
    for tid, ids, plen in mine[:6]:
        lp = trace(ids, plen)["lp"].astype(np.float32)
        d = ix[ix.trace_id == tid]
        for o in diffs:
            u = d.t.values + o
            ok = (u >= 0) & (u < len(lp))
            diffs[o].extend(np.abs(lp[u[ok]] - d.logprob_prev.values[ok]))
    med = {o: float(np.median(v)) for o, v in diffs.items()}
    best = min(med, key=med.get)
    log(f"alignment check on 6 tries, median |lp - stored| by offset: {med}; best offset {best}, "
        f"mean {float(np.mean(diffs[best])):.4f}, max {float(np.max(diffs[best])):.3f}")
    assert sum(v < 0.02 for v in med.values()) == 1, "this forward does not reproduce the stored log-probabilities at exactly one offset"
    (OUT / "bench_alignment.json").write_text(json.dumps({"offset": best, "median_abs_diff": med, "mean_abs_diff": float(np.mean(diffs[best])),
                                                           "max_abs_diff": float(np.max(diffs[best])), "states_checked": len(diffs[best])}))

part = OUT / f"trace_{SET}_{SHARD}.partial.pt"
done = torch.load(part, weights_only=False) if part.exists() else {}
log(f"resuming with {len(done)} tries done" if done else "fresh start")
t0 = last = time.time()
ntok, skipped = 0, []
for n, (key, ids, plen) in enumerate(mine):
    if key in done:
        continue
    try:
        done[key] = trace(ids, plen, T1[key] if SET == "hard" else None)
    except torch.OutOfMemoryError:  # a small GPU slice: keep what is done, finish this shard on a larger GPU
        skipped.append((key, len(ids)))
        taps.clear()
        torch.cuda.empty_cache()
        continue
    ntok += len(ids)
    if time.time() - last > 300:
        torch.save(done, part)
        last = time.time()
        log(f"try {n + 1} of {len(mine)}; {ntok / (last - t0):,.0f} tokens per second in this run; "
            f"mean surprisal of the last try {-float(done[key]['lp'].astype(np.float32).mean()):.3f} nats per token")
for h in hooks:
    h.remove()
if skipped:
    torch.save(done, part)
    log(f"out of memory on {len(skipped)} tries (shortest {min(n for _, n in skipped)} tokens); {len(done)} tries kept in {part}; rerun this shard on a larger GPU")
    sys.exit(3)
keys = [k for k, _, _ in mine]
np.savez(OUT / f"trace_{SET}_{SHARD}.npz", key=np.array(keys), n_tok=np.array([len(done[k]["lp"]) for k in keys]),
         **{f: np.concatenate([done[k][f] for k in keys]) for f in FIELDS})
if SET == "hard":
    ks = [k for k in keys if "st" in done[k]]
    np.savez(OUT / f"states_hard_{SHARD}.npz", st=np.concatenate([done[k]["st"] for k in ks]),
             st_key=np.concatenate([np.full(len(done[k]["st_t"]), k) for k in ks]),
             st_t=np.concatenate([done[k]["st_t"] for k in ks]), st_end=np.concatenate([done[k]["st_end"] for k in ks]))
    log(f"states: {sum(len(done[k]['st_t']) for k in ks)} rows of {len(ks)} tries, {sum(int(done[k]['st_end'].sum()) for k in ks)} end rows, "
        f"shape of one try {done[ks[0]]['st'].shape}, largest |value| {max(float(np.abs(done[k]['st'].astype(np.float32)).max()) for k in ks[:50]):.1f}")
part.unlink(missing_ok=True)
lp = np.concatenate([done[k]["lp"] for k in keys]).astype(np.float32)
log(f"wrote {len(keys)} tries, {len(lp):,} tokens in {time.time() - t0:,.0f} s; mean surprisal {-lp.mean():.3f} nats per token; "
    f"share of tokens that are not the most likely token {float(np.concatenate([done[k]['rank'] for k in keys]).astype(bool).mean()):.3f}")
