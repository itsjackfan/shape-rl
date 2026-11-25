"""Self-verification cue probe (branch ssl-diag, exploratory DIAGNOSTIC, never a method; registered in STATE.md
2026-11-11 before it ran; the adviser's conditions). Question: when asked to check its work mid-response, does the model
notice the places where its try's value drops? Every reader of the model's states has failed before 75% of the
response, while the value of failed tries drops at specific places (jump_check.json); generation and verification are
different computations, so a judgment may see what the states do not.

Data: the 925 tries of cf-data/full (the step-credit bench), at each try's 16 measured states. Prefix = the prompt and
the try's first t response tokens. The assistant turn is closed there and the model is asked as a judge (one cue, fixed
before the run):
  <|im_end|>\\n<|im_start|>user\\nYour response above was cut off before the end. Is every step you have written so far
  correct? Answer with Yes or No only.<|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
Score = log P(Yes) - log P(No) at the first answer token (each summed over "Yes", " Yes", "yes", " yes" and the same
for No); mass = P(Yes) + P(No) (a well-formed cue puts most mass there).
One forward per try through the response, cut at the 16 states (the cache carries on), and a copy of the cache for each
cue. Check (fail fast): on the first 3 tries, the cached score at the last state against one uncached forward of
prefix + cue, |difference| <= 0.25 (bf16 rounding of the recurrent and chunked linear-attention paths, as fa_probe.py).
Usage: python cue_probe.py D OUT SHARD NSHARDS   (writes OUT/cue_{SHARD}.pt: {trace_id: {"t", "score", "mass"}};
resumes from a partial file)
"""
import copy
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from shape_rl.hidden import load_model

D, OUT, SHARD, NSH = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
dev = "cuda"
log = lambda *a: print(f"[cue{SHARD}]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
CUE = ("<|im_end|>\n<|im_start|>user\nYour response above was cut off before the end. Is every step you have written so "
       "far correct? Answer with Yes or No only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
cue = tok.encode(CUE, add_special_tokens=False)
assert tok.decode(cue) == CUE and cue.count(tok.convert_tokens_to_ids("<|im_end|>")) == 2, "special tokens not parsed"
ids_of = lambda words: sorted({tok.encode(w, add_special_tokens=False)[0] for w in words})
YES, NO = ids_of(["Yes", " Yes", "yes", " yes"]), ids_of(["No", " No", "no", " no"])
assert not set(YES) & set(NO)

ix = pd.read_parquet(D / "index.parquet", columns=["trace_id", "prompt_len", "trace_len", "t", "states"])
seqs = {}
for f in ix.states.unique():
    tr = pd.read_parquet(D / "rollout" / f"{Path(f).stem}.traces.parquet")
    seqs.update(zip(tr.trace_id, tr.token_ids))
tries = [(tid, int(d.prompt_len.iloc[0]), int(d.trace_len.iloc[0]), np.sort(d.t.values)) for tid, d in ix.groupby("trace_id")]
cost = np.array([p + T for _, p, T, _ in tries])
order = np.argsort(-cost, kind="stable")[SHARD::NSH]
mine = [tries[i] for i in order]
log(f"{len(mine)} of {len(tries)} tries; {cost[order].sum() / 1e6:.1f}M tokens; cue {len(cue)} tokens; Yes ids {YES}, No ids {NO}")
model = load_model("Qwen/Qwen3.5-4B").to(dev).eval()


@torch.no_grad()
def judge(logits):
    lp = torch.log_softmax(logits.float(), -1)
    y, n = torch.logsumexp(lp[YES], 0), torch.logsumexp(lp[NO], 0)
    return float(y - n), float(torch.exp(y) + torch.exp(n))


@torch.no_grad()
def scores(ids, plen, ts):
    """-> [16] score, [16] mass: one pass through the response, the cue on a copy of the cache at each state."""
    out, cache, pos = [], None, 0
    for t in ts:
        o = model(input_ids=torch.tensor([ids[pos: plen + t]], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache, pos = o.past_key_values, plen + t
        c = model(input_ids=torch.tensor([cue], device=dev), past_key_values=copy.deepcopy(cache), use_cache=True, logits_to_keep=1)
        out.append(judge(c.logits[0, -1]))
    return np.array(out).T


part = OUT / f"cue_{SHARD}.partial.pt"
done = torch.load(part, weights_only=False) if part.exists() else {}
log(f"resuming with {len(done)} tries done" if done else "fresh start")
t0 = last = time.time()
for n, (tid, plen, T, ts) in enumerate(mine):
    if tid in done:
        continue
    ids = list(seqs[tid])
    assert len(ids) == plen + T, tid
    s, m = scores(ids, plen, ts)
    if n < 3:
        with torch.no_grad():
            full = judge(model(input_ids=torch.tensor([ids[: plen + ts[-1]] + cue], device=dev), use_cache=False, logits_to_keep=1).logits[0, -1])
        log(f"check {tid} (T {T}): cached {s[-1]:.3f} vs uncached {full[0]:.3f}; mass {m[-1]:.3f}")
        assert abs(s[-1] - full[0]) <= 0.25, (s[-1], full)
    done[tid] = {"t": ts, "score": s, "mass": m}
    if time.time() - last > 180:  # requeue partition: save often
        torch.save(done, f"{part}.tmp")
        os.replace(f"{part}.tmp", part)
        last = time.time()
    if n % 25 == 0:
        log(f"{n + 1}/{len(mine)} tries, {(time.time() - t0) / 60:.1f} min; last scores {np.round(s[[0, 7, 15]], 2).tolist()}, mass {m.mean():.3f}")
torch.save(done, OUT / f"cue_{SHARD}.pt")
part.unlink(missing_ok=True)
log(f"done: {len(done)} tries in {(time.time() - t0) / 60:.1f} min")
