"""The gate test of the ending check, step (a): score the FAILED siblings' endings (branch ssl-diag, exploratory;
STATE.md holds the plan of 2026-11-12: score, look at the scale only, fix the form and plant a control on the real
scores, register, read). cert_score.py scored only the endings of correct siblings, so its score was selected by the
reward and its value form had no within-try comparison. This pass uses the same scorer on the other class.

Data: the 925 tries of cf-data/full with sampled values, at each try's 16 measured states. For try i with prefix p and
every OTHER try k of the problem that was graded as failed and holds a complete boxed first answer: the ending E_k^L =
the last L response tokens of k up to the close of its first boxed answer, L = 32, 128, 512 (raw tokens, no parsing of
the answer), scored teacher-forced as the immediate continuation of the prefix, no sampling:
  support_ik^L(state) = log pi(E_k^L | q, p) - log pi(E_k^L | q)
Rescoring check (the adviser's): for every 20th try (in trace_id order) the endings of its CORRECT siblings are scored
again, so that this pass can be compared with cert_score.py's pass on the same pairs; otherwise the scoring pass and
the reward class would be confounded.
One forward per try through the response (the cache carries on from state to state); every ending runs on a copy of
the cache. Check (every shard, the first 3 tries): the cached score of one 128-token ending at the last state against
one uncached forward. In bfloat16 the two differ by rounding (ten checks: 0.04 to 1.12 nats, root mean square 0.46; two
runs of the cached path differ by 0.5 nats per support, largest 2.8), so this check stops gross errors only:
|difference| <= 3 nats. The limit was 1 nat until shard 1 stopped at 1.12 (STATE.md, 2026-11-13); the copy that shards
0, 2 and 3 ran is ssl-diag/review/cert_score2.as_run_shards_0_2_3.py. The float32 check of the cached path, which can
tell rounding from a defect, is cert_cache_diag.py.
Usage: python cert_score2.py D OUT SHARD NSHARDS   (needs OUT/../surprise/bench_alignment.json; writes OUT/cert_{SHARD}.pt:
  {trace_id: {"g" [K] sibling index, "correct" [K] the sibling's grade, "n_tok" [K, 3], "sup" [16, K, 3]}}; resumes)
Shapes: K = endings of one try, S = 16 states.
"""
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from shape_rl.hidden import load_model
from shape_rl.rewards import first_boxed

D, OUT, SHARD, NSH = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
OUT.mkdir(parents=True, exist_ok=True)
LE, dev = (32, 128, 512), "cuda"
log = lambda *a: print(f"[cert2 {SHARD}]", *a, flush=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
OFF = json.loads((OUT.parent / "surprise" / "bench_alignment.json").read_text())["offset"]  # a state at t has read t + OFF + 1 tokens


def first_answer_end(ids):
    """fate_cache.first_answer, its second output: response tokens through the end of the first complete boxed answer
    (None when there is none)."""
    toks = tok.convert_ids_to_tokens(ids)
    for i in (i for i, w in enumerate(toks) if "boxed" in w):
        s = i
        while s > 0 and i - s < 3 and "\\boxed" not in tok.decode(ids[s: i + 1]):
            s -= 1
        for j in range(i, min(len(ids), i + 256)):
            b = first_boxed(tok.decode(ids[s: j + 1]))
            if b and (j + 1 == len(ids) or (first_boxed(tok.decode(ids[s: j + 2])) or b)[1] == b[1]):
                return j + 1
    return None


ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "prompt_len", "trace_len", "t"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "sample_ids", "sample_rewards"])
                     for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
pids = sorted(ix.prompt_id.unique())
ends, good = {}, {}  # (problem, sibling) -> the response tokens up to the close of the first box; the sibling's grade
for pid in pids:
    r = prompts.loc[pid]
    for g, (s, rew) in enumerate(zip(r.sample_ids, r.sample_rewards)):
        e = first_answer_end([int(x) for x in s])
        if e is not None:
            ends[(pid, g)], good[(pid, g)] = np.asarray(s[:e], dtype=np.int64), bool(rew == 1)
by_p = {pid: [g for (p, g) in ends if p == pid] for pid in pids}
log(f"{len(pids)} problems; tries with a boxed first answer: {sum(good.values())} correct, {sum(not v for v in good.values())} failed")

tries = []
for n_try, (tid, d) in enumerate(ix.groupby("trace_id")):
    pid, g, plen, T = d.prompt_id.iloc[0], int(d.sample_idx.iloc[0]), int(d.prompt_len.iloc[0]), int(d.trace_len.iloc[0])
    r = prompts.loc[pid]
    ids = np.concatenate([np.asarray(r.prompt_ids, dtype=np.int64), np.asarray(r.sample_ids[g], dtype=np.int64)])
    assert len(ids) == plen + T, tid
    sib = [k for k in by_p[pid] if k != g]
    endings = [(k, good[(pid, k)], ends[(pid, k)]) for k in sib if not good[(pid, k)] or n_try % 20 == 0]  # failed siblings; every 20th try also the correct ones
    tries.append((tid, ids, plen, np.clip(np.sort(d.t.values) + OFF + 1, 1, T), endings))
cost = np.array([len(x[1]) * (1 + len(x[4])) for x in tries])
mine = [tries[i] for i in np.argsort(-cost, kind="stable")[SHARD::NSH]]
log(f"{len(mine)} of {len(tries)} tries; {sum(len(x[4]) for x in mine)} endings; state offset {OFF}")
model = load_model("Qwen/Qwen3.5-4B").to(dev).eval()


@torch.no_grad()
def ending_scores(first, cache, endings):
    """first [V]: log-probabilities of the next token after the prefix; cache: the prefix's cache (left untouched)
    -> [K, 3] log pi(ending | prefix) for the three lengths, [K, 3] token counts."""
    out, n = np.zeros((len(endings), len(LE)), np.float32), np.zeros((len(endings), len(LE)), np.int32)
    for a, (_, _, full) in enumerate(endings):
        for b, L in enumerate(LE):
            e = torch.as_tensor(full[-L:], device=dev)
            s = first[e[0]]
            if len(e) > 1:
                lg = model(input_ids=e[None, :-1], past_key_values=copy.deepcopy(cache), use_cache=True).logits[0]
                s = s + torch.log_softmax(lg.float(), -1).gather(1, e[1:, None]).sum()
            out[a, b], n[a, b] = float(s), len(e)
    return out, n


@torch.no_grad()
def score_try(ids, plen, ns, endings):
    """-> sup [S, K, 3] (support of each ending at each state), n_tok [K, 3]."""
    o = model(input_ids=torch.as_tensor(ids[:plen], device=dev)[None], use_cache=True, logits_to_keep=1)
    cache, pos = o.past_key_values, plen
    base, n = ending_scores(torch.log_softmax(o.logits[0, -1].float(), -1), cache, endings)  # the ending right after the prompt
    sup = []
    for m in ns:
        o = model(input_ids=torch.as_tensor(ids[pos: plen + m], device=dev)[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache, pos = o.past_key_values, plen + int(m)
        sup.append(ending_scores(torch.log_softmax(o.logits[0, -1].float(), -1), cache, endings)[0] - base)
    return np.stack(sup), n


part = OUT / f"cert_{SHARD}.partial.pt"
done = torch.load(part, weights_only=False) if part.exists() else {}
log(f"resuming with {len(done)} tries done" if done else "fresh start")
chk = OUT / f"cache_check_{SHARD}.txt"  # one line per check; appended, so a restart of the job cannot erase it (review of 2026-11-13)
checked = len(chk.read_text().splitlines()) if chk.exists() else 0


def save(obj, f):
    """Write beside the file, then replace it: a job that is stopped during the save leaves the old file whole (review of 2026-11-13)."""
    torch.save(obj, f"{f}.tmp")
    os.replace(f"{f}.tmp", f)


t0 = last = time.time()
for i, (tid, ids, plen, ns, endings) in enumerate(mine):
    if tid in done:
        continue
    if not endings:
        done[tid] = {"g": np.zeros(0, int), "correct": np.zeros(0, bool), "n_tok": np.zeros((0, 3), np.int32), "sup": np.zeros((len(ns), 0, 3), np.float32)}
        continue
    assert (np.diff(ns) > 0).all(), tid
    sup, n = score_try(ids, plen, ns, endings)
    done[tid] = {"g": np.array([k for k, _, _ in endings]), "correct": np.array([p for _, p, _ in endings]), "n_tok": n, "sup": sup}
    if checked < 3:  # the cached path against one uncached forward: the first ending of at least 128 tokens, last state; in every shard, 3 tries in all
        a = next((j for j, e in enumerate(endings) if len(e[2]) >= 128), None)
        if a is not None:
            e = endings[a][2][-128:]
            with torch.no_grad():
                seq = torch.as_tensor(np.concatenate([ids[: plen + ns[-1]], e]), device=dev)
                lg = model(input_ids=seq[None], use_cache=False, logits_to_keep=129).logits[0, :-1]
                full = float(torch.log_softmax(lg.float(), -1).gather(1, torch.as_tensor(e, device=dev)[:, None]).sum())
                o = model(input_ids=torch.as_tensor(ids[:plen], device=dev)[None], use_cache=True, logits_to_keep=1)
                b128 = ending_scores(torch.log_softmax(o.logits[0, -1].float(), -1), o.past_key_values, [endings[a]])[0][0, 1]
            got = float(sup[-1, a, 1] + b128)
            log(f"cache check, try {i}: cached {got:.3f}, uncached {full:.3f} (128 tokens after a prefix of {plen + ns[-1]} tokens)")
            with open(chk, "a") as fh:
                fh.write(f"{tid} prefix {plen + ns[-1]} cached {got:.4f} uncached {full:.4f} diff {got - full:+.4f} gpu {torch.cuda.get_device_name(0)}\n")
            checked += 1
            assert abs(got - full) <= 3.0, "cached and uncached scores of one ending disagree"  # 1.0 until 2026-11-13, see the docstring
    if time.time() - last > 300:
        save(done, part)
        last = time.time()
        log(f"try {i + 1} of {len(mine)} after {(last - t0) / 60:.1f} min; last try: {len(ids)} tokens, {len(endings)} endings, "
            f"mean support of the 128-token endings at the last state {float(sup[-1][:, 1].mean()):+.2f}")
assert checked >= 1, "no cache check ran in this shard: no try had an ending of at least 128 tokens"
save({t: done[t] for t, *_ in mine}, OUT / f"cert_{SHARD}.pt")
part.unlink(missing_ok=True)
log(f"wrote {len(mine)} tries in {(time.time() - t0) / 60:.1f} min")
