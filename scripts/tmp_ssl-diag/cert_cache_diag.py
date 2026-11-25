"""One-off check of the cached scoring path of cert_score.py and cert_score2.py (branch ssl-diag, exploratory).

Why: shard 1 of the second pass stopped at its check of the cached path: cached -282.437 against uncached -281.318 for
one 128-token ending after a prefix of 14,636 tokens (limit 1 nat; the model runs in bfloat16). The nine other checks
gave 0.04 to 0.54 nats, and the two passes differ from each other by about 0.5 nats per support at 128 tokens, so the
suspect is half-precision rounding. This run decides between rounding and a defect of the cached path.
The model is a hybrid: 24 of its 32 layers are recurrent (gated delta rule; the cache holds a recurrent state and the
last inputs of a short convolution), every fourth layer is full attention (the cache holds keys and values). The
recurrent kernel is the library's PyTorch reference (no optimized package is installed); it works in float32 inside and
uses a cumulative sum, which PyTorch lists as not repeatable on a GPU. A defect of the cached path would sit where one
piece hands its state to the next, so the first tokens of the ending are recorded separately.

For every try that the second pass checked (OUT/cache_check_{0..3}.txt), with the ending that it checked (the first
ending of at least 128 tokens in that pass's list), once in float32 and once in bfloat16 (a fresh model each time):
  cached    the production path, token by token: the prompt, then the response in 16 pieces up to each measured state
            with the cache carried on, the ending on a copy of the cache
  uncached  one forward over prefix + ending with no cache
at three places (right after the prompt, which is the base of every support; the first state; the last state) and for
the last 32, 128 and 512 tokens of the ending. Two more runs per precision size the noise and place a defect:
  again      the cached path a second time in the same process (does a run repeat itself bit for bit?)
  one piece  the cached path with the whole prefix in one forward, last state only (a defect at the handoffs between
             pieces would make 16 pieces and one piece differ; rounding would not care)
Pass marks, fixed in STATE.md before the run (2026-11-13):
  logic    float32, every try, place and length: |cached - uncached| at most 0.05 nats up to 128 tokens, 0.2 nats above
  control  bfloat16, last state, 128 tokens, against the recorded check lines: equal to 0.001 nats when the card is of
           the recorded type and the bfloat16 path repeats itself bit for bit; otherwise each within 3 nats (the weaker
           form, reported as such)
Usage: python cert_cache_diag.py D OUT [dry]   (dry: list the tries and stop before the model loads)
Writes OUT/cache_diag.json (sums, gaps, marks) and OUT/cache_diag.pt (the log-probability of every token).
Shapes: L = tokens of one ending, S = 16 states, V = vocabulary.
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoTokenizer

from shape_rl.hidden import load_model
from shape_rl.rewards import first_boxed

LE, PLACES = (32, 128, 512), ("after the prompt", "first state", "last state")
dev = "cuda" if torch.cuda.is_available() else "cpu"
log = lambda *a: print("[cache diag]", *a, flush=True)  # noqa: E731


def first_answer_end(tok, ids):
    """cert_score2.py's function, copied: response tokens through the end of the first complete boxed answer."""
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


def checked_tries(D, OUT, tok):
    """-> [(trace_id, ids [prompt + response], prompt length, ns [S] response tokens read at each state, the checked
    ending up to its first boxed answer, the recorded check line)], built as cert_score2.py builds its list."""
    rec = {}
    for f in sorted(OUT.glob("cache_check_*.txt")):
        for r in (line.split() for line in f.read_text().splitlines()):
            rec.setdefault(r[0], {"prefix": int(r[2]), "cached": float(r[4]), "uncached": float(r[6]), "gpu": " ".join(r[r.index("gpu") + 1:]), "file": f.name})
    off = json.loads((OUT.parent / "surprise" / "bench_alignment.json").read_text())["offset"]
    ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "prompt_len", "trace_len", "t"])
    prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "sample_ids", "sample_rewards"])
                         for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
    out = []
    for n_try, (tid, d) in enumerate(ix.groupby("trace_id")):
        if tid not in rec:
            continue
        pid, g, plen, T = d.prompt_id.iloc[0], int(d.sample_idx.iloc[0]), int(d.prompt_len.iloc[0]), int(d.trace_len.iloc[0])
        r = prompts.loc[pid]
        ids = np.concatenate([np.asarray(r.prompt_ids, dtype=np.int64), np.asarray(r.sample_ids[g], dtype=np.int64)])
        ns = np.clip(np.sort(d.t.values) + off + 1, 1, T)
        endings = []  # the second pass's list: the other tries stored as failed; for every 20th try also the correct ones
        for k, (s, rew) in enumerate(zip(r.sample_ids, r.sample_rewards)):
            e = first_answer_end(tok, [int(x) for x in s])
            if k != g and e is not None and (rew != 1 or n_try % 20 == 0):
                endings.append(np.asarray(s[:e], dtype=np.int64))
        assert len(ids) == plen + T and plen + ns[-1] == rec[tid]["prefix"], tid
        out.append((tid, ids, plen, ns, next(e for e in endings if len(e) >= 128), rec[tid]))
    assert len(out) == len(rec)
    return out


@torch.no_grad()
def ending_logps(model, first_V, cache, e):
    """cert_score2.ending_scores for one ending, token by token: first_V = log-probabilities of the next token after the
    prefix; the cache is left untouched -> [L] float64."""
    e = torch.as_tensor(e, device=dev)
    lp = [first_V[e[0]][None]]
    if len(e) > 1:
        lg = model(input_ids=e[None, :-1], past_key_values=copy.deepcopy(cache), use_cache=True).logits[0]
        lp.append(torch.log_softmax(lg.float(), -1).gather(1, e[1:, None])[:, 0])
    return torch.cat(lp).double().cpu().numpy()


@torch.no_grad()
def cached(model, ids, plen, ns, e_full):
    """cert_score2.score_try's forwards -> {place: {length: [L]}}."""
    o = model(input_ids=torch.as_tensor(ids[:plen], device=dev)[None], use_cache=True, logits_to_keep=1)
    cache, pos = o.past_key_values, plen
    out = {PLACES[0]: {n: ending_logps(model, torch.log_softmax(o.logits[0, -1].float(), -1), cache, e_full[-n:]) for n in LE}}
    for j, m in enumerate(ns):
        o = model(input_ids=torch.as_tensor(ids[pos: plen + m], device=dev)[None], past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache, pos = o.past_key_values, plen + int(m)
        if j in (0, len(ns) - 1):
            out[PLACES[1] if j == 0 else PLACES[2]] = {n: ending_logps(model, torch.log_softmax(o.logits[0, -1].float(), -1), cache, e_full[-n:]) for n in LE}
    return out


@torch.no_grad()
def cached_one_piece(model, ids, plen, ns, e_full):
    """The cached path with prompt + response up to the last state in ONE forward -> {length: [L]}."""
    o = model(input_ids=torch.as_tensor(ids[: plen + int(ns[-1])], device=dev)[None], use_cache=True, logits_to_keep=1)
    return {n: ending_logps(model, torch.log_softmax(o.logits[0, -1].float(), -1), o.past_key_values, e_full[-n:]) for n in LE}


@torch.no_grad()
def uncached(model, ids, plen, ns, e_full):
    """One forward per place and length over prefix + ending, as the production check does -> {place: {length: [L]}}."""
    out = {}
    for place, npre in zip(PLACES, (plen, plen + int(ns[0]), plen + int(ns[-1]))):
        out[place] = {}
        for n in LE:
            e = e_full[-n:]
            seq = torch.as_tensor(np.concatenate([ids[:npre], e]), device=dev)
            lg = model(input_ids=seq[None], use_cache=False, logits_to_keep=len(e) + 1).logits[0, :-1]
            out[place][n] = torch.log_softmax(lg.float(), -1).gather(1, torch.as_tensor(e, device=dev)[:, None])[:, 0].double().cpu().numpy()
    return out


def measure(model, ids, plen, ns, e_full):
    return {"cached": cached(model, ids, plen, ns, e_full), "again": cached(model, ids, plen, ns, e_full),
            "one piece": cached_one_piece(model, ids, plen, ns, e_full), "uncached": uncached(model, ids, plen, ns, e_full)}


def summarize(lp, tries, gpu):
    """lp: {precision: {trace_id: {"cached" | "again" | "uncached": {place: {length: [L]}}, "one piece": {length: [L]}}}}
    -> the dictionary that is written as json."""
    res = {"gpu": gpu, "torch": torch.__version__, "transformers": transformers.__version__, "tries": {}}
    for tid, _, plen, ns, e_full, rec in tries:
        t = res["tries"][tid] = {"recorded": rec, "prefix_tokens": {p: int(v) for p, v in zip(PLACES, (plen, plen + ns[0], plen + ns[-1]))}, "ending_tokens": int(len(e_full))}
        for prec, d in lp.items():
            t[prec] = {}
            for place in PLACES:
                for n in LE:
                    c, u = d[tid]["cached"][place][n], d[tid]["uncached"][place][n]
                    g = c - u
                    t[prec][f"{place}, {n}"] = {"tokens": len(c), "cached": float(c.sum()), "uncached": float(u.sum()), "gap": float(g.sum()),
                                                "largest_token_gap": float(np.abs(g).max()), "gaps_of_the_first_4_tokens": [float(x) for x in g[:4]],
                                                "tokens_with_gap_above_0.05": int((np.abs(g) > 0.05).sum()), "sum_of_positive_gaps": float(g[g > 0].sum()), "sum_of_negative_gaps": float(g[g < 0].sum())}
            last = {n: d[tid]["cached"][PLACES[2]][n] for n in LE}
            t[prec]["one piece, last state"] = {str(n): {"gap_to_16_pieces": float((d[tid]["one piece"][n] - last[n]).sum()), "gap_to_uncached": float((d[tid]["one piece"][n] - d[tid]["uncached"][PLACES[2]][n]).sum())} for n in LE}
    cells = lambda prec: [c for t in res["tries"].values() for k, c in t[prec].items() if k != "one piece, last state"]  # noqa: E731
    res["marks"], res["cached path, run twice in one process"], res["one piece against 16 pieces, last state"] = {}, {}, {}
    for prec, d in lp.items():
        x = {n: [float(d[tid]["again"][p][n].sum() - d[tid]["cached"][p][n].sum()) for tid in d for p in PLACES] for n in LE}
        res["cached path, run twice in one process"][prec] = {"bit_identical": all(np.array_equal(d[tid]["again"][p][n], d[tid]["cached"][p][n]) for tid in d for p in PLACES for n in LE),
                                                              **{str(n): {"sd": float(np.std(v)), "largest": float(np.abs(v).max())} for n, v in x.items()}}
        y = {n: [res["tries"][tid][prec]["one piece, last state"][str(n)]["gap_to_16_pieces"] for tid in d] for n in LE}
        res["one piece against 16 pieces, last state"][prec] = {str(n): {"sd": float(np.std(v)), "mean": float(np.mean(v)), "largest": float(np.abs(v).max())} for n, v in y.items()}
    if "float32" in lp:
        res["marks"]["logic, float32"] = {"largest_gap_up_to_128_tokens": max(abs(c["gap"]) for c in cells("float32") if c["tokens"] <= 128),
                                          "largest_gap_above_128_tokens": max([abs(c["gap"]) for c in cells("float32") if c["tokens"] > 128], default=0.0),
                                          "passed": all(abs(c["gap"]) <= (0.05 if c["tokens"] <= 128 else 0.2) for c in cells("float32"))}
    if "bfloat16" in lp:
        k = f"{PLACES[2]}, 128"
        dc = [abs(t["bfloat16"][k]["cached"] - t["recorded"]["cached"]) for t in res["tries"].values()]
        du = [abs(t["bfloat16"][k]["uncached"] - t["recorded"]["uncached"]) for t in res["tries"].values()]
        exact = all(t["recorded"]["gpu"] == gpu for t in res["tries"].values()) and res["cached path, run twice in one process"]["bfloat16"]["bit_identical"]
        res["marks"]["control, bfloat16 against the recorded lines"] = {"form": "exact (0.001 nats)" if exact else "weaker (3 nats)", "largest_difference_cached": max(dc), "largest_difference_uncached": max(du),
                                                                        "passed": max(dc + du) <= (1e-3 if exact else 3.0)}
        res["half-precision gaps, cached minus uncached"] = {str(n): {"sd": float(np.std(x)), "mean": float(np.mean(x)), "largest": float(np.abs(x).max()), "cells": len(x)}
                                                             for n in LE for x in [[c["gap"] for c in cells("bfloat16") if c["tokens"] == n]] if x}
    if len(lp) == 2:  # the rounding error of what the analysis uses: a score and a support (score at a state - score after the prompt)
        s = lambda prec, tid, p, n: lp[prec][tid]["cached"][p][n].sum()  # noqa: E731
        res["bfloat16 minus float32, cached path"] = {}
        for n in LE:
            sc = [s("bfloat16", tid, p, n) - s("float32", tid, p, n) for tid in res["tries"] for p in PLACES]
            su = [(s("bfloat16", tid, p, n) - s("bfloat16", tid, PLACES[0], n)) - (s("float32", tid, p, n) - s("float32", tid, PLACES[0], n)) for tid in res["tries"] for p in PLACES[1:]]
            res["bfloat16 minus float32, cached path"][str(n)] = {"score": {"sd": float(np.std(sc)), "mean": float(np.mean(sc)), "largest": float(np.abs(sc).max())},
                                                                  "support": {"sd": float(np.std(su)), "mean": float(np.mean(su)), "largest": float(np.abs(su).max())}}
    return res


if __name__ == "__main__":
    D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    tries = checked_tries(D, OUT, tok)
    for tid, ids, plen, ns, e_full, rec in tries:
        log(f"{tid}: prompt {plen} tokens, states after {int(ns[0])} to {int(ns[-1])} response tokens, checked ending {len(e_full)} tokens; recorded on {rec['gpu']} in {rec['file']}: cached {rec['cached']}, uncached {rec['uncached']}")
    if sys.argv[3:] == ["dry"]:
        sys.exit()
    gpu, lp = torch.cuda.get_device_name(0), {}
    for prec, dtype in (("float32", torch.float32), ("bfloat16", torch.bfloat16)):  # float32 first: it holds the decisive mark
        model = load_model("Qwen/Qwen3.5-4B", dtype=dtype).to(dev).eval()  # bfloat16: exactly as cert_score2.py loads it
        if prec == "float32":  # the text model's own configuration asks for bfloat16: make sure nothing stays in half precision
            model = model.float()
            assert all(q.dtype == torch.float32 for q in list(model.parameters()) + list(model.buffers()) if q.is_floating_point())
        log(f"{prec}: parameter types {sorted({str(q.dtype) for q in model.parameters()})}")
        lp[prec] = {}
        for tid, ids, plen, ns, e_full, _ in tries:
            lp[prec][tid] = measure(model, ids, plen, ns, e_full)
            c, u = lp[prec][tid]["cached"][PLACES[2]][128], lp[prec][tid]["uncached"][PLACES[2]][128]
            log(f"{prec}, {tid}, last state, 128 tokens: cached {c.sum():.4f}, uncached {u.sum():.4f}, gap {(c - u).sum():+.4f}; largest gap of one token {np.abs(c - u).max():.4f}, first 4 tokens {np.round((c - u)[:4], 4).tolist()}; "
                f"second run {lp[prec][tid]['again'][PLACES[2]][128].sum() - c.sum():+.4f}, one piece {lp[prec][tid]['one piece'][128].sum() - c.sum():+.4f}")
        del model
        torch.cuda.empty_cache()
        torch.save(lp, OUT / "cache_diag.pt")
        res = summarize(lp, tries, gpu)
        (OUT / "cache_diag.json").write_text(json.dumps(res, indent=1))
        log(f"{prec} done on {gpu}; marks so far: {json.dumps(res['marks'])}")
    for k in ("cached path, run twice in one process", "one piece against 16 pieces, last state", "half-precision gaps, cached minus uncached", "bfloat16 minus float32, cached path"):
        log(f"{k}: {json.dumps(res[k])}")
    log(f"wrote {OUT / 'cache_diag.json'}")
