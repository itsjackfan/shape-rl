"""Teacher beliefs for option 2 (Kaden, 2026-11-16: "Try 1, 2"): the model's own untrained answer belief at saved states
of the training and checking problems, as the target the encoder learns to reproduce from the hidden state alone.
States: problems of the pool's train and val splits whose 8 tries reached 2 or more answer categories; every try that
is not flagged; response positions t = 0, D, 2D, ... <= T1 (T1 = tokens before the try's first answer; all on the
cache's 32-token grid).
Belief at a state (as cat_belief.py, the readout that scores 0.16 on the value test): the cue "\\n\\nSo the final answer
is \\boxed{" is appended to the prefix; each distinct first answer a of the OTHER tries of the problem is scored by
s(a) = log P(a + "}" | prefix + cue) - log P(a + "}" | prompt + cue). Kept per state: s for every distinct answer string
of the other tries (the readout's weights are softmax over the other tries j of s(a_j)). No grade is used.
Efficiency: one try at a time, the prefix cache is extended chunk by chunk (no recomputation of earlier text); at each
state the cache is copied once for the cue and once per answer. The cached path is checked against a full forward
(within 0.25 nats in total, as fa_probe.py).
Usage: python cat_belief_train.py CACHE OUT SHARD NSHARDS [--d 256]   (writes OUT/belief_S.parquet; resumable by tries)
"""
import argparse
import copy
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from anscat_common import MODEL, load_tries
from shape_rl.hidden import load_model
from shape_rl.rollout import write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("out"), ap.add_argument("shard", type=int), ap.add_argument("nshards", type=int)
    ap.add_argument("--d", type=int, default=256)
    args = ap.parse_args()
    cache, OUT = Path(args.cache), Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[bt{args.shard}]", *a, flush=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    meta = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(cache / "meta_*.parquet")))], ignore_index=True)
    fl = pd.read_parquet(cache.parent / "flags.parquet")
    bad = set(zip(fl.prompt_id, fl.g))
    ncat = meta.groupby("prompt_id").cat.transform(lambda c: len(set(c)))
    probs = sorted(meta[(ncat > 1) & meta.split.isin(["train", "val"])].prompt_id.unique())[args.shard::args.nshards]
    m = meta[meta.prompt_id.isin(set(probs))]
    tries = load_tries(probs, set(m.source))
    log(f"{len(probs)} problems with 2+ answers, {len(m)} tries")
    cue = tok.encode("\n\nSo the final answer is \\boxed{", add_special_tokens=False)
    model = load_model(MODEL).to(dev)

    @torch.no_grad()
    def extend(cache_, ids):
        out = model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache_, use_cache=True, logits_to_keep=1)
        return out.past_key_values

    @torch.no_grad()
    def belief(cache_, answers):
        """-> {a: log P(a + "}" | cached prefix + cue)}; cache_ is not changed."""
        c = copy.deepcopy(cache_)
        out = model(input_ids=torch.tensor([cue], device=dev), past_key_values=c, use_cache=True, logits_to_keep=1)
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
    def full(prefix, a):
        ids = tok.encode(a + "}", add_special_tokens=False)
        x = prefix + cue + ids
        lp = torch.log_softmax(model(input_ids=torch.tensor([x], device=dev), use_cache=False).logits[0].float(), -1)
        n = len(prefix) + len(cue)
        return float(lp[torch.arange(n - 1, len(x) - 1), torch.tensor(ids)].sum())

    out_f = OUT / f"belief_{args.shard}.parquet"
    done = pd.read_parquet(out_f) if out_f.exists() else pd.DataFrame(columns=["prompt_id", "g"])
    rows, seen = done.to_dict("records"), set(zip(done.prompt_id, done.g))
    t0, checked = time.time(), False
    for n, r in enumerate(m.itertuples()):
        if (r.prompt_id, r.g) in seen or (r.prompt_id, r.g) in bad:
            continue
        gold, pids, resp, _ = tries[r.prompt_id]
        peers = m[(m.prompt_id == r.prompt_id) & (m.g != r.g) & m.has_box]
        answers = sorted(set(peers.ans))
        if not answers:
            continue
        prompt = [int(x) for x in pids]
        resp = [int(x) for x in tries[r.prompt_id][2][int(r.g)]]
        c = extend(None, prompt)
        prior = belief(c, answers)
        if not checked:  # the cached path against a full forward, once
            ref = full(prompt, answers[0])
            log(f"cache check: cached {prior[answers[0]]:.3f} vs full {ref:.3f}")
            assert abs(prior[answers[0]] - ref) < 0.25, (prior[answers[0]], ref)
            checked = True
        pos = 0
        for t in range(0, int(r.T1) + 1, args.d):
            if t > pos:
                c = extend(c, resp[pos:t])
                pos = t
            sc = belief(c, answers) if t > 0 else prior
            rows.append(dict(prompt_id=r.prompt_id, g=int(r.g), t=t, scores={a: sc[a] - prior[a] for a in answers}))
        if n % 20 == 0:
            write(pd.DataFrame(rows).assign(scores=lambda d: d.scores.map(str)), out_f)
            log(f"{n + 1}/{len(m)} tries, {len(rows)} states, {(time.time() - t0) / 60:.1f} min")
    write(pd.DataFrame(rows).assign(scores=lambda d: d.scores.map(str)), out_f)
    log(f"done: {len(rows)} states in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
