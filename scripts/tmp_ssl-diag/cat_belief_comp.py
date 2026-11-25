"""The model's untrained answer belief on the competition value-test points (Kaden approved it on 2026-11-16; the same
readout as cat_belief.py). Points: the tries selected by cat_points.py (POINTS/tries_*.parquet) at t = D, 2D, ... < T1.
At a point (prefix = the prompt and the try's first t response tokens) the cue "\\n\\nSo the final answer is \\boxed{" is
appended and each distinct first answer a of the OTHER 7 stored tries of the problem (cache metadata) is scored by
s(a) = log P(a + "}" | prefix + cue) - log P(a + "}" | prompt + cue); V_belief = sum over the other tries j with an answer
of softmax_j(s(a_j)) * grade_j (first-answer grades); 0 when no other try has an answer. No fitted number.
Usage: python cat_belief_comp.py CACHE POINTS OUT_FILE [--d 256]   (resumable by tries)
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

from anscat_common import MODEL
from shape_rl.hidden import load_model
from shape_rl.rollout import write


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache"), ap.add_argument("points"), ap.add_argument("out_file"), ap.add_argument("--d", type=int, default=256)
    args = ap.parse_args()
    log = lambda *a: print("[belief-comp]", *a, flush=True)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL)
    sel = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{args.points}/tries_*.parquet"))], ignore_index=True)
    want = set(sel.prompt_id)
    meta = pd.concat([m[m.prompt_id.isin(want)] for m in (pd.read_parquet(f) for f in sorted(glob.glob(f"{args.cache}/meta_*.parquet")))],
                     ignore_index=True)
    cue = tok.encode("\n\nSo the final answer is \\boxed{", add_special_tokens=False)
    model = load_model(MODEL).to(dev)

    @torch.no_grad()
    def score(prefix, answers):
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

    out_f = Path(args.out_file)
    done = pd.read_parquet(out_f) if out_f.exists() else pd.DataFrame(columns=["trace_id"])
    rows, seen = done.to_dict("records"), set(done.trace_id)
    t0 = time.time()
    for n, r in enumerate(sel.itertuples()):
        if r.trace_id in seen:
            continue
        m = meta[meta.prompt_id == r.prompt_id]
        peers = m[(m.g != r.g) & m.has_box]
        answers = sorted(set(peers.ans))
        prompt = [int(x) for x in r.prompt_ids]
        resp = [int(x) for x in r.resp]
        prior = score(prompt, answers) if answers else {}
        for t in range(args.d, int(r.T1), args.d):
            sc = score(prompt + resp[:t], answers) if answers else {}
            s = {a: sc[a] - prior[a] for a in answers}
            if len(peers):
                w = np.array([s[a] for a in peers.ans])
                w = np.exp(w - w.max())
                V = float((w / w.sum() * peers.y1.values.astype(float)).sum())
            else:
                V = 0.0
            rows.append(dict(trace_id=r.trace_id, t=t, V_belief=V, scores=str(s)))
        if n % 20 == 0:
            write(pd.DataFrame(rows), out_f)
            log(f"{n + 1}/{len(sel)} tries, {len(rows)} points, {(time.time() - t0) / 60:.1f} min")
    write(pd.DataFrame(rows), out_f)
    log(f"done: {len(rows)} points in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
