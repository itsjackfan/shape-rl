"""The model's untrained answer belief at the value test's measured points (plan agreed with Kaden on 2026-11-15; the
comparison the category value must beat; recomputes the 11 November forced-answer readout of fa_probe.py at the
272 problems' points; branch ssl-diag).
At a measured point of try g (prefix = the prompt and the try's first t response tokens), the cue
"\\n\\nSo the final answer is \\boxed{" is appended and each distinct first answer a of the OTHER 7 stored tries is scored
by s(a) = log P(a + "}" | prefix + cue) - log P(a + "}" | prompt + cue) (the second term removes the answer's prior).
Readout (no fitted number): V_belief = sum over the other tries j with an answer of softmax_j(s(a_j)) * grade_j, the
first-answer grade of try j; 0 when no other try has an answer.
Usage: python cat_belief.py BENCH     (BENCH = the cat_bench.py folder; writes BENCH/belief.parquet, one row per
  measured point: row of cf-data's index, trace_id, t, V_belief, scores; resumable by tries)
"""
import copy
import glob
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from anscat_common import CF, MODEL
from shape_rl.hidden import load_model
from shape_rl.rollout import write

B = Path(sys.argv[1])
dev = "cuda"
log = lambda *a: print("[belief]", *a, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL)
idx = pd.read_parquet(f"{CF}/index.parquet")
meta = pd.read_parquet(B / "bench_meta.parquet")
traces = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{CF}/rollout/*.traces.parquet"))])
traces = traces[traces.trace_id.isin(set(idx.trace_id))].drop_duplicates("trace_id").set_index("trace_id")
cue = tok.encode("\n\nSo the final answer is \\boxed{", add_special_tokens=False)
model = load_model(MODEL).to(dev)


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
    ids = tok.encode(a + "}", add_special_tokens=False)
    x = prefix + cue + ids
    lp = torch.log_softmax(model(input_ids=torch.tensor([x], device=dev), use_cache=False).logits[0].float(), -1)
    n = len(prefix) + len(cue)
    return float(lp[torch.arange(n - 1, len(x) - 1), torch.tensor(ids)].sum())


t0 = time.time()
first = idx.iloc[0]
pre = [int(x) for x in traces.loc[first.trace_id, "token_ids"][: first.prompt_len + 200]]
a0 = meta[meta.has_box].ans.iloc[0]
check = (score(pre, [a0])[a0], score_full(pre, a0))
log(f"cache path check: cached {check[0]:.3f} vs full {check[1]:.3f}")
assert abs(check[0] - check[1]) < 0.25, check  # bf16 rounding of the recurrent vs chunked paths (fa_probe.py)
outf = B / "belief.parquet"
done = pd.read_parquet(outf) if outf.exists() else pd.DataFrame(columns=["row"])
rows = done.to_dict("records")
seen = set(done.trace_id) if len(done) else set()
for n, (tid, g) in enumerate(idx.groupby("trace_id", sort=True)):
    if tid in seen:
        continue
    pid, gi, plen = g.prompt_id.iloc[0], int(g.sample_idx.iloc[0]), int(g.prompt_len.iloc[0])
    m = meta[meta.prompt_id == pid]
    peers = m[(m.g != gi) & m.has_box]
    answers = sorted(set(peers.ans))
    ids = [int(x) for x in traces.loc[tid, "token_ids"]]
    prior = score(ids[:plen], answers) if answers else {}
    for r in g.itertuples():
        sc = score(ids[: plen + int(r.t)], answers) if answers else {}
        s = {a: sc[a] - prior[a] for a in answers}
        if len(peers):
            w = np.array([s[a] for a in peers.ans])
            w = np.exp(w - w.max())
            V = float((w / w.sum() * peers.y1.values.astype(float)).sum())
        else:
            V = 0.0
        rows.append(dict(row=int(r.Index), trace_id=tid, t=int(r.t), V_belief=V, scores=str(s)))
    if n % 25 == 0:
        write(pd.DataFrame(rows), outf)
        log(f"{n + 1} tries, {len(rows)} points, {(time.time() - t0) / 60:.1f} min")
write(pd.DataFrame(rows), outf)
log(f"done: {len(rows)} points in {(time.time() - t0) / 60:.1f} min")
