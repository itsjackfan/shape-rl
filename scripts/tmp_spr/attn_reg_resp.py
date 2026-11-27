"""spr-attn-reg-poc, response keys only (CPU): the distance-normalized score, per head and averaged over all 128 heads, ranked
over response tokens only (the prompt stays in the context; its keys are dropped from the ranking).
  python scripts/tmp_spr/attn_reg_resp.py"""
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file
from transformers import AutoTokenizer

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
D = ROOT / "spr-attn-reg-poc"
MIN_Q, ETHR, F0, H0 = 32, 1.3394, 6, 12
EX = ["ddded2260deb3a19_0", "8fa8d53e4921f7da_0", "4cf2a5d15f660f68_0", "d856021de1a7c178_0",
      "3b6900c1af24cf26_3", "7b103e7e04c817cb_0", "8ceac7261afc01aa_3", "cc172d7e2cc162ae_3"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])
V = ("per head", "head-averaged")
share, where, toks, ent, ex = {v: [] for v in V}, {v: np.zeros(5) for v in V}, {v: Counter() for v in V}, {v: [] for v in V}, {}
for f in sorted(glob.glob(f"{D}/entropy/s*_c*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "finished", "ids", "entropy", "P", "T", "offset"])
    dist = load_file(D / "heads" / f"{Path(f).stem}.safetensors")["dist"].astype(np.float32)
    for r in df.itertuples():
        if not r.finished:
            continue
        n = r.T - MIN_Q; k = max(1, n // 100)
        if n < 10:  # too short to rank
            continue
        x = dist[r.offset + r.P:r.offset + r.P + n]                  # [n, F, H], response keys
        ids, e = np.asarray(r.ids)[:n], np.asarray(r.entropy)[:n]
        fifth = np.minimum((np.arange(n) / r.T * 5).astype(int), 4)
        for v, y in (("per head", x.reshape(n, -1)), ("head-averaged", x.mean((1, 2))[:, None])):
            idx = np.argpartition(-y, k - 1, axis=0)[:k]             # [k, heads]
            share[v].append(np.median(np.take_along_axis(y, idx, 0).sum(0) / y.sum(0).clip(1e-12)))
            np.add.at(where[v], fifth[idx].ravel(), 1)
            toks[v].update(ids[idx].ravel().tolist()); ent[v].append((e[idx] >= ETHR).mean())
        if r.trace_id in EX:
            i = EX.index(r.trace_id); ex[f"{i}_head"] = x[:, F0, H0]; ex[f"{i}_avg"] = x.mean((1, 2)); ex[f"{i}_T"] = r.T
R = {v: {"top1pct_share_median": round(float(np.median(share[v])), 3), "where_by_fifth": (where[v] / where[v].sum()).round(3).tolist(),
         "frac_high_entropy": round(float(np.mean(ent[v])), 3), "top_tokens": [(texts[t], n) for t, n in toks[v].most_common(15)]} for v in V}
print(json.dumps(R, indent=1))
(ROOT / "spr-compile" / "attn_reg_resp.json").write_text(json.dumps(R, indent=1))
np.savez("/tmp/jfan_attn_resp.npz", **ex, **{f"where_{v.replace(' ', '_')}": where[v] for v in V})
