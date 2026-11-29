"""spr-attn-reg-poc analysis (CPU): per-head heavy hitters over prompt + response, for three scores (acc = H2O sum, mean,
dist = over the head's distance baseline). Keys with < MIN_Q later queries left out. Writes spr-compile/attn_reg.json and
/tmp/jfan_attn_reg.npz.   python scripts/tmp_spr/attn_reg.py"""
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
MIN_Q, SCORES = 32, ("acc", "mean", "dist")
EX = ["ddded2260deb3a19_0", "8fa8d53e4921f7da_0", "4cf2a5d15f660f68_0", "d856021de1a7c178_0",
      "3b6900c1af24cf26_3", "7b103e7e04c817cb_0", "8ceac7261afc01aa_3", "cc172d7e2cc162ae_3"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])
ethr = 1.3394  # spr-ent-poc 95th percentile

share1 = {s: [] for s in SCORES}          # per trace: [F, H] share of the score held by the top 1% of keys
where = {s: np.zeros((8, 16, 7)) for s in SCORES}  # top-1% keys: first token, rest of prompt, response fifths 1..5
sink = []                                  # per trace: [F, H] share of acc on position 0
dist_hi_tok, dist_hi_ent, n_resp_hi = Counter(), [], 0
ex = {}
for f in sorted(glob.glob(f"{D}/entropy/s*_c*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "finished", "ids", "entropy", "P", "T", "offset"])
    st = {k: v.astype(np.float32) for k, v in load_file(D / "heads" / f"{Path(f).stem}.safetensors").items()}
    for r in df.itertuples():
        if not r.finished:
            continue
        L = r.P + r.T; n = L - MIN_Q; k = max(1, n // 100)
        rel = np.r_[np.zeros(r.P), 1 + np.minimum((np.arange(r.T) / r.T * 5).astype(int), 4)][:n]
        rel[0] = -1  # first token
        cls = np.where(rel == -1, 0, np.where(rel == 0, 1, rel + 1)).astype(int)
        for s in SCORES:
            x = st[s][r.offset:r.offset + L][:n]                 # [n, F, H]
            idx = np.argpartition(-x, k - 1, axis=0)[:k]         # top-1% keys per head
            share1[s].append(np.take_along_axis(x, idx, 0).sum(0) / x.sum(0).clip(1e-12))
            np.add.at(where[s], (np.arange(8)[None, :, None], np.arange(16)[None, None, :], cls[idx]), 1)
            if s == "dist":
                resp = idx[idx >= r.P] - r.P
                ids, ent = np.asarray(r.ids), np.asarray(r.entropy)
                dist_hi_tok.update(ids[resp].tolist()); dist_hi_ent.append((ent[resp] >= ethr).mean() if resp.size else np.nan)
        a = st["acc"][r.offset:r.offset + L]
        sink.append(a[0] / a.sum(0).clip(1e-12))
        if r.trace_id in EX:
            ex[r.trace_id] = {s: st[s][r.offset:r.offset + L] for s in SCORES} | {"P": r.P}

R = {}
for s in SCORES:
    sh = np.median(np.stack(share1[s]), 0)                      # [F, H] median over traces
    w = where[s] / where[s].sum(-1, keepdims=True)              # [F, H, 7]
    R[s] = {"top1pct_share_median_over_heads": float(np.median(sh)), "top1pct_share_max_head": float(sh.max()),
            "most_concentrated_heads": [(int(f), int(h), round(float(sh[f, h]), 3)) for f, h in zip(*np.unravel_index(np.argsort(-sh, None)[:5], sh.shape))],
            "where_top1pct_all_heads": dict(zip(["first token", "rest of prompt", "resp 1/5", "resp 2/5", "resp 3/5", "resp 4/5", "resp 5/5"],
                                                (where[s].sum((0, 1)) / where[s].sum()).round(3).tolist())),
            "heads_mostly_first_token": int((w[..., 0] > .5).sum()), "heads_mostly_last_fifth": int((w[..., 6] > .5).sum())}
R["first_token_share_of_acc"] = {"median_over_heads": float(np.median(np.median(np.stack(sink), 0))),
                                 "heads_above_half": int((np.median(np.stack(sink), 0) > .5).sum())}
R["dist_heavy_response_tokens"] = [(texts[t], n) for t, n in dist_hi_tok.most_common(25)]
R["dist_heavy_frac_high_entropy"] = float(np.nanmean(dist_hi_ent))
print(json.dumps(R, indent=1))
(ROOT / "spr-compile" / "attn_reg.json").write_text(json.dumps(R, indent=1))
np.savez("/tmp/jfan_attn_reg.npz", **{f"{i}_{s}": ex[t][s] for i, t in enumerate(EX) for s in SCORES},
         **{f"{i}_P": ex[t]["P"] for i, t in enumerate(EX)}, **{f"where_{s}": where[s] for s in SCORES},
         **{f"share_{s}": np.median(np.stack(share1[s]), 0) for s in SCORES})
