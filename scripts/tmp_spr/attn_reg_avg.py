"""spr-attn-reg-poc, head-averaged (CPU): the three per-head scores averaged over the 16 heads of each full-attention layer,
and over all 128 heads; same heavy-hitter statistics as attn_reg.py.   python scripts/tmp_spr/attn_reg_avg.py"""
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
MIN_Q, SCORES, ETHR = 32, ("acc", "mean", "dist"), 1.3394
EX = ["ddded2260deb3a19_0", "8fa8d53e4921f7da_0", "4cf2a5d15f660f68_0", "d856021de1a7c178_0",
      "3b6900c1af24cf26_3", "7b103e7e04c817cb_0", "8ceac7261afc01aa_3", "cc172d7e2cc162ae_3"]
CATS = ["first token", "rest of prompt", "resp 1/5", "resp 2/5", "resp 3/5", "resp 4/5", "resp 5/5"]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])

share = {s: [] for s in SCORES}                  # per trace: [9] top-1% share (8 layers, then all heads)
where = {s: np.zeros((9, 7)) for s in SCORES}
slope = {s: [] for s in SCORES}
hi_tok, hi_ent, ex = Counter(), [], {}
for f in sorted(glob.glob(f"{D}/entropy/s*_c*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "finished", "ids", "entropy", "P", "T", "offset"])
    st = {k: v.astype(np.float32) for k, v in load_file(D / "heads" / f"{Path(f).stem}.safetensors").items()}
    for r in df.itertuples():
        if not r.finished:
            continue
        L = r.P + r.T; n = L - MIN_Q; k = max(1, n // 100)
        cls = np.r_[0, np.ones(r.P - 1), 2 + np.minimum((np.arange(r.T) / r.T * 5).astype(int), 4)][:n].astype(int)
        for s in SCORES:
            x = st[s][r.offset:r.offset + L][:n]
            x = np.concatenate([x.mean(2), x.mean((1, 2))[:, None]], 1)       # [n, 9]
            idx = np.argpartition(-x, k - 1, axis=0)[:k]
            share[s].append(np.take_along_axis(x, idx, 0).sum(0) / x.sum(0).clip(1e-12))
            np.add.at(where[s], (np.arange(9)[None, :], cls[idx]), 1)
            v = np.sort(x[:, 8])[::-1][:n // 5]
            slope[s].append(np.polyfit(np.log(np.arange(1, len(v) + 1)), np.log(v + 1e-12), 1)[0])
            if s == "dist":
                resp = idx[:, 8][idx[:, 8] >= r.P] - r.P
                hi_tok.update(np.asarray(r.ids)[resp].tolist())
                hi_ent.append((np.asarray(r.entropy)[resp] >= ETHR).mean() if resp.size else np.nan)
            if r.trace_id in EX:
                ex[f"{EX.index(r.trace_id)}_{s}"] = st[s][r.offset:r.offset + L].mean((1, 2)); ex[f"{EX.index(r.trace_id)}_P"] = r.P

R = {}
for s in SCORES:
    sh = np.median(np.stack(share[s]), 0)
    R[s] = {"top1pct_share_all_heads_avg": round(float(sh[8]), 3), "top1pct_share_per_layer_avg": sh[:8].round(3).tolist(),
            "loglog_slope_top20pct": round(float(np.median(slope[s])), 2),
            "where_top1pct_all_heads_avg": dict(zip(CATS, (where[s][8] / where[s][8].sum()).round(3).tolist()))}
R["dist_heavy_response_tokens"] = [(texts[t], n) for t, n in hi_tok.most_common(20)]
R["dist_heavy_frac_high_entropy"] = round(float(np.nanmean(hi_ent)), 3)
print(json.dumps(R, indent=1))
(ROOT / "spr-compile" / "attn_reg_avg.json").write_text(json.dumps(R, indent=1))
np.savez("/tmp/jfan_attn_reg_avg.npz", **ex, **{f"where_{s}": where[s][8] for s in SCORES})
