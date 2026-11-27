"""spr-attn-poc analysis (CPU): H2O-style heavy hitters in the response. Score per token = attn_received_norm (1 = a uniform
query's share), mean over the 8 full-attention layers; tokens with < MIN_Q later queries are left out (few-query noise).
Prints the aggregate, writes <root>/spr-compile/attn_poc.json and /tmp/jfan_attn_poc.npz (8 example traces + position profile).
  python scripts/tmp_spr/attn_poc.py"""
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
MIN_Q = 32
EX = ["ddded2260deb3a19_0", "8fa8d53e4921f7da_0", "4cf2a5d15f660f68_0", "d856021de1a7c178_0",
      "3b6900c1af24cf26_3", "7b103e7e04c817cb_0", "8ceac7261afc01aa_3", "cc172d7e2cc162ae_3"]
df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{ROOT}/spr-attn-poc/entropy/s*_c*.parquet"))), ignore_index=True)
df = df[df.finished].reset_index(drop=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])

S_TF = [np.stack(x) for x in df.attn_received_norm]
s = [x.mean(1) for x in S_TF]
keep = [np.arange(len(x)) < len(x) - MIN_Q for x in s]
allv = np.concatenate([x[k] for x, k in zip(s, keep)])
thr = float(np.percentile(allv, 95)); ethr = float(np.percentile(np.concatenate(df.entropy.values), 95))
R = {"n_traces": len(df), "n_tokens_scored": len(allv), "p50": float(np.median(allv)), "p95": thr, "p99": float(np.percentile(allv, 99)),
     "max": float(allv.max())}
srt = np.sort(allv)[::-1]
R["share_in_top1pct"] = float(srt[:len(srt) // 100].sum() / srt.sum()); R["share_in_top5pct"] = float(srt[:len(srt) // 20].sum() / srt.sum())
R["per_layer_share_in_top1pct"] = []
for f in range(S_TF[0].shape[1]):
    v = np.sort(np.concatenate([x[k, f] for x, k in zip(S_TF, keep)]))[::-1]
    R["per_layer_share_in_top1pct"].append(round(float(v[:len(v) // 100].sum() / v.sum()), 3))

rel = np.concatenate([np.arange(len(x))[k] / len(x) for x, k in zip(s, keep)])
hi = allv >= thr
bins = np.linspace(0, 1, 21)
R["mean_score_by_rel_position"] = [round(float(allv[(rel >= a) & (rel < b)].mean()), 3) for a, b in zip(bins[:-1], bins[1:])]
R["share_heavy_by_fifth"] = [round(float(hi[(rel >= a / 5) & (rel < (a + 1) / 5)].mean()), 3) for a in range(5)]
ids = np.concatenate([np.asarray(i)[k] for i, k in zip(df.ids, keep)])
ent = np.concatenate([np.asarray(e)[k] for e, k in zip(df.entropy, keep)])
c_hi, c_all = Counter(ids[hi].tolist()), Counter(ids.tolist())
R["top_heavy_tokens"] = [(texts[t], n, round(n / c_all[t], 2)) for t, n in c_hi.most_common(30)]
eh = ent >= ethr
R["overlap"] = {"P(high entropy | heavy)": float(eh[hi].mean()), "P(heavy | high entropy)": float(hi[eh].mean()), "base_rate": 0.05,
                "spearman_score_entropy": float(pd.Series(allv).corr(pd.Series(ent), method="spearman"))}
prev = np.concatenate([np.r_[False, np.asarray(e)[:-1] >= ethr][k] for e, k in zip(df.entropy, keep)])  # token right after a fork
R["overlap"]["P(heavy | previous token high entropy)"] = float(hi[prev].mean())
nl = np.concatenate([np.array(["\n" in texts[int(t)] for t in np.asarray(i)])[k] for i, k in zip(df.ids, keep)])
R["P(heavy | token holds a newline)"] = float(hi[nl].mean())

print(json.dumps({k: v for k, v in R.items() if k != "top_heavy_tokens"}, indent=1))
print("top heavy tokens (token, count, share of its uses that are heavy):", "  ".join(f"{t!r}:{n}({r})" for t, n, r in R["top_heavy_tokens"]))
(ROOT / "spr-compile" / "attn_poc.json").write_text(json.dumps(R, indent=1))
out = {"thr": thr, "ethr": ethr, "bins": bins, "profile": np.array(R["mean_score_by_rel_position"])}
for i, tid in enumerate(EX):
    j = df.index[df.trace_id == tid][0]
    out[f"{i}_{int(df.reward[j])}_s"] = np.where(keep[j], s[j], np.nan); out[f"{i}_{int(df.reward[j])}_e"] = np.asarray(df.entropy[j])
np.savez("/tmp/jfan_attn_poc.npz", **out)
