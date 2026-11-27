"""spr: reproduce H2O's heavy-hitter statistic on our traces (CPU, from spr-attn-poc). H2O score of a key = SUM of the attention
it receives from all later queries (Algorithm 1). spr-attn-poc stores the MEAN over later queries (hidden.trace_pass), so
sum = mean * (number of later queries) = attn_received * (T - t - 1) for response token t (keys are response tokens only; the
prompt is not scored). Heads are already averaged; layers averaged here. Writes /tmp/jfan_h2o.npz for the figure.
  python scripts/tmp_spr/h2o_repro.py"""
import glob
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from transformers import AutoTokenizer

ROOT = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr"
EX = ["ddded2260deb3a19_0", "8fa8d53e4921f7da_0", "4cf2a5d15f660f68_0", "d856021de1a7c178_0",
      "3b6900c1af24cf26_3", "7b103e7e04c817cb_0", "8ceac7261afc01aa_3", "cc172d7e2cc162ae_3"]
df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{ROOT}/spr-attn-poc/entropy/s*_c*.parquet"))), ignore_index=True)
df = df[df.finished].reset_index(drop=True)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])

acc = []
for a in df.attn_received:
    a_TF = np.nan_to_num(np.stack(a)); T = len(a_TF)
    acc.append((a_TF * (T - np.arange(T) - 1)[:, None]).mean(1))
top1, top5, top20, slope, pos5 = [], [], [], [], np.zeros(5)
for s in acc:
    v = np.sort(s)[::-1]; n = len(v); tot = v.sum()
    top1.append(v[:max(1, n // 100)].sum() / tot); top5.append(v[:max(1, n // 20)].sum() / tot); top20.append(v[:n // 5].sum() / tot)
    r = np.arange(1, n // 5 + 1); slope.append(np.polyfit(np.log(r), np.log(v[:n // 5] + 1e-12), 1)[0])
    h = np.flatnonzero(s >= np.percentile(s, 95)); np.add.at(pos5, np.minimum((h / n * 5).astype(int), 4), 1)
print(f"{len(df)} traces. Per-trace share of accumulated attention (median): top 1% of tokens {np.median(top1):.2f}, "
      f"top 5% {np.median(top5):.2f}, top 20% {np.median(top20):.2f}")
print(f"log-log slope of score vs rank over the top 20% (median): {np.median(slope):.2f} (a power law is a straight line)")
print("where the per-trace top 5% sit, by fifth of the trace:", (pos5 / pos5.sum()).round(3).tolist())

w_acc, w_n = defaultdict(float), defaultdict(int)
for ids, s in zip(df.ids, acc):
    s = s / s.sum()  # each trace weighs the same
    for t, x in zip(ids, s):
        w_acc[t] += x; w_n[t] += 1
W = pd.DataFrame({"tok": list(w_acc), "acc": list(w_acc.values()), "n": [w_n[t] for t in w_acc]})
W["per_use"] = W.acc / W.n
print(f"per vocabulary word ({len(W)} words): Spearman(total accumulated score, frequency) {spearmanr(W.acc, W.n).statistic:.2f}; "
      f"Spearman(score per use, frequency) {spearmanr(W.per_use, W.n).statistic:.2f}")
print("top words by total accumulated score:", "  ".join(f"{texts[t]!r}" for t in W.nlargest(20, "acc").tok))
big = W[W.n >= 50]
print("top words by score per use (>= 50 uses):", "  ".join(f"{texts[t]!r}:{p * 1e3:.2f}" for t, p in zip(big.nlargest(20, "per_use").tok, big.nlargest(20, "per_use").per_use)))
out = {"w_acc": W.acc.values, "w_n": W.n.values, "pos5": pos5}
for i, tid in enumerate(EX):
    j = df.index[df.trace_id == tid][0]; out[f"{i}_{int(df.reward[j])}"] = acc[j]
np.savez("/tmp/jfan_h2o.npz", **out)
