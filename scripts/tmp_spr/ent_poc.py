"""spr-ent-poc analysis (CPU): (1) does the high-entropy token artifact hold (a heavy-tailed minority of high-entropy tokens,
dominated by transition / forking words)? (2) how long are the segments when a trace is split after each high-entropy token?
  python scripts/tmp_spr/ent_poc.py   (reads <root>/spr-ent-poc/entropy/, writes <root>/spr-compile/ent_poc.json)"""
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{ROOT}/spr-ent-poc/entropy/s*_c*.parquet"))), ignore_index=True)
df = df[df.finished]
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
texts = tok.batch_decode([[i] for i in range(len(tok))])
H = np.concatenate(df.entropy.values)
ids = np.concatenate([np.asarray(i) for i in df.ids.values])
R = {"n_traces": len(df), "n_tokens": len(H)}

q = {p: float(np.percentile(H, p)) for p in (50, 80, 90, 95, 99)}
R["entropy_percentiles"] = q
R["frac_tokens_below_0.01"] = float((H < .01).mean())
R["frac_entropy_mass_in_top20pct"] = float(np.sort(H)[::-1][:len(H) // 5].sum() / H.sum())
print(f"{len(df)} traces, {len(H)} tokens; entropy percentiles (nats) {', '.join(f'p{k} {v:.3f}' for k, v in q.items())}")
print(f"tokens with entropy < 0.01: {R['frac_tokens_below_0.01']:.2f}; share of all entropy in the top 20% of tokens: {R['frac_entropy_mass_in_top20pct']:.2f}")

hi = H >= q[80]
c_hi, c_all = Counter(ids[hi].tolist()), Counter(ids.tolist())
top = [(texts[t], n, n / c_all[t]) for t, n in c_hi.most_common(40)]
R["top_high_entropy_tokens"] = [(t, n, round(r, 2)) for t, n, r in top]
print("most frequent tokens among the top 20% entropy (token, count, share of that token's uses that are high-entropy):")
print("  " + "  ".join(f"{t!r}:{n}({r:.2f})" for t, n, r in top))

starts = np.concatenate([np.r_[True, ["\n" in texts[int(t)] for t in np.asarray(i)[:-1]]] for i in df.ids.values])  # token follows a newline
R["frac_high_entropy_at_line_start"] = float(starts[hi].mean()); R["frac_all_at_line_start"] = float(starts.mean())
print(f"share of high-entropy tokens that open a line: {R['frac_high_entropy_at_line_start']:.2f} (all tokens: {R['frac_all_at_line_start']:.2f})")

rel = np.concatenate([np.arange(len(e)) / len(e) for e in df.entropy.values])
R["frac_high_by_fifth"] = [float(hi[(rel >= a / 5) & (rel < (a + 1) / 5)].mean()) for a in range(5)]
by = df.assign(mean_H=df.entropy.map(np.mean), frac_hi=df.entropy.map(lambda e: (e >= q[80]).mean())).groupby("reward")[["mean_H", "frac_hi"]].mean()
R["by_outcome"] = by.round(4).to_dict()
print("share of high-entropy tokens by fifth of the trace:", [round(x, 3) for x in R["frac_high_by_fifth"]])
print("mean entropy / share high-entropy, incorrect vs correct traces:", by.round(3).to_dict("index"))

R["segments"] = {}
for name, thr in [("p80", q[80]), ("p90", q[90]), ("p95", q[95]), ("p99", q[99]), ("1 nat", 1.0), ("2 nats", 2.0)]:
    n_seg, lens = [], []
    for e in df.entropy.values:
        cuts = np.r_[0, np.flatnonzero(e >= thr), len(e)]  # a segment starts at each high-entropy token (the fork)
        L = np.diff(np.unique(cuts)); L = L[L > 0]
        n_seg.append(len(L)); lens += L.tolist()
    lens = np.array(lens)
    R["segments"][name] = dict(threshold=float(thr), segments_per_trace_median=float(np.median(n_seg)), tokens_median=float(np.median(lens)),
                               tokens_mean=float(lens.mean()), tokens_p10=float(np.percentile(lens, 10)), tokens_p90=float(np.percentile(lens, 90)),
                               frac_single_token=float((lens == 1).mean()))
    s = R["segments"][name]
    print(f"split at entropy >= {name} ({thr:.2f} nats): {s['segments_per_trace_median']:.0f} segments per trace (median); tokens per segment "
          f"median {s['tokens_median']:.0f}, mean {s['tokens_mean']:.1f}, p10 {s['tokens_p10']:.0f}, p90 {s['tokens_p90']:.0f}; single-token {s['frac_single_token']:.2f}")
print("for reference: paragraphs median 65 tokens (mean 125), lines median 18 (mean 23)")
(ROOT / "spr-compile").mkdir(exist_ok=True)
(ROOT / "spr-compile" / "ent_poc.json").write_text(json.dumps(R, indent=1))
