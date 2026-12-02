import json
from glob import glob

import numpy as np
import pandas as pd

ROOT = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr"
RUNS = {
    "lines": "chunkattr-causal-advantage/lines",
    "paragraphs": "chunkattr-causal-advantage/paragraphs",
    "high attention": "chunkattr-adv-attention-chunk",
    "paragraphs (64 samples)": "chunkattr-causal-advantage/paragraphs-2500-n64",
}


def deltas(df):
    df = df.assign(start=[s[0] if len(s) else t for s, t in zip(df.starts, df["T"])])
    out_d, out_len = [], []
    for _, g in df.groupby("trace_id"):
        g = g.sort_values("start")
        out_d.append(np.diff(g.p_correct.to_numpy()))
        out_len.append(np.diff(g.start.to_numpy()))
    return np.concatenate(out_d), np.concatenate(out_len)


stats = {}
for name, run in RUNS.items():
    df = pd.concat(pd.read_parquet(f) for f in sorted(glob(f"{ROOT}/{run}/attr/*.parquet")))
    d, n = deltas(df)
    stats[name] = {
        "traces": int(df.trace_id.nunique()),
        "chunks": int(len(d)),
        "mean_tokens": float(n.mean()),
        "hurt": float((d < -0.05).mean()),
        "neutral": float((abs(d) <= 0.05).mean()),
        "help": float((d > 0.05).mean()),
        "hist": np.histogram(d, bins=np.linspace(-1, 1, 41))[0].tolist(),
    }
    print(name, {k: v for k, v in stats[name].items() if k != "hist"}, flush=True)
json.dump(stats, open("chunk_stats.json", "w"))
