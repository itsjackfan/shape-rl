import json
from glob import glob

import numpy as np
import pandas as pd

ROOT = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr/chunkattr-causal-advantage/paragraphs-2500-n64/attr"
BINS = np.linspace(0, 1, 6)

rows = []
for f in sorted(glob(f"{ROOT}/*.parquet")):
    df = pd.read_parquet(f, columns=["trace_id", "T", "starts", "p_correct"])
    df["start"] = [s[0] if len(s) else t for s, t in zip(df.starts, df["T"])]
    for _, g in df.groupby("trace_id"):
        g = g.sort_values("start")
        s, p = g.start.to_numpy(), g.p_correct.to_numpy()
        rows.append(pd.DataFrame({"pos": s[:-1] / g["T"].iloc[0], "d": np.diff(p)}))
d = pd.concat(rows)
d["bin"] = np.clip(np.digitize(d.pos, BINS) - 1, 0, len(BINS) - 2)
out = {"bins": ((BINS[:-1] + BINS[1:]) / 2).tolist(), "hurt": [], "neutral": [], "help": [], "abs": []}
for _, g in d.groupby("bin"):
    out["hurt"].append(float((g.d < -0.05).mean()))
    out["neutral"].append(float((g.d.abs() <= 0.05).mean()))
    out["help"].append(float((g.d > 0.05).mean()))
    out["abs"].append(float(g.d.abs().mean()))
print(out)
json.dump(out, open("pos_stats.json", "w"))
