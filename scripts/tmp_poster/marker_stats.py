import json
from glob import glob

import numpy as np
import pandas as pd

ROOT = "/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr"
BINS = np.linspace(0, 1, 6)


def auroc(score, y):
    r = pd.Series(score).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


cue = pd.concat(pd.read_parquet(f, columns=["trace_id", "t", "T", "reward", "b"]) for f in glob(f"{ROOT}/spr-attr-entropy/belief/*.parquet"))
tok = pd.concat(pd.read_parquet(f, columns=["trace_id", "entropy", "attn_received", "attn_received_norm"]) for f in glob(f"{ROOT}/spr-attn-poc/entropy/*.parquet"))

flags = {"high entropy": [], "high attention": [], "normalised attention": []}
for r in tok.itertuples():
    for name, col, q in [("high entropy", r.entropy, 0.99), ("high attention", r.attn_received, 0.98), ("normalised attention", r.attn_received_norm, 0.98)]:
        x = np.stack(col).astype(float)
        x = x.mean(1) if x.ndim == 2 else x
        idx = np.flatnonzero(x >= np.quantile(x, q))
        flags[name] += [(r.trace_id, int(np.ceil((i + 1) / 8) * 8)) for i in idx]

cue["pos"] = cue.t / cue["T"]
cue["bin"] = np.clip(np.digitize(cue.pos, BINS) - 1, 0, len(BINS) - 2)
sets = {"all positions": cue}
for name, pairs in flags.items():
    keys = pd.DataFrame(pairs, columns=["trace_id", "t"]).drop_duplicates()
    sets[name] = cue.merge(keys, on=["trace_id", "t"])

out = {"bins": ((BINS[:-1] + BINS[1:]) / 2).tolist()}
for name, df in sets.items():
    out[name] = {
        "auroc": [auroc(g.b.to_numpy(), g.reward.to_numpy()) for _, g in df.groupby("bin")],
        "n": [int(len(g)) for _, g in df.groupby("bin")],
    }
    print(name, [round(v, 3) for v in out[name]["auroc"]], out[name]["n"], flush=True)
json.dump(out, open("marker_stats.json", "w"))
