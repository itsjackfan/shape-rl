"""spr: compile the split-test sweeps (spr-ent-split-tests, spr-attn-split-tests), finished chunks only. One line per variant;
writes spr-compile/split.json.   python scripts/tmp_spr/compile_split.py"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
R = {}
for sweep in ("spr-ent-split-tests", "spr-attn-split-tests"):
    for v in ("loo-chunks", "shapley-chunks", "loo-tokens", "loo-random", "shapley-tokens", "shapley-random"):
        fs = sorted(glob.glob(f"{ROOT}/{sweep}/{v}/attr/s*_c*.parquet"))
        if not fs:
            continue
        df = pd.concat(map(pd.read_parquet, fs), ignore_index=True)
        ref = df[df.starts.map(len) == 0].set_index("trace_id")
        d = df[df.starts.map(len) > 0].copy()
        d["dp"] = ref.p_correct.reindex(d.trace_id).values - d.p_correct
        d["db"] = ref.b.reindex(d.trace_id).values - d.b
        d["n_rm"] = d.sizes.map(sum)
        rs = [spearmanr(g.db, g.dp).statistic for _, g in d.groupby("trace_id") if g.dp.std() > 0 and g.db.std() > 0]
        o = dict(shards_done=len(glob.glob(f"{ROOT}/{sweep}/{v}/attr/*.done")), traces=len(ref), sets=len(d),
                 sets_per_trace=len(d) / len(ref), tokens_removed_median=float(d.n_rm.median()),
                 frac_trace_removed_median=float((d.n_rm / d["T"]).median()),
                 sets_drop_half=float((d.dp >= .5).mean()), traces_any_drop_half=float(d.groupby("trace_id").dp.max().ge(.5).mean()),
                 mean_drop=float(d.dp.mean()), mean_drop_per_100_tokens=float((d.dp / d.n_rm).mean() * 100),
                 sets_logprob_drop_1nat=float((d.db > 1).mean()), agreement=float(np.median(rs)) if rs else float("nan"))
        R[f"{sweep}/{v}"] = o
        print(f"{sweep.split('-')[1]:4s} {v:15s} shards {o['shards_done']}/4 traces {o['traces']:3d} sets/trace {o['sets_per_trace']:5.0f} "
              f"removed {o['tokens_removed_median']:4.0f} tok ({o['frac_trace_removed_median']:.3f}) | halving sets {o['sets_drop_half']:.3f} "
              f"traces {o['traces_any_drop_half']:.2f} | mean drop {o['mean_drop']:.4f} per100tok {o['mean_drop_per_100_tokens']:.4f} | "
              f"logprob>1nat {o['sets_logprob_drop_1nat']:.3f} | agreement {o['agreement']:.2f}")
(ROOT / "spr-compile" / "split.json").write_text(json.dumps(R, indent=1))
