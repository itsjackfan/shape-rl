"""chunkattr-causal-advantage: chunk advantages A_i = P(correct | response through chunk i) - P(... through chunk i - 1), for the
generative probe (p_correct) and the fixed gold log-prob (b). Rows hold truncations [start = end of chunk b, rest removed];
the empty set is the full response. Writes spr-compile/advantage.json.   python scripts/tmp_spr/compile_advantage.py"""
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import OmegaConf
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from shape_rl.attr import cut_before_box
from shape_rl.belief import load_traces

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
RUNS = {"paragraphs": ROOT / "chunkattr-causal-advantage" / "paragraphs", "lines": ROOT / "chunkattr-causal-advantage" / "lines",
        "attention chunks": ROOT / "chunkattr-adv-attention-chunk",
        "paragraphs, all traces": ROOT / "chunkattr-causal-advantage" / "paragraphs-all",
        "paragraphs, 2500 prompts": ROOT / "chunkattr-causal-advantage" / "paragraphs-2500"}
R = {}
for v, d in RUNS.items():
    cfg = OmegaConf.load(d / "config.yaml")
    units = instantiate(cfg.attr.units)
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    tr = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
    df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{d}/attr/s*_c*.parquet"))), ignore_index=True)
    rows = []
    for tid, g in df.groupby("trace_id"):
        t = tr[tid]
        U = units(tok, cut_before_box(tok, t.ids), trace_id=tid); ends = np.cumsum([n for _, n in U]); T = int(ends[-1])
        at = {T: g[g.starts.map(len) == 0].iloc[0]}            # through the last chunk = the full response
        at |= {int(s[0]): r for s, (_, r) in zip(g.starts, g.iterrows()) if len(s)}
        bpos = {-1: 0, **{b: int(e) for b, e in enumerate(ends)}}
        for i in range(len(U)):
            if bpos[i] in at and bpos[i - 1] in at:
                a, z = at[bpos[i]], at[bpos[i - 1]]
                rows.append(dict(trace_id=tid, prompt_id=t.prompt_id, reward=t.reward, i=i, n=len(U), rel=(i + 1) / len(U),
                                 last=i == len(U) - 1, w=U[i][1], A_p=a.p_correct - z.p_correct, A_b=a.b - z.b, p_after=a.p_correct))
    A = pd.DataFrame(rows)
    rs = [spearmanr(g.A_p, g.A_b).statistic for _, g in A.groupby("trace_id") if g.A_p.std() > 0 and g.A_b.std() > 0]
    o = {"traces": int(A.trace_id.nunique()), "chunks_scored": len(A), "chunk_tokens_median": float(A.w.median())}
    for r, name in ((1, "correct"), (0, "incorrect")):
        q = A[A.reward == r]
        top = q.loc[q.groupby("trace_id").A_p.idxmax()]
        o[name] = dict(traces=int(q.trace_id.nunique()), frac_A_ge_0_25=float((q.A_p >= .25).mean()), frac_A_le_neg_0_25=float((q.A_p <= -.25).mean()),
                       mean_A_last_chunk=float(q[q["last"]].A_p.mean()), mean_A_other=float(q[~q["last"]].A_p.mean()),
                       top_chunk_is_last=float(top["last"].mean()), top_chunk_rel_position_median=float(top.rel.median()),
                       p_after_by_fifth=[round(float(q[(q.rel > a / 5) & (q.rel <= (a + 1) / 5)].p_after.mean()), 3) for a in range(5)])
    o["spearman_A_p_vs_A_b_within_trace"] = float(np.median(rs))
    if v == "paragraphs":  # against the Shapley paragraph credit of the same correct traces
        S = pd.read_parquet(ROOT / "spr-compile" / "paragraph_labels.parquet")[["trace_id", "j", "credit"]]
        m = A[A.reward == 1].merge(S, left_on=["trace_id", "i"], right_on=["trace_id", "j"])
        rr = [spearmanr(g.A_p, g.credit).statistic for _, g in m.groupby("trace_id") if len(g) > 3 and g.A_p.std() > 0 and g.credit.std() > 0]
        o["spearman_advantage_vs_shapley_credit"] = {"median": float(np.median(rr)), "frac_positive": float(np.mean(np.array(rr) > 0)), "traces": len(rr)}
    R[v] = o
    print(v, json.dumps(o, indent=1))
(ROOT / "spr-compile" / "advantage.json").write_text(json.dumps(R, indent=1))
