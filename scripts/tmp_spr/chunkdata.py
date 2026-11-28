"""Paragraph chunks with causal advantages and frozen states, shared by adv_probe_states.py, chunk_contrastive.py, spr_chunk.py.
advantage run (attr=prefix, paragraphs): A_i = P(correct | through chunk i) - P(correct | through chunk i - 1) (generative probe);
class 0 negative (A <= -0.25) / 1 neutral (|A| <= 0.05) / 2 positive (A >= 0.25) / -1 left out or not scored.
states run (entropy, states=true; full or state_sep="\\n\\n"): h at response position t = state after token t.
load(adv, states) -> C (one row per chunk i >= 1 whose states exist: trace, prompt, i, a, w, T, position features, p_before,
y_cur, y_next, the raw deltas A_cur / A_next (generative probe) and Ab_cur / Ab_next (change of the gold log-prob b)) and h_before [N, D] (end of chunk i - 1), h_end [N, D] (end of chunk i), h_next [N, D] (end of chunk i + 1, or
zeros when chunk i is last; has_next marks it)."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from safetensors.numpy import load_file
from transformers import AutoTokenizer

from shape_rl.attr import cut_before_box, text_units
from shape_rl.belief import load_traces

ROOT = Path("/n/netscratch/ydu_lab/Lab/jfan425/shape-rl/outputs/spr")
cls = lambda A: -1 if np.isnan(A) else 0 if A <= -.25 else 1 if abs(A) <= .05 else 2 if A >= .25 else -1


def load(adv="chunkattr-causal-advantage/paragraphs-all", states="chunkattr-adv-probe/all-mixed"):
    cfg = OmegaConf.load(ROOT / adv / "config.yaml")
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    tr = {t.trace_id: t for t in load_traces(OmegaConf.merge(cfg, {"shard": 0, "num_shards": 1}), cfg.attr).itertuples()}
    df = pd.concat(map(pd.read_parquet, sorted(glob.glob(f"{ROOT / adv}/attr/s*_c*.parquet"))), ignore_index=True)
    U = {tid: text_units(tok, cut_before_box(tok, tr[tid].ids), "\n\n") for tid in df.trace_id.unique()}
    need = {tid: set((np.cumsum([n for _, n in u]) - 1).tolist()) for tid, u in U.items()}  # paragraph ends
    H = {}  # trace -> {position: state}; only the paragraph ends are kept in memory
    for fp in sorted(glob.glob(f"{ROOT / states}/entropy/s*_c*.parquet")):
        d = pd.read_parquet(fp)
        d = d[d.trace_id.isin(need.keys())]
        if d.empty:
            continue
        h = load_file(ROOT / states / "states" / f"{Path(fp).stem}.safetensors")["h"]
        for r in d.itertuples():
            pos = list(r.s_pos) if "s_pos" in d else range(r.T)
            H[r.trace_id] = {int(p): h[r.s_offset + j].astype(np.float32) for j, p in enumerate(pos) if int(p) in need[r.trace_id]}
        del h
    rows, hb, he, hn = [], [], [], []
    for tid, g in df.groupby("trace_id"):
        if tid not in H:
            continue
        t, at_h, u = tr[tid], H[tid], U[tid]
        ends = np.cumsum([n for _, n in u]); T = int(ends[-1])
        ref = g[g.starts.map(len) == 0].iloc[0]
        at = {T: ref.p_correct} | {int(s[0]): pc for s, pc in zip(g.starts, g.p_correct) if len(s)}
        atb = {T: ref.b} | {int(s[0]): b for s, b in zip(g.starts, g.b) if len(s)}
        bpos = {-1: 0, **{b: int(e) for b, e in enumerate(ends)}}
        adv_ = lambda i, m=at: m[bpos[i]] - m[bpos[i - 1]] if 0 <= i < len(u) and bpos[i] in m and bpos[i - 1] in m else np.nan
        for i, (a, w) in enumerate(u):
            e0, e1 = a - 1, a + w - 1
            e2 = int(ends[i + 1]) - 1 if i + 1 < len(u) else None
            if a < 1 or e0 not in at_h or e1 not in at_h or (e2 is not None and e2 not in at_h):
                continue
            rows.append(dict(trace_id=tid, prompt_id=t.prompt_id, reward=t.reward, i=i, n=len(u), a=a, w=w, T=T,
                             rel0=a / T, rel1=(a + w) / T, logw=np.log(w), logT=np.log(T), p_before=at.get(bpos[i - 1], np.nan),
                             y_cur=cls(adv_(i)), y_next=cls(adv_(i + 1)), A_cur=adv_(i), A_next=adv_(i + 1),
                             Ab_cur=adv_(i, atb), Ab_next=adv_(i + 1, atb), has_next=e2 is not None))
            hb.append(at_h[e0]); he.append(at_h[e1]); hn.append(at_h[e2] if e2 is not None else np.zeros_like(at_h[e1]))
    return pd.DataFrame(rows), np.stack(hb), np.stack(he), np.stack(hn)
