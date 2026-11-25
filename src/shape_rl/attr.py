"""Counterfactual token attribution (spr). Per selected trace: P prompt tokens, response r_0..r_{T-1} cut before its final
\\boxed (the trace minus its stated answer). Remove a set S of response positions (the tokens are deleted: the sequence gets
shorter), append cue + gold + "}", and score
  b(S)       = sum log p(gold tokens | prompt + r without S + cue)    (belief.gold_scores)
  ent_gold(S) = mean entropy of pi at the gold tokens.
S = union of windows [start, start + size). One row per (trace, S); the reference S = {} has no windows.
Token attribution (offline): phi_t = mean of b({}) - b(S) over the sets S that hold t (loo), or a regression of b(S) on the
membership of S (shapley). Trace and anchor indexing as in belief.py (trace_id joins the two).
Shapes: B batch, L padded length, P scored tokens, T response length after the cut.
"""
import bisect
import time
import zlib

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate

from shape_rl import paths
from shape_rl.belief import batches, gold_scores, load_traces, padded, split_cue
from shape_rl.hidden import load_model
from shape_rl.rollout import check_config, write


def loo_sets(T: int, rng, sizes, step: int) -> list[tuple[list[int], list[int]]]:
    """Sliding windows: every start (stride `step`) of every size that fits. -> [(starts, sizes)]"""
    return [([s], [w]) for w in sizes for s in range(0, T - w + 1, step)]


def shapley_sets(T: int, rng, sizes, max_windows: int, n_sets: int) -> list[tuple[list[int], list[int]]]:
    """n_sets unions of 1..max_windows windows (uniform count, size from `sizes`, start uniform over the fitting range)."""
    out = []
    for _ in range(n_sets):
        w_K = rng.choice(np.array(sizes), rng.integers(1, max_windows + 1))
        s_K = rng.integers(0, np.maximum(T - w_K, 0) + 1)
        out.append((s_K.tolist(), w_K.tolist()))
    return out


def kept(T: int, starts, sizes) -> np.ndarray:
    keep_T = np.ones(T, bool)
    for s, w in zip(starts, sizes):
        keep_T[s:s + w] = False
    return keep_T


def cut_before_box(tok, ids: list[int]) -> list[int]:
    """Response ids before the token that holds the backslash of the last \\boxed."""
    i = tok.decode(ids).rfind("\\boxed")
    return ids[:bisect.bisect(range(len(ids) + 1), i, key=lambda k: len(tok.decode(ids[:k]))) - 1]


def chunk_rows(model, tok, traces: pd.DataFrame, A, make_sets, seed, device) -> pd.DataFrame:
    """-> one row per (trace, removal set): starts, sizes, b, ent_gold."""
    cue_gold = {a: split_cue(tok, A.cue, a) for a in traces.answer.unique()}
    rows, seqs, n_gold = [], [], []
    for tr in traces.itertuples():
        r_T = np.array(cut_before_box(tok, tr.ids), dtype=np.int64)
        cue_ids, gold_ids = cue_gold[tr.answer]
        rng = np.random.default_rng([seed, zlib.crc32(tr.trace_id.encode())])
        for starts, sizes in [([], [])] + make_sets(len(r_T), rng):
            rows.append(dict(prompt_id=tr.prompt_id, trace_id=tr.trace_id, split=tr.split, pass_rate=tr.pass_rate, T=len(r_T),
                             starts=starts, sizes=sizes))
            seqs.append(tr.prompt_ids + r_T[kept(len(r_T), starts, sizes)].tolist() + cue_ids + gold_ids)
            n_gold.append(len(gold_ids))
    b_N, ent_N = np.empty(len(rows)), np.empty(len(rows))
    for batch in batches([len(s) for s in seqs], A.batch_tokens):
        ids_BL, mask_BL = padded([seqs[k] for k in batch], device)
        n_B = torch.tensor([n_gold[k] for k in batch], device=device)
        lp_BP, ent_BP, _ = gold_scores(model, ids_BL, mask_BL, n_B)
        b_N[batch], ent_N[batch] = lp_BP.sum(1).cpu().numpy(), (ent_BP.sum(1) / n_B).cpu().numpy()
    return pd.DataFrame(rows).assign(b=b_N, ent_gold=ent_N)


def run(cfg):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    out, A = paths.run_dir(cfg), cfg.attr
    (out / "attr").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)  # shards share one dir and its config (as belief.py)
    traces, make_sets = load_traces(cfg, A), instantiate(A.sets)
    tok, device, model = AutoTokenizer.from_pretrained(cfg.model.path), "cuda" if torch.cuda.is_available() else "cpu", None
    n_chunks = -(-len(traces) // A.chunk_traces)
    for c in range(n_chunks):
        f = out / "attr" / f"s{cfg.shard:03d}_c{c:03d}.parquet"
        if f.exists():
            continue
        model = model or load_model(cfg.model.path).to(device)
        t0 = time.time()
        df = chunk_rows(model, tok, traces.iloc[c * A.chunk_traces:(c + 1) * A.chunk_traces], A, make_sets, cfg.seed, device)
        write(df, f)
        print(f"[attr] shard {cfg.shard} chunk {c + 1}/{n_chunks}: {len(df)} sets, {time.time() - t0:.0f}s", flush=True)
    (out / "attr" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="attr", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
