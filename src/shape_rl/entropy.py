"""Per-token entropy and log-prob of each response token of a stage-A rollout dataset (one forward pass per trace).
Row per trace: entropy[t] = entropy of pi(.|prompt + r_<t), the distribution r_t was sampled from (the "high-entropy token"
of Wang et al. 2025); logprob[t] = log pi(r_t | prompt + r_<t); T_cut = response length before the final \\boxed (attr.py).
entropy.attention: also attn_received / attn_received_norm [T, F] = attention token r_t receives as a key from later queries, per
full-attention layer (hidden.trace_pass; norm: 1 = a uniform query's share).
entropy.heads: per head, the attention every token of prompt + response receives (hidden.head_scores: acc = H2O's sum, mean,
dist = over the head's distance baseline) -> heads/<chunk>.safetensors [N, F, H] (float16, N = sum of sequence lengths),
rows hold offset (first row of the trace) and P (prompt length).
Shapes: B batch, L padded length, F full-attention layers, H heads."""
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from shape_rl import paths
from shape_rl.attr import cut_before_box
from shape_rl.belief import batches, load_traces, padded
from shape_rl.hidden import load_model, trace_pass
from shape_rl.rollout import check_config, write


def chunk_rows(model, tok, traces: pd.DataFrame, E, device) -> tuple[pd.DataFrame, dict]:
    full, rows, hs = [t.prompt_ids + t.ids for t in traces.itertuples()], [None] * len(traces), [None] * len(traces)
    for batch in batches([len(s) for s in full], E.batch_tokens):
        ids_BL, mask_BL = padded([full[k] for k in batch], device)
        P_B = torch.tensor([len(traces.prompt_ids.iloc[k]) for k in batch], device=device)
        r = trace_pass(model, ids_BL, mask_BL, [-1], P_B, heads=E.heads)
        for b, k in enumerate(batch):
            tr, P, T = traces.iloc[k], int(P_B[b]), len(traces.ids.iloc[k])
            rows[k] = dict(prompt_id=tr.prompt_id, trace_id=tr.trace_id, split=tr.split, reward=tr.reward, finished=tr.finished,
                           pass_rate=tr.pass_rate, T=T, T_cut=len(cut_before_box(tok, tr.ids)) if tr.reward == 1 else -1, ids=tr.ids,
                           entropy=r["entropy"][b, P - 1:P + T - 1].cpu().numpy().astype(np.float32),
                           logprob=r["logprob"][b, P - 1:P + T - 1].cpu().numpy().astype(np.float32),
                           **({k: r[k][b, P:P + T].cpu().numpy().astype(np.float32).tolist() for k in ("attn_received", "attn_received_norm")}
                              if E.attention else {}))
            if E.heads:
                hs[k] = {n: r[f"head_{n}"][b, :P + T].to("cpu", torch.float16) for n in ("acc", "mean", "dist")}
    df = pd.DataFrame(rows)
    if not E.heads:
        return df, {}
    df["P"], df["offset"] = [len(t.prompt_ids) for t in traces.itertuples()], np.cumsum([0] + [len(s) for s in full[:-1]])
    return df, {n: torch.cat([h[n] for h in hs]) for n in ("acc", "mean", "dist")}


def run(cfg):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    out, E = paths.run_dir(cfg), cfg.entropy
    (out / "entropy").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)
    traces = load_traces(cfg, E)
    tok, device, model = AutoTokenizer.from_pretrained(cfg.model.path), "cuda" if torch.cuda.is_available() else "cpu", None
    n_chunks = -(-len(traces) // E.chunk_traces)
    for c in range(n_chunks):
        f = out / "entropy" / f"s{cfg.shard:03d}_c{c:03d}.parquet"
        if f.exists():
            continue
        model = model or load_model(cfg.model.path, attn_implementation="eager" if E.attention or E.heads else "sdpa").to(device)
        t0 = time.time()
        df, heads = chunk_rows(model, tok, traces.iloc[c * E.chunk_traces:(c + 1) * E.chunk_traces], E, device)
        if heads:
            (out / "heads").mkdir(exist_ok=True)
            tmp = out / "heads" / f"{f.stem}.safetensors.tmp"
            save_file(heads, tmp)
            tmp.rename(out / "heads" / f"{f.stem}.safetensors")
        write(df, f)
        print(f"[entropy] shard {cfg.shard} chunk {c + 1}/{n_chunks}: {time.time() - t0:.0f}s", flush=True)
    (out / "entropy" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="entropy", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
