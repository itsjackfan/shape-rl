"""Per-token entropy and log-prob of each response token of a stage-A rollout dataset (one forward pass per trace).
Row per trace: entropy[t] = entropy of pi(.|prompt + r_<t), the distribution r_t was sampled from (the "high-entropy token"
of Wang et al. 2025); logprob[t] = log pi(r_t | prompt + r_<t); T_cut = response length before the final \\boxed (attr.py).
entropy.attention: also attn_received / attn_received_norm [T, F] = attention token r_t receives as a key from later queries, per
full-attention layer (hidden.trace_pass; norm: 1 = a uniform query's share).
entropy.heads: per head, the attention every token of prompt + response receives (hidden.head_scores: acc = H2O's sum, mean,
dist = over the head's distance baseline) -> heads/<chunk>.safetensors [N, F, H] (float16, N = sum of sequence lengths),
rows hold offset (first row of the trace) and P (prompt length).
entropy.states: post-norm last-layer state after each response token r_t (the state that predicts r_{t+1}) and that position's
query attention stats (entropy, mass on the prompt, mass on the last 32 keys; per full-attention layer) -> states/<chunk>.safetensors
h [N, D], q_attn [N, F, 3] (float16, N = sum of response lengths); rows hold s_offset. entropy.state_sep (e.g. "\n\n"): keep only
the states at the last token of each such unit of the response cut before its final \\boxed (attr.text_units); rows then hold
s_pos, the response positions kept (N = sum of their counts).
Shapes: B batch, L padded length, F full-attention layers, H heads, D hidden size."""
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from shape_rl import paths
from shape_rl.attr import cut_before_box, text_units
from shape_rl.belief import batches, load_traces, padded
from shape_rl.hidden import load_model, trace_pass
from shape_rl.rollout import check_config, write

SEPS = {"paragraphs": "\n\n", "lines": "\n"}  # names for state_sep (a Hydra override cannot carry a newline)


def chunk_rows(model, tok, traces: pd.DataFrame, E, device) -> tuple[pd.DataFrame, dict]:
    full, rows = [t.prompt_ids + t.ids for t in traces.itertuples()], [None] * len(traces)
    hs, ss = [None] * len(traces), [None] * len(traces)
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
            if E.states:
                keep = np.arange(T) if not E.state_sep else \
                    np.cumsum([n for _, n in text_units(tok, cut_before_box(tok, tr.ids), SEPS.get(E.state_sep, E.state_sep))]) - 1
                ix = torch.as_tensor(P + keep, device=device)
                ss[k] = {"h": r["h"][0, b, ix].to("cpu", torch.float16), "pos": keep,
                         "q_attn": torch.stack([r[n][b, ix] for n in ("attn_entropy", "attn_prompt", "attn_recent")], -1).to("cpu", torch.float16)}
    df, out = pd.DataFrame(rows), {}
    df["P"], df["offset"] = [len(t.prompt_ids) for t in traces.itertuples()], np.cumsum([0] + [len(s) for s in full[:-1]])
    df["s_offset"] = np.cumsum([0] + [len(t.ids) for t in traces.itertuples()][:-1])
    if E.states and E.state_sep:
        df["s_pos"] = [x["pos"].tolist() for x in ss]
        df["s_offset"] = np.cumsum([0] + [len(x["pos"]) for x in ss][:-1])
    if E.heads:
        out["heads"] = {n: torch.cat([h[n] for h in hs]) for n in ("acc", "mean", "dist")}
    if E.states:
        out["states"] = {n: torch.cat([x[n] for x in ss]) for n in ("h", "q_attn")}
    return df, out


def run(cfg):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    E = cfg.entropy
    out = paths.run_dir(cfg) / E.variant if E.variant else paths.run_dir(cfg)  # variants of one logged ablation (a sweep)
    (out / "entropy").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)
    traces = load_traces(cfg, E)
    tok, device, model = AutoTokenizer.from_pretrained(cfg.model.path), "cuda" if torch.cuda.is_available() else "cpu", None
    n_chunks = -(-len(traces) // E.chunk_traces)
    for c in range(n_chunks):
        f = out / "entropy" / f"s{cfg.shard:03d}_c{c:03d}.parquet"
        if f.exists():
            continue
        model = model or load_model(cfg.model.path, attn_implementation="eager" if E.attention or E.heads or E.states else "sdpa").to(device)
        t0 = time.time()
        df, tensors = chunk_rows(model, tok, traces.iloc[c * E.chunk_traces:(c + 1) * E.chunk_traces], E, device)
        for kind, t in tensors.items():
            (out / kind).mkdir(exist_ok=True)
            tmp = out / kind / f"{f.stem}.safetensors.tmp"
            save_file(t, tmp)
            tmp.rename(out / kind / f"{f.stem}.safetensors")
        write(df, f)
        print(f"[entropy] shard {cfg.shard} chunk {c + 1}/{n_chunks}: {time.time() - t0:.0f}s", flush=True)
    (out / "entropy" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="entropy", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
