"""Belief lens (ssl-1, stage S0). At anchors along each sampled response: the log-probability of the gold answer after a cue
(what the model would answer if asked now), with the hidden state, next-token entropy and attention statistics at the same
position. Two hops to test offline: lens -> success, and state -> lens.

Indexing as in rollout.py: response tokens r_0..r_{T-1} follow the P prompt tokens; anchor t = response tokens in the prefix,
its state h(s_t) is at absolute position P + t - 1 (the state that predicts r_t; t = 0: the prompt-only state).
b_t = sum log p(gold tokens | prompt + r_<t + cue); ent_gold = mean entropy of pi at the gold tokens. Shapes: B batch, L padded length, D hidden, N anchor rows, F full-attention
layers; h{layer}_w{w} = mean state over the last w response positions ending at P + t - 1 (t = 0: the prompt-only state).
"""
import time
from functools import lru_cache
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from safetensors.torch import save_file

from shape_rl import paths
from shape_rl.hidden import load_model, states_at, trace_pass
from shape_rl.rewards import _match, grade
from shape_rl.rollout import check_config, select_traces, write


def split_cue(tok, cue: str, gold: str) -> tuple[list[int], list[int]]:
    """Token ids of cue + gold + "}" split at the cue boundary by character offsets: a token straddling it (e.g. "{\\") is
    scored with the gold (its cost is the same at every anchor of the prompt, so b_t - b_0 cancels it)."""
    enc = tok(cue + gold + "}", add_special_tokens=False, return_offsets_mapping=True)
    k = next(i for i, (_, end) in enumerate(enc.offset_mapping) if end > len(cue))
    return enc.input_ids[:k], enc.input_ids[k:]


def anchors(T: int, stride: int) -> np.ndarray:
    """0, stride, 2 stride, ... < T, plus T - 1 (the state before the last response token)."""
    return np.unique(np.append(np.arange(0, T, stride), T - 1))


def window(P: int, t: int, w: int) -> tuple[int, int]:
    """Absolute positions [start, end] of the w states ending at h(s_t), clipped to the response (t = 0: the prompt-only state)."""
    end = P + t - 1
    return max(P - 1, end - w + 1), end


def batches(lengths, batch_tokens):
    """Length-sorted index batches of <= batch_tokens padded tokens (as encode.chunk_states)."""
    batch = []
    for k in sorted(range(len(lengths)), key=lambda k: lengths[k]):
        if batch and (len(batch) + 1) * lengths[k] > batch_tokens:
            yield batch
            batch = []
        batch.append(k)
    if batch:
        yield batch


def padded(seqs, device):
    ids_BL = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
    mask_BL = torch.zeros_like(ids_BL)
    for b, s in enumerate(seqs):
        ids_BL[b, :len(s)], mask_BL[b, :len(s)] = torch.tensor(s), 1
    return ids_BL.to(device), mask_BL.to(device)


@torch.no_grad()
def gold_scores(model, ids_BL, mask_BL, n_B, accept_BV=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score the last n_B[b] valid tokens of each row -> log p(token | preceding tokens) [B, P], the entropy of pi before each
    scored token [B, P] (both 0 past n_B[b]), and the post-norm state before the first scored token [B, D] (its logits are the belief).
    accept_BV: the last scored token is scored as the total probability of these tokens (closing_masks)."""
    L_B, off = mask_BL.sum(1), torch.arange(int(n_B.max()), device=ids_BL.device)
    pos_BP = ((L_B - n_B - 1)[:, None] + off).clamp(0, ids_BL.shape[1] - 1)
    x_BPD = states_at(model, ids_BL, mask_BL, pos_BP)
    lp_BPV = torch.log_softmax(model.lm_head(x_BPD).float(), -1)
    tgt_BP = ids_BL.gather(1, (pos_BP + 1).clamp(max=ids_BL.shape[1] - 1))
    keep_BP = off[None] < n_B[:, None]
    lp_BP = lp_BPV.gather(-1, tgt_BP[..., None])[..., 0] * keep_BP
    if accept_BV is not None:
        b_B, last_B = torch.arange(len(n_B), device=n_B.device), n_B - 1
        lp_BP[b_B, last_B] = lp_BPV[b_B, last_B].masked_fill(~accept_BV, float("-inf")).logsumexp(-1)
    ent_BP = -(lp_BPV.exp() * lp_BPV).sum(-1) * keep_BP
    return lp_BP, ent_BP, x_BPD[:, 0]


@lru_cache(maxsize=4)
def vocab_texts(tok) -> tuple[str, ...]:
    return tuple(tok.batch_decode([[i] for i in range(len(tok))]))


@lru_cache(maxsize=64)
def _starting_with(tok, text: str, V: int) -> torch.Tensor:
    m_V = torch.zeros(V, dtype=torch.bool)
    m_V[:len(tok)] = torch.tensor([t.startswith(text) for t in vocab_texts(tok)])
    return m_V


def closing_masks(tok, last_ids, V: int) -> torch.Tensor:
    """[B, V]: the tokens whose text starts with the text of last_ids[b], the closing token of the gold. A lone "}" is rare
    after a trace that ends in "$": the model writes "}$" or "}." (single tokens in Qwen), so all of them count as the close."""
    return torch.stack([_starting_with(tok, tok.decode([i]), V) for i in last_ids])


def answer_logprob(model, ids_BL, mask_BL, n_B) -> tuple[torch.Tensor, torch.Tensor]:
    """b_B = sum log p(scored tokens), h_cue_BD (gold_scores). -> ([B], [B, D])"""
    lp_BP, _, h_BD = gold_scores(model, ids_BL, mask_BL, n_B)
    return lp_BP.sum(1), h_BD


@torch.no_grad()
def greedy_answers(model, tok, seqs, n_new, device) -> list[str]:
    """Greedy continuation of each prefix + cue, decoded up to the first "}" (left-padded batch, as HF generate needs)."""
    L, pad = max(map(len, seqs)), tok.pad_token_id
    ids_BL, mask_BL = torch.full((len(seqs), L), pad), torch.zeros(len(seqs), L, dtype=torch.long)
    for b, s in enumerate(seqs):
        ids_BL[b, L - len(s):], mask_BL[b, L - len(s):] = torch.tensor(s), 1
    out = model.generate(input_ids=ids_BL.to(device), attention_mask=mask_BL.to(device), max_new_tokens=n_new, do_sample=False,
                         pad_token_id=pad)
    return [tok.decode(o[L:], skip_special_tokens=True).split("}")[0] for o in out]


def trace_table(prompts: pd.DataFrame, max_correct=None, max_incorrect=None) -> pd.DataFrame:
    """Stage A prompts (rollout/s*.prompts.parquet) -> one row per sampled trace; reward -1 = truncated. max_correct /
    max_incorrect: keep only the first such finished traces of each prompt (rollout.select_traces); None = every trace."""
    pick = (lambda rs: range(len(rs))) if max_correct is None else (lambda rs: select_traces(rs, max_correct, max_incorrect))
    rows = [dict(prompt_id=p.prompt_id, trace_id=f"{p.prompt_id}_{i}", split=p.split, answer=p.answer, pass_rate=p.pass_rate,
                 prompt_ids=p.prompt_ids.tolist(), ids=p.sample_ids[i].tolist(),  # python ints: vLLM requests reject numpy ints
                 reward=int(p.sample_rewards[i]),
                 finished=bool(p.sample_rewards[i] >= 0))
            for p in prompts.itertuples() for i in pick(p.sample_rewards)]
    return pd.DataFrame(rows)


def load_traces(cfg, B) -> pd.DataFrame:
    """This shard's traces of the stage-A dataset B.data (rollout/s*.prompts.parquet under output_root)."""
    prompts = pd.concat([pd.read_parquet(f) for f in sorted((Path(cfg.output_root) / B.data / "rollout").glob("s*.prompts.parquet"))],
                        ignore_index=True)
    if B.mixed_only:
        prompts = prompts[(prompts.pass_rate > 0) & (prompts.pass_rate < 1)]
    return trace_table(prompts, B.max_correct, B.max_incorrect).iloc[cfg.shard::cfg.num_shards].reset_index(drop=True)


def chunk_rows(model, tok, traces: pd.DataFrame, B, device):
    """-> anchor rows (DataFrame) and tensors {h{layer}_w{w}: [N, D], h_cue: [N, D]} (bf16, CPU) for one chunk of traces."""
    cue_gold = {a: split_cue(tok, B.cue, a) for a in traces.answer.unique()}
    rows, h_win, cue_seqs, greedy_seqs, golds = [], {f"h{k}_w{w}": [] for k in B.layers for w in B.windows}, [], [], []
    full = [t.prompt_ids + t.ids for t in traces.itertuples()]
    for batch in batches([len(s) for s in full], B.batch_tokens):
        ids_BL, mask_BL = padded([full[k] for k in batch], device)
        r = trace_pass(model, ids_BL, mask_BL, B.layers, torch.tensor([len(traces.prompt_ids.iloc[k]) for k in batch], device=device),
                       recent=B.recent)
        for b, k in enumerate(batch):
            tr, P, T = traces.iloc[k], len(traces.prompt_ids.iloc[k]), len(traces.ids.iloc[k])
            cue_ids, gold_ids = cue_gold[tr.answer]
            for t in anchors(T, B.stride):
                pos = P + t - 1
                for i, layer in enumerate(B.layers):
                    for w in B.windows:
                        s, e = window(P, t, w)
                        h_win[f"h{layer}_w{w}"].append(r["h"][i, b, s:e + 1].float().mean(0).to("cpu", torch.bfloat16))
                ent = {f"ent_w{w}": r["entropy"][b, slice(*window(P, t, w))].mean().item() for w in B.windows}
                rows.append(dict(prompt_id=tr.prompt_id, trace_id=tr.trace_id, split=tr.split, reward=tr.reward, pass_rate=tr.pass_rate,
                                 t=int(t), T=T, finished=tr.finished, n_gold=len(gold_ids),
                                 entropy=r["entropy"][b, pos].item(), logprob=r["logprob"][b, pos].item(), **ent,
                                 gold_in_prefix=grade(tok.decode(tr.ids[:t], skip_special_tokens=True), True, tr.answer) == 1,
                                 **{s: r[s][b, pos].cpu().numpy() for s in ("attn_entropy", "attn_prompt", "attn_recent", "attn_received")}))
                cue_seqs.append(tr.prompt_ids + tr.ids[:t] + cue_ids + gold_ids)
                greedy_seqs.append(tr.prompt_ids + tr.ids[:t] + cue_ids)
                golds.append(gold_ids)
    b_N, ent_N, cue_N = np.empty(len(rows)), np.empty(len(rows)), [None] * len(rows)
    for batch in batches([len(s) for s in cue_seqs], B.batch_tokens):
        ids_BL, mask_BL = padded([cue_seqs[k] for k in batch], device)
        n_B = torch.tensor([len(golds[k]) for k in batch], device=device)
        accept_BV = closing_masks(tok, [golds[k][-1] for k in batch], model.lm_head.out_features).to(device)
        lp_BP, ent_BP, h_BD = gold_scores(model, ids_BL, mask_BL, n_B, accept_BV)
        b_N[batch], ent_N[batch] = lp_BP.sum(1).cpu().numpy(), (ent_BP.sum(1) / n_B).cpu().numpy()
        for i, k in enumerate(batch):
            cue_N[k] = h_BD[i].to("cpu", torch.bfloat16)
    df = pd.DataFrame(rows).assign(b=b_N, ent_gold=ent_N, greedy_correct=-1)
    if B.greedy_tokens:
        for batch in batches([len(s) for s in greedy_seqs], B.batch_tokens):
            preds = greedy_answers(model, tok, [greedy_seqs[k] for k in batch], B.greedy_tokens, device)
            for k, pred in zip(batch, preds):
                df.loc[k, "greedy_correct"] = int(bool(pred) and _match(tok.decode(golds[k])[:-1], pred))
    tensors = {k: torch.stack(v) for k, v in h_win.items()} | {"h_cue": torch.stack(cue_N)}
    return df, tensors


def run(cfg):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    out, B = paths.run_dir(cfg), cfg.belief
    (out / "belief").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)  # shards share one dir and must share its config; a different config still refuses (never overwritten)
    traces = load_traces(cfg, B)
    tok, device, model = AutoTokenizer.from_pretrained(cfg.model.path), "cuda" if torch.cuda.is_available() else "cpu", None
    n_chunks = -(-len(traces) // B.chunk_traces)
    for c in range(n_chunks):
        f = out / "belief" / f"s{cfg.shard:03d}_c{c:03d}.parquet"
        if f.exists():
            continue
        model = model or load_model(cfg.model.path, attn_implementation="eager" if B.attention else "sdpa").to(device)
        t0 = time.time()
        df, tensors = chunk_rows(model, tok, traces.iloc[c * B.chunk_traces:(c + 1) * B.chunk_traces].reset_index(drop=True), B, device)
        df["states"], df["row"] = f"belief/{f.stem}.safetensors", range(len(df))
        tmp = f.with_name(f"{f.stem}.safetensors.tmp")
        save_file(tensors, tmp)
        tmp.rename(f.with_suffix(".safetensors"))
        write(df, f)
        print(f"[belief] shard {cfg.shard} chunk {c + 1}/{n_chunks}: {len(df)} anchors, {time.time() - t0:.0f}s", flush=True)
    (out / "belief" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="belief", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
