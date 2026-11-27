"""Counterfactual token attribution (spr). Per selected trace: P prompt tokens, response r_0..r_{T-1} cut before its final
\\boxed (the trace minus its stated answer). Remove a set S of response positions (the tokens are deleted: the sequence gets
shorter), append a cue that ends in \boxed{ (cue: null = the trace's own text from r_T up to its final \boxed{), and probe:
  teacher-forced (always):      b(S)  = sum log p(gold + "}" | prompt + r without S + cue)    (belief.gold_scores)
                                ent_gold(S) = mean entropy of pi at the gold tokens
  generative (generate.n > 0):  p_correct(S) = mean grade of generate.n answers sampled after the cue (vLLM, same GPU)
S = union of windows of consecutive units (attr.units: token blocks, lines, paragraphs, or ScoreUnits: chunks split at / single
tokens of high entropy or attention from an earlier run), stored as token spans
[start, start + size). One row per (trace, S); the reference S = {} has no windows.
Token attribution (offline): phi_t = mean of b({}) - b(S) over the sets S that hold t (loo), or a regression of b(S) on the
membership of S (shapley). Trace and anchor indexing as in belief.py (trace_id joins the two).
Shapes: B batch, L padded length, P scored tokens, T response length after the cut.
"""
import bisect
import glob
import re
import time
import zlib
from functools import partial

import hydra
import numpy as np
import pandas as pd
import torch
from hydra.utils import instantiate
from safetensors.numpy import load_file

from shape_rl import paths
from shape_rl.belief import batches, closing_masks, gold_scores, load_traces, padded, split_cue, vocab_texts
from shape_rl.hidden import load_model
from shape_rl.rewards import grade, stop_ids
from shape_rl.rollout import Engine, check_config, write


def token_units(tok, r_T, size: int, trace_id=None) -> list[tuple[int, int]]:
    """Blocks of `size` tokens. -> units [(start, n_tokens)]"""
    return [(s, min(size, len(r_T) - s)) for s in range(0, len(r_T), size)]


def text_units(tok, r_T, sep: str, trace_id=None) -> list[tuple[int, int]]:
    """Spans that end with the token that completes each `sep` ("\\n" = lines, "\\n\\n" = paragraphs). -> [(start, n_tokens)]"""
    pieces = [vocab_texts(tok)[t] for t in r_T]
    ends_C = np.cumsum([len(p) for p in pieces])
    cuts = sorted({0, len(r_T)} | {int(np.searchsorted(ends_C, m.end())) + 1 for m in re.finditer(re.escape(sep), "".join(pieces))})
    return [(a, b - a) for a, b in zip(cuts, cuts[1:]) if b > a]


class ScoreUnits:
    """Units from a per-token score of an earlier run of the same traces: score = "entropy" (entropy run: entropy of pi before
    r_t) or "attention" (entropy run with heads=true: distance-normalized received attention, mean over heads and layers).
    threshold = the q-quantile over all response tokens of that run. mode = "chunks": split before every token at or above it;
    "tokens": each such token is a unit of its own (no other token is removed); "random": as many random tokens per trace
    (seeded by trace_id), the control for "tokens". Windows over "tokens"/"random" units must be 1 unit (attr.sets.sizes=[1])."""

    def __init__(self, root: str, data: str, score: str, mode: str, q: float):
        d, self.mode, self.s = f"{root}/{data}", mode, {}
        for f in sorted(glob.glob(f"{d}/entropy/s*_c*.parquet")):
            df = pd.read_parquet(f, columns=["trace_id", "entropy"] + (["P", "T", "offset"] if score == "attention" else []))
            if score == "entropy":
                self.s |= dict(zip(df.trace_id, df.entropy))
            else:
                a = load_file(f.replace("/entropy/", "/heads/").replace(".parquet", ".safetensors"))["dist"].astype(np.float32).mean((1, 2))
                self.s |= {r.trace_id: a[r.offset + r.P:r.offset + r.P + r.T] for r in df.itertuples()}
        self.thr = float(np.quantile(np.concatenate(list(self.s.values())), q))

    def __call__(self, tok, r_T, trace_id) -> list[tuple[int, int]]:
        hi = np.flatnonzero(np.asarray(self.s[trace_id])[:len(r_T)] >= self.thr)
        if self.mode == "chunks":
            cuts = sorted({0, len(r_T)} | set(hi.tolist()))
            return [(a, b - a) for a, b in zip(cuts, cuts[1:])]
        if self.mode == "random":
            hi = np.sort(np.random.default_rng(zlib.crc32(trace_id.encode())).choice(len(r_T), len(hi), replace=False))
        return [(int(i), 1) for i in hi]


def span(units, i: int, k: int) -> tuple[int, int]:
    """Token span of units i..i+k-1."""
    return units[i][0], sum(n for _, n in units[i:i + k])


def loo_sets(units, rng, sizes, step: int) -> list[tuple[list[int], list[int]]]:
    """Sliding windows of k consecutive units: every start (stride `step`) of every k in `sizes` that fits. -> [(starts, sizes)]"""
    return [([s], [w]) for k in sizes for i in range(0, len(units) - k + 1, step) for s, w in [span(units, i, k)]]


def shapley_sets(units, rng, sizes, max_windows: int, n_sets: int) -> list[tuple[list[int], list[int]]]:
    """n_sets unions of 1..max_windows windows (uniform count; k units, k from `sizes`; start uniform over the fitting range)."""
    if not units:
        return []
    out = []
    for _ in range(n_sets):
        k_K = rng.choice(np.array(sizes), rng.integers(1, max_windows + 1))
        i_K = rng.integers(0, np.maximum(len(units) - k_K, 0) + 1)
        sw = [span(units, i, k) for i, k in zip(i_K.tolist(), k_K.tolist())]
        out.append(([s for s, _ in sw], [w for _, w in sw]))
    return out


def prefix_sets(units, rng, n_chunks: int) -> list[tuple[list[int], list[int]]]:
    """Truncations for chunk advantages: n_chunks random chunk indices i; for each i and i - 1, keep the response up to the end
    of that chunk (b = -1: no response) and remove the rest. credit(i) = P(correct | through chunk i) - P(correct | through i - 1);
    the full response (b = last chunk) is the reference row. -> [(starts, sizes)]"""
    T, ends = sum(n for _, n in units), np.cumsum([n for _, n in units])
    idx = rng.choice(len(units), min(n_chunks, len(units)), replace=False)
    keep = sorted({b for i in idx.tolist() for b in (i, i - 1)})
    return [([int(e)], [int(T - e)]) for e in (0 if b < 0 else ends[b] for b in keep) if T - e > 0]


def kept(T: int, starts, sizes) -> np.ndarray:
    keep_T = np.ones(T, bool)
    for s, w in zip(starts, sizes):
        keep_T[s:s + w] = False
    return keep_T


def cut_before_box(tok, ids: list[int]) -> list[int]:
    """Response ids before the token that holds the backslash of the last \\boxed."""
    i = tok.decode(ids).rfind("\\boxed")
    return ids[:bisect.bisect(range(len(ids) + 1), i, key=lambda k: len(tok.decode(ids[:k]))) - 1]


def box_prefix(tok, ids: list[int], n: int) -> str:
    """The trace's own text from response token n (cut_before_box) up to and including its final \\boxed{."""
    text = tok.decode(ids)
    return text[len(tok.decode(ids[:n])):text.rfind("\\boxed") + len("\\boxed{")]


def trace_cut(tok, tr, cue) -> tuple[np.ndarray, str]:
    """Response ids cut before the final \\boxed, and the cue (None = the trace's own text up to that \\boxed{)."""
    r_T = np.array(cut_before_box(tok, tr.ids), dtype=np.int64)
    return r_T, cue if cue is not None else box_prefix(tok, tr.ids, len(r_T))


def logprob_scores(model, tok, prefixes, cues, golds, batch_tokens, device) -> dict:
    """Teacher-forced gold + "}" after prefix + cue (the close scored by belief.closing_masks) -> {b, ent_gold} per row."""
    split = {(c, g): split_cue(tok, c, g) for c, g in set(zip(cues, golds))}
    seqs = [p + split[c, g][0] + split[c, g][1] for p, c, g in zip(prefixes, cues, golds)]
    n_gold = [len(split[c, g][1]) for c, g in zip(cues, golds)]
    b_N, ent_N = np.empty(len(seqs)), np.empty(len(seqs))
    for batch in batches([len(s) for s in seqs], batch_tokens):
        ids_BL, mask_BL = padded([seqs[k] for k in batch], device)
        n_B = torch.tensor([n_gold[k] for k in batch], device=device)
        accept_BV = closing_masks(tok, [seqs[k][-1] for k in batch], model.lm_head.out_features).to(device)
        lp_BP, ent_BP, _ = gold_scores(model, ids_BL, mask_BL, n_B, accept_BV)
        b_N[batch], ent_N[batch] = lp_BP.sum(1).cpu().numpy(), (ent_BP.sum(1) / n_B).cpu().numpy()
    return {"b": b_N, "ent_gold": ent_N}


def generate_scores(eng, tok, prefixes, cues, golds, G) -> dict:
    """G.n answers sampled after prefix + cue (the cue opens \\boxed{), each graded as cue + answer -> {p_correct} per row."""
    cue_ids, acc = {c: tok(c, add_special_tokens=False).input_ids for c in set(cues)}, {}

    def done(k, outs):
        acc[k] = np.mean([grade(cues[k] + tok.decode(o, skip_special_tokens=True), True, golds[k]) for o, _ in outs])

    eng.run([p + cue_ids[c] for p, c in zip(prefixes, cues)], G.n, [G.max_tokens] * len(prefixes), G.temperature,
            list(range(len(prefixes))), done, lambda: None)
    return {"p_correct": np.array([acc[k] for k in range(len(prefixes))])}


def chunk_rows(scores, tok, traces: pd.DataFrame, A, make_sets, seed) -> pd.DataFrame:
    """-> one row per (trace, removal set): starts, sizes + the columns of each probe in scores."""
    rows, prefixes, cues = [], [], []
    for tr in traces.itertuples():
        r_T, cue = trace_cut(tok, tr, A.cue)
        rng = np.random.default_rng([seed, zlib.crc32(tr.trace_id.encode())])
        for starts, sizes in [([], [])] + make_sets(r_T, rng, tr.trace_id):
            rows.append(dict(prompt_id=tr.prompt_id, trace_id=tr.trace_id, split=tr.split, pass_rate=tr.pass_rate, T=len(r_T),
                             starts=starts, sizes=sizes, answer=tr.answer))
            prefixes.append(tr.prompt_ids + r_T[kept(len(r_T), starts, sizes)].tolist())
            cues.append(cue)
    df = pd.DataFrame(rows)
    for score in scores:
        df = df.assign(**score(tok, prefixes, cues, list(df.answer)))
    return df


def run(cfg, engine=None):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    A = cfg.attr
    out = paths.run_dir(cfg) / A.variant if A.variant else paths.run_dir(cfg)  # variants of one logged ablation (a sweep)
    (out / "attr").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)  # shards share one dir and its config (as belief.py)
    traces, sets, units = load_traces(cfg, A), instantiate(A.sets), instantiate(A.units)
    tok, device, scores = AutoTokenizer.from_pretrained(cfg.model.path), "cuda" if torch.cuda.is_available() else "cpu", None
    n_chunks = -(-len(traces) // A.chunk_traces)
    for c in range(n_chunks):
        f = out / "attr" / f"s{cfg.shard:03d}_c{c:03d}.parquet"
        if f.exists():
            continue
        if scores is None:  # vLLM first: it reserves rollout.gpu_memory_utilization of the GPU, the HF model takes the rest
            scores = [partial(generate_scores, engine or Engine(cfg, stop_ids(tok, cfg.model.path)), G=A.generate)] if A.generate.n else []
            scores.insert(0, partial(logprob_scores, load_model(cfg.model.path).to(device), batch_tokens=A.batch_tokens, device=device))
        t0 = time.time()
        df = chunk_rows(scores, tok, traces.iloc[c * A.chunk_traces:(c + 1) * A.chunk_traces], A,
                        lambda r_T, rng, tid: sets(units(tok, r_T, trace_id=tid), rng), cfg.seed)
        write(df, f)
        print(f"[attr] shard {cfg.shard} chunk {c + 1}/{n_chunks}: {len(df)} sets, {time.time() - t0:.0f}s", flush=True)
    (out / "attr" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="attr", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
