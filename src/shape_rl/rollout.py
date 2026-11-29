"""Sample continuations from response prefixes cut before and after candidate tokens, then save their grades in shards.
A try is one sampled response. The prompt shard stores its token IDs in sample_ids and its last-box grade in
sample_rewards. Finished tries score 1 for correct or 0 for wrong or missing. Truncation gives -1, an unknown
outcome. Branch only on prompts with both a success and a failure among finished tries.

At response token t, the prefix s_t contains the prompt and response tokens strictly before t. The token itself
has absolute index pos = prompt_len + t. actions[0] is the sampled token. The remaining entries are its highest-ranked
allowed replacements. Drop a branch point if too few replacements remain.
Each branch row holds v_out, the M grades from continuing s_t, and q_out, M grades per action concatenated in
action order after forcing that token. Their success rates among finished draws estimate V(s_t) and Q(s_t, a).
reward grades the original try. gen_tokens counts newly generated suffix tokens across all draws for the row.
Join trace_id to the companion traces table for the full prompt and response IDs and their prompt_len boundary.

T response tokens, M continuations per prefix, A candidate tokens, K top log probabilities per position.
Usage: python -m shape_rl.rollout ablation=NAME [Hydra overrides]"""
import itertools
import os
import pickle
import time
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from hydra.utils import instantiate
from omegaconf import OmegaConf

from shape_rl import paths
from shape_rl.data import chat_prompt_ids, prompt_id, split_of
from shape_rl.rewards import grade, stop_ids


def topk_entropy(logprobs_K: np.ndarray) -> float:
    """Bound entropy from below by treating all tokens outside the top K as a single outcome."""
    p_K = np.exp(logprobs_K)
    rest = max(1.0 - p_K.sum(), 0.0)
    return float(-np.where(p_K > 0, p_K * logprobs_K, 0.0).sum() - (rest * np.log(rest) if rest > 0 else 0.0))


def branch_points(H_T: np.ndarray, rng, n_entropy: int, n_random: int, q: float):
    """Return sorted samples from high-entropy positions and then from the remaining interior positions.
    The first sample uses the q quantile as its lower cutoff. Both exclude the first and last response tokens."""
    cand = np.arange(1, len(H_T) - 1)
    if len(cand) == 0:
        return np.array([], int), np.array([], int)
    hi = cand[H_T[cand] >= np.quantile(H_T[cand], q)]
    ent = np.sort(rng.choice(hi, min(n_entropy, len(hi)), replace=False))
    rest = np.setdiff1d(cand, ent)
    rnd = np.sort(rng.choice(rest, min(n_random, len(rest)), replace=False))
    return ent, rnd


def alternatives(top: dict, a_t: int, excluded, k: int) -> list[int]:
    """Return up to k allowed replacements in rank order, excluding the sampled token."""
    ranked = sorted(top.items(), key=lambda kv: kv[1][1])
    return [tid for tid, _ in ranked if tid != a_t and tid not in excluded][:k]


def select_traces(rewards, max_correct: int, max_incorrect: int) -> list[int]:
    """Return indices of finished samples, with correct responses first and incorrect responses second.
    Preserve sample order within each group."""
    c = [i for i, r in enumerate(rewards) if r == 1][:max_correct]
    w = [i for i, r in enumerate(rewards) if r == 0][:max_incorrect]
    return c + w


class Engine:
    """Generate continuations from token IDs with temperature sampling and retrieve next-token log probabilities by
    position."""

    def __init__(self, cfg, stops, pretrained=None):
        from vllm import LLM

        R, self.stops, self.ids = cfg.rollout, sorted(stops), itertools.count()
        self.llm = LLM(
            model=str(pretrained or cfg.model.path), dtype="bfloat16", seed=cfg.seed,
            generation_config="vllm",
            gpu_memory_utilization=R.gpu_memory_utilization,
            max_model_len=R.max_prompt_len + cfg.model.max_new_tokens + 1,
            enable_prefix_caching=R.prefix_caching, max_num_seqs=R.max_num_seqs,
            limit_mm_per_prompt={"image": 0, "video": 0}
        )

    def run(self, prompts, n, max_tokens, temperature, keys, on_done, save, every=60.0, seeds=None):
        """Skip prompts with a missing key. For each completed request, pass its key and (token IDs, stopped) pairs
        to on_done."""
        from vllm import SamplingParams, TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        eng, rid = self.llm.llm_engine, {}
        for k, p, m in zip(keys, prompts, max_tokens):
            if k is not None:
                r = f"r{next(self.ids)}"
                rid[r] = k
                eng.add_request(r, TokensPrompt(prompt_token_ids=p), SamplingParams(
                    n=n, seed=seeds[k] if seeds is not None else None, temperature=temperature, top_p=1.0,
                    max_tokens=m, stop_token_ids=self.stops, detokenize=False,
                    output_kind=RequestOutputKind.FINAL_ONLY))
        last = time.time()
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    on_done(
                        rid.pop(out.request_id),
                        [(list(o.token_ids), o.finish_reason == "stop") for o in out.outputs]
                    )
            if time.time() - last > every:
                save()
                last = time.time()
        save()

    def topk(self, seqs, k):
        """Return one entry per input position, mapping token ID to (natural log probability, rank).
        The first position can lack scores. The observed token can appear even when its rank exceeds k."""
        from vllm import SamplingParams, TokensPrompt

        outs = self.llm.generate(
            [TokensPrompt(prompt_token_ids=s) for s in seqs],
            SamplingParams(max_tokens=1, prompt_logprobs=k, detokenize=False),
            use_tqdm=False
        )
        return [
            [None if d is None else {t: (lp.logprob, lp.rank) for t, lp in d.items()} for d in out.prompt_logprobs]
            for out in outs
        ]


class Checkpoint(dict):
    """Save and restore partial sampling results atomically for one prompt shard or branch chunk."""

    def __init__(self, f: Path):
        super().__init__(pickle.loads(f.read_bytes()) if f.exists() else {})
        self.f = f

    def save(self):
        tmp = self.f.with_name(f"{self.f.name}.{os.getpid()}.tmp")
        tmp.write_bytes(pickle.dumps(dict(self)))
        tmp.rename(self.f)


def load_prompts(cfg) -> pd.DataFrame:
    """Shuffle distinct prompts by seed, take the requested slice, and assign a split by prompt identity."""
    rows = [
        {"prompt_id": prompt_id(x["prompt"]), "source": name, "suite": x["suite"],
         "messages": x["prompt"], "answer": x["answer"]}
        for name, c in cfg.data.train.items() for x in instantiate(c)
    ]
    R = cfg.rollout
    df = (
        pd.DataFrame(rows)
        .drop_duplicates("prompt_id")
        .sample(frac=1.0, random_state=cfg.seed)
        .iloc[R.offset: R.offset + R.num_prompts]
    )
    df["split"] = [split_of(p, cfg.rollout.split) for p in df.prompt_id]
    return df.reset_index(drop=True)


def write(df: pd.DataFrame, f: Path):
    tmp = f.with_suffix(".tmp")
    df.to_parquet(tmp)
    tmp.rename(f)


def special_ids(tok) -> set:
    """Exclude both special tokens and added vocabulary entries from replacement candidates."""
    return set(tok.all_special_ids) | set(tok.added_tokens_decoder)


def sample_prompts(eng, tok, df, cfg, ck: Checkpoint) -> pd.DataFrame:
    """Save sampled response IDs and grades for each prompt. Compute its pass rate over finished responses only."""
    R, cap = cfg.rollout, cfg.model.max_new_tokens
    ids = [chat_prompt_ids(tok, m, cfg.model.chat_template_kwargs) for m in df.messages]
    df = df.assign(prompt_ids=ids)[[len(i) <= R.max_prompt_len for i in ids]].reset_index(drop=True)
    done = ck.setdefault("A", {})
    eng.run(
        list(df.prompt_ids), R.samples, [cap] * len(df), R.temperature,
        [None if p in done else p for p in df.prompt_id],
        done.__setitem__, ck.save
    )
    outs = [done[p] for p in df.prompt_id]
    df["sample_ids"] = [[o[0] for o in out] for out in outs]
    df["sample_rewards"] = [
        [grade(tok.decode(i, skip_special_tokens=True), fin, a) for i, fin in out]
        for out, a in zip(outs, df.answer)
    ]
    df["pass_rate"] = [
        np.mean([r for r in rs if r >= 0]) if any(r >= 0 for r in rs) else np.nan
        for rs in df.sample_rewards
    ]
    return df.drop(columns=["messages"])


def branch_requests(traces, tops, cfg, excluded):
    """Return branch rows and their continuation requests. For each row, first sample before the token to measure V,
    then after each candidate to measure Q, starting with the sampled token. Each request carries the full input
    IDs, the remaining response-token budget and the response prefix to prepend when grading the new suffix."""
    R, cap = cfg.rollout, cfg.model.max_new_tokens
    rows, reqs = [], []
    for (p, k, r), top in zip(traces, tops):
        P = len(p.prompt_ids)
        top_T = top[P:P + len(r)]  # At response position t the scores predict token r[t].
        H_T = np.array([
            topk_entropy(np.array([lp for lp, rank in d.values() if rank <= R.top_logprobs]))
            for d in top_T
        ])
        rng = np.random.default_rng([cfg.seed, int(p.prompt_id, 16) % 2**32, k])
        for kind, ts in zip(
            ("entropy", "random"),
            branch_points(H_T, rng, R.n_entropy, R.n_random, R.entropy_quantile)
        ):
            for t in map(int, ts):  # The engine requires native integer indices.
                acts = [r[t]] + alternatives(top_T[t], r[t], excluded, R.n_alt)
                if len(acts) < 1 + R.n_alt:
                    continue
                base = p.prompt_ids.tolist() + r[:t]
                reqs += [(base, cap - t, r[:t])] + [(base + [a], cap - t - 1, r[:t] + [a]) for a in acts]
                rows.append({
                    "prompt_id": p.prompt_id, "source": p.source, "suite": p.suite,
                    "split": p.split, "answer": p.answer,
                    "pass_rate": p.pass_rate, "trace_id": f"{p.prompt_id}-{k}", "sample_idx": k, "prompt_len": P,
                    "trace_len": len(r), "reward": p.sample_rewards[k], "t": t, "pos": P + t, "kind": kind,
                    "entropy": H_T[t], "entropy_prev": H_T[t - 1], "logprob_prev": top_T[t - 1][r[t - 1]][0],
                    "actions": acts, "action_logprobs": [top_T[t][a][0] for a in acts]
                })
    return rows, reqs


def branch_chunk(eng, tok, chunk: pd.DataFrame, cfg, excluded, ck: Checkpoint):
    """Return a table of measured branch outcomes and a table of full token sequences for the sampled responses.
    Reuse saved next-token probabilities to reconstruct identical requests after interruption."""
    R = cfg.rollout
    traces = [(p, k, p.sample_ids[k].tolist()) for p in chunk.itertuples()
              for k in select_traces(p.sample_rewards, R.max_correct, R.max_incorrect)]
    if "tops" not in ck:
        ck["tops"] = eng.topk([p.prompt_ids.tolist() + r for p, _, r in traces], R.top_logprobs)
        ck.save()
    rows, reqs = branch_requests(traces, ck["tops"], cfg, excluded)
    per_row = 2 + R.n_alt
    done = ck.setdefault("C", {})

    def on_done(q, outs):
        head, ans = reqs[q][2], rows[q // per_row]["answer"]
        done[q] = [(grade(tok.decode(head + c, skip_special_tokens=True), fin, ans), len(c)) for c, fin in outs]

    eng.run(
        [q[0] for q in reqs], R.M, [q[1] for q in reqs], R.temperature,
        [None if q in done else q for q in range(len(reqs))],
        on_done, ck.save
    )
    for i, row in enumerate(rows):
        res = [done[i * per_row + j] for j in range(per_row)]
        row["v_out"], row["q_out"] = [c for c, _ in res[0]], [c for x in res[1:] for c, _ in x]
        row["gen_tokens"] = sum(n for x in res for _, n in x)
    return pd.DataFrame(rows), pd.DataFrame({"trace_id": [f"{p.prompt_id}-{k}" for p, k, _ in traces],
                                             "token_ids": [p.prompt_ids.tolist() + r for p, _, r in traces],
                                             "prompt_len": [len(p.prompt_ids) for p, _, _ in traces]})


def check_config(out: Path, cfg):
    """Require all shards and restarts writing to one output directory to use the same settings except for shard
    index."""
    c = OmegaConf.to_container(cfg, resolve=True)
    c.pop("shard")
    f = out / "config.yaml"
    if f.exists():
        if OmegaConf.to_container(OmegaConf.load(f)) != c:
            raise FileExistsError(f"{out} holds a different config; pick a new ablation name.")
    else:
        OmegaConf.save(c, f)


def run(cfg, engine=None):
    paths.guard(cfg)
    from transformers import AutoTokenizer

    out = paths.run_dir(cfg)
    (out / "rollout").mkdir(parents=True, exist_ok=True)
    check_config(out, cfg)
    tok, R = AutoTokenizer.from_pretrained(cfg.model.path), cfg.rollout
    stops, eng = stop_ids(tok, cfg.model.path), engine
    pf = out / "rollout" / f"s{cfg.shard:03d}.prompts.parquet"
    if not pf.exists():
        eng = eng or Engine(cfg, stops)
        t0, ck = time.time(), Checkpoint(pf.with_suffix(".ckpt"))
        write(sample_prompts(eng, tok, load_prompts(cfg).iloc[cfg.shard::cfg.num_shards], cfg, ck), pf)
        ck.f.unlink()
        print(f"[rollout] shard {cfg.shard}: stage A {time.time() - t0:.0f}s", flush=True)
    if not R.branch:
        (out / "rollout" / f"s{cfg.shard:03d}.done").touch()
        return
    prompts = pd.read_parquet(pf)
    kept = prompts[(prompts.pass_rate > 0) & (prompts.pass_rate < 1)].reset_index(drop=True)
    n_chunks = -(-len(kept) // R.chunk_prompts)
    for c in range(n_chunks):
        f = out / "rollout" / f"s{cfg.shard:03d}_c{c:03d}.parquet"
        if f.exists():
            continue
        eng = eng or Engine(cfg, stops)
        t0, ck = time.time(), Checkpoint(f.with_suffix(".ckpt"))
        rows, traces = branch_chunk(
            eng, tok, kept.iloc[c * R.chunk_prompts:(c + 1) * R.chunk_prompts],
            cfg, stops | special_ids(tok), ck
        )
        write(traces, f.with_suffix(".traces.parquet"))
        write(rows, f)
        ck.f.unlink()
        dt = time.time() - t0
        print(f"[rollout] shard {cfg.shard} chunk {c + 1}/{n_chunks}: {len(rows)} branch points, {rows.gen_tokens.sum()} tokens, "
              f"{dt:.0f}s, {rows.gen_tokens.sum() / dt:.0f} tok/s", flush=True)
    (out / "rollout" / f"s{cfg.shard:03d}.done").touch()


@hydra.main(config_path="../../configs", config_name="rollout", version_base=None)
def main(cfg):
    run(cfg)


if __name__ == "__main__":
    main()
