"""Monte Carlo state values at fixed token positions (branch ssl-diag, exploratory; the harder setting; registered in
STATE.md before it runs; the adviser's design: decoupled from stage A, states at stopping times, one cap everywhere).

Reads finished stage-A directories of shape_rl.rollout (A_DIR, comma-separated; rollout/s*.prompts.parquet: 8 tries per
problem at a cap >= CAP)
and samples continuations from states of selected tries.
Grading at CAP: a try is solved if graded correct with at most CAP tokens; a cut-off try (truncated, or longer than CAP)
counts as failed.
Selection, problems of the chosen hashed split, in a seeded order:
  mixed (0 < solved < 8 at CAP): up to 2 solved and 2 failed tries (in sample order), the first N_MIXED problems;
  all solved / all failed at CAP: the first 2 tries, the first N_ZERO problems of each (groups where GRPO has no signal).
States: t = D, 2D, ... while t <= min(LAST, T - 1), T = the try's response length (capped at CAP): every grid position the
try reaches, so the states are stopping times (placed without looking at the future).
Continuations: M from each state, max_tokens = CAP - t (the total response stays within CAP), temperature 1, graded as the
rollout pipeline grades (1 / 0 finished, -1 truncated); outcome codes, lengths and token ids kept.
Usage: python hard_mc.py A_DIR OUT --cap C --d D --last L --m M --n-mixed N --n-zero Z --split test --shard S --shards K
       (writes OUT/mc_{S}.parquet: one row per state; OUT/mc_{S}.traces.parquet: the selected tries; resumable)
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from shape_rl.rewards import grade, stop_ids
from shape_rl.rollout import Checkpoint, Engine, write

def main():  # vLLM may start its engine in a fresh process that re-imports this file
    ap = argparse.ArgumentParser()
    ap.add_argument("a_dir"), ap.add_argument("out")
    for k, t in (("cap", int), ("d", int), ("last", int), ("m", int), ("n_mixed", int), ("n_zero", int), ("shard", int), ("shards", int), ("seed", int)):
        ap.add_argument(f"--{k.replace('_', '-')}", type=t, default=0 if k in ("shard", "seed") else None)
    ap.add_argument("--split", default="test")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[mc{args.shard}]", *a, flush=True)

    df = pd.concat([pd.read_parquet(f) for a in args.a_dir.split(",") for f in sorted(glob.glob(f"{a}/rollout/s*.prompts.parquet"))]).drop_duplicates("prompt_id")
    df = df[df.split == args.split].sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    L = df.sample_ids.map(lambda s: np.array([len(x) for x in s]))
    y = [((np.asarray(r) == 1) & (l <= args.cap)).astype(int) for r, l in zip(df.sample_rewards, L)]
    k = np.array([v.sum() for v in y])
    pick = []  # (problem row, sample index, group kind)
    for kind, m, n in (("mixed", (k > 0) & (k < 8), args.n_mixed), ("all_solved", k == 8, args.n_zero), ("all_failed", k == 0, args.n_zero)):
        for i in np.flatnonzero(m)[:n]:
            g = (np.flatnonzero(y[i] == 1)[:2].tolist() + np.flatnonzero(y[i] == 0)[:2].tolist()) if kind == "mixed" else [0, 1]
            pick += [(i, j, kind) for j in g]
    pick = pick[args.shard::args.shards]
    tok = AutoTokenizer.from_pretrained(args.model)
    reqs, rows = [], []
    for i, j, kind in pick:
        p = df.iloc[i]
        r = [int(x) for x in p.sample_ids[j][: args.cap]]  # numpy ints do not serialize into vLLM requests
        T = len(r)
        for t in range(args.d, min(args.last, T - 1) + 1, args.d):
            reqs.append(([int(x) for x in p.prompt_ids] + r[:t], args.cap - t, r[:t]))
            rows.append({"prompt_id": p.prompt_id, "answer": p.answer, "group": kind, "trace_id": f"{p.prompt_id}-{j}", "sample_idx": j,
                         "prompt_len": len(p.prompt_ids), "trace_len": T, "reward": int(y[i][j]), "solved_of_8": int(k[i]), "t": t})
    log(f"{len(pick)} tries ({pd.Series([x[2] for x in pick]).value_counts().to_dict()}), {len(reqs)} states, {args.m} continuations each, "
        f"at most {sum(q[1] for q in reqs) * args.m / 1e6:.0f}M continuation tokens")
    write(pd.DataFrame({"trace_id": [f"{df.iloc[i].prompt_id}-{j}" for i, j, _ in pick], "group": [x[2] for x in pick],
                        "token_ids": [list(df.iloc[i].prompt_ids) + list(df.iloc[i].sample_ids[j][: args.cap]) for i, j, _ in pick],
                        "prompt_len": [len(df.iloc[i].prompt_ids) for i, j, _ in pick]}), OUT / f"mc_{args.shard}.traces.parquet")
    cfg = OmegaConf.create({"seed": args.seed, "model": {"path": args.model, "max_new_tokens": args.cap},
                            "rollout": {"gpu_memory_utilization": 0.85, "max_prompt_len": 1024, "prefix_caching": True, "max_num_seqs": 512}})
    ck = Checkpoint(OUT / f"mc_{args.shard}.ckpt")
    done = ck.setdefault("C", {})  # request index -> [(outcome code, length, token ids)] * M


    def on_done(q, outs):
        head, ans = reqs[q][2], rows[q]["answer"]
        done[q] = [(grade(tok.decode(head + c, skip_special_tokens=True), fin, ans), len(c), np.asarray(c, np.int32)) for c, fin in outs]


    Engine(cfg, stop_ids(tok, args.model)).run([q[0] for q in reqs], args.m, [q[1] for q in reqs], 1.0,
                                               [None if q in done else q for q in range(len(reqs))], on_done, ck.save)
    for q, row in enumerate(rows):
        row["v_out"], row["v_len"], row["v_ids"] = [c for c, _, _ in done[q]], [n for _, n, _ in done[q]], [x for _, _, x in done[q]]
    write(pd.DataFrame(rows), OUT / f"mc_{args.shard}.parquet")
    ck.f.unlink()
    log(f"done: {len(rows)} states; continuation tokens {sum(sum(r['v_len']) for r in rows) / 1e6:.1f}M")


if __name__ == "__main__":
    main()
