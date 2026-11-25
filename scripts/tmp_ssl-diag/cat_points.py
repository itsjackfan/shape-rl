"""Graded continuations for the competition value test (plan agreed with Kaden on 2026-11-15; branch ssl-diag; after
hard_mc.py). Problems: the cleaned competition problems of the pool's held-out split (anscat_common.pool, split
'test'), with mixed outcomes under the first-answer rule (0 < right < 8 of the 8 stored tries), in a seeded order.
Tries per problem: up to 2 right and 2 wrong (sample order; --pick balanced) or 4 of the 8 at random (--pick random4). States: response positions t = D, 2D, ... <= T1 - 1, where
T1 = the tokens before the try's first answer (so every state precedes the answer, and the grid does not look at the
future beyond that). From each state, M continuations at temperature 1 (pure sampling, as the stored tries), up to
CAP - t new tokens (the whole response stays within the 16,384-token cap); each continuation is graded by the
first-answer rule on prefix + continuation (anscat_common.first_answer_text; no answer = 0), and its token ids, its
first answer and its finish reason are kept. The value of a state = the share of its continuations that are right.
Usage: python cat_points.py POOL_DIR OUT --d D --m M --n-problems N --shard S --shards K [--seed 0] [--dry]
  (POOL_DIR holds pool.parquet from cat_cache.py; writes OUT/points_{S}.parquet, one row per state, and
  OUT/tries_{S}.parquet, the selected tries; resumable)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from anscat_common import CAP, MODEL, correct, first_answer, first_answer_text, load_tries
from shape_rl.rewards import stop_ids
from shape_rl.rollout import Checkpoint, Engine, write


def main():  # vLLM may start its engine in a fresh process that re-imports this file
    ap = argparse.ArgumentParser()
    ap.add_argument("pool_dir"), ap.add_argument("out")
    for k, d in (("d", 512), ("m", 8), ("n_problems", 1000), ("shard", 0), ("shards", 1), ("seed", 0)):
        ap.add_argument(f"--{k.replace('_', '-')}", type=int, default=d)
    ap.add_argument("--dry", action="store_true", help="stop after the selection and the token count (no GPU)")
    ap.add_argument("--pick", default="balanced", choices=["balanced", "random4"],
                    help="tries per problem: up to 2 right + 2 wrong (balanced), or 4 of the 8 at random (random4; Kaden, 2026-11-16)")
    args = ap.parse_args()
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    log = lambda *a: print(f"[pts{args.shard}]", *a, flush=True)
    if (OUT / f"points_{args.shard}.parquet").exists():  # finished: a requeue must not sample again (Opus review)
        log("already done")
        return
    tok = AutoTokenizer.from_pretrained(MODEL)

    P = pd.read_parquet(Path(args.pool_dir) / "pool.parquet")
    P = P[(P.out == "") & (P.source == "dapo") & (P.split == "test")].sort_values("prompt_id").sample(frac=1.0, random_state=args.seed)
    tf = OUT / f"tries_{args.shard}.parquet"
    if tf.exists():
        sel = pd.read_parquet(tf)
    else:
        tries = load_tries(P.prompt_id, {"dapo"})
        rows, n_mixed = [], 0
        for pid in P.prompt_id:  # every shard walks the same seeded order and keeps its own problems
            if pid not in tries or n_mixed >= args.n_problems:
                continue
            gold, pids, resp, full = tries[pid]
            fa = [first_answer(tok, x.tolist()) for x in resp]
            y = [correct(gold, f[2]) for f in fa]
            k = sum(y)
            if not 0 < k < 8:
                continue
            n_mixed += 1
            if (n_mixed - 1) % args.shards != args.shard:
                continue
            if args.pick == "random4":  # the model's own mix of outcomes; a fixed draw per problem
                pick = sorted(np.random.default_rng([args.seed, int(pid, 16) % (2 ** 32)]).choice(8, 4, replace=False).tolist())
            else:
                pick = [g for g in range(8) if y[g]][:2] + [g for g in range(8) if not y[g]][:2]
            for g in pick:
                rows.append(dict(prompt_id=pid, g=g, trace_id=f"{pid}-{g}", answer=str(gold), right_of_8=int(k), y1=bool(y[g]),
                                 T1=int(fa[g][0]), ans=fa[g][2] or "", prompt_ids=pids.tolist(), resp=resp[g][: fa[g][0]].tolist()))
        sel = pd.DataFrame(rows)
        write(sel, tf)
        log(f"{n_mixed} mixed problems in the walk; this shard: {sel.prompt_id.nunique()} problems, {len(sel)} tries")
    reqs, rows = [], []
    for r in sel.itertuples():
        for t in range(args.d, int(r.T1), args.d):  # t <= T1 - 1
            reqs.append(([int(x) for x in r.prompt_ids] + [int(x) for x in r.resp[:t]], CAP - t, [int(x) for x in r.resp[:t]]))
            rows.append(dict(prompt_id=r.prompt_id, trace_id=r.trace_id, g=r.g, answer=r.answer, right_of_8=r.right_of_8, y1=r.y1,
                             T1=r.T1, t=t, prompt_len=len(r.prompt_ids)))
    log(f"{len(reqs)} states, {args.m} continuations each; at most {sum(q[1] for q in reqs) * args.m / 1e6:.0f}M new tokens; "
        f"the stored tries' remaining tokens to their first answer, times M: {sum(x['T1'] - x['t'] for x in rows) * args.m / 1e6:.0f}M")
    if args.dry:
        return
    cfg = OmegaConf.create({"seed": args.seed + 1000 * args.shard, "model": {"path": MODEL, "max_new_tokens": CAP},
                            "rollout": {"gpu_memory_utilization": 0.85, "max_prompt_len": 1024, "prefix_caching": True, "max_num_seqs": 256}})
    ck = Checkpoint(OUT / f"points_{args.shard}.ckpt")
    done = ck.setdefault("C", {})  # state index -> [(grade, length, first answer, finished, token ids)] * M

    def on_done(q, outs):
        head, gold = reqs[q][2], rows[q]["answer"]
        res = []
        for c, fin in outs:
            b = first_answer_text(tok.decode(head + list(c), skip_special_tokens=True))
            res.append((int(correct(gold, b[1] if b else None)), len(c), b[1] if b else "", bool(fin), np.asarray(c, np.int32)))
        done[q] = res

    Engine(cfg, stop_ids(tok, MODEL)).run([q[0] for q in reqs], args.m, [q[1] for q in reqs], 1.0,
                                          [None if q in done else q for q in range(len(reqs))], on_done, ck.save, every=300.0)
    for q, row in enumerate(rows):
        row["v_out"], row["v_len"], row["v_ans"], row["v_fin"], row["v_ids"] = [list(z) for z in zip(*done[q])]
        row["value"] = float(np.mean(row["v_out"]))
    write(pd.DataFrame(rows), OUT / f"points_{args.shard}.parquet")
    ck.f.unlink()
    log(f"done: {len(rows)} states; new tokens {sum(sum(r['v_len']) for r in rows) / 1e6:.1f}M; mean value {np.mean([r['value'] for r in rows]):.3f}")


if __name__ == "__main__":
    main()
