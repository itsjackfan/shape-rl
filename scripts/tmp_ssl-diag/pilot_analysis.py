"""Readings of the harder-setting pilot (branch ssl-diag, exploratory, CPU; registered in STATE.md 2026-11-11 before the
pilot ran). Reads the stage-A outputs of rollout.py (OUT/<ablation>/rollout/s*.prompts.parquet: 8 tries per problem at a
32,768-token cap, graded 1 / 0, -1 = truncated) for each pilot ablation given.
Per set: prompts dropped by the 1,024-token prompt limit (of the 320 drawn); at caps 8,192 / 16,384 / 32,768 (a try counts
as solved at cap c if graded correct with at most c tokens, its stop token included, as by_solve_rate rescores): the share
of tries cut off, the share of mixed problems (0 < solved < 8), all-solved and all-failed shares; the solve rate by gold
type (integer against other); length quantiles of the finished tries; generation throughput (stage-A tokens over the
shards' stage-A seconds, from their logs).
Choice rule (registered): per set, its cap = the smallest cap with cut-off share <= 5%; choose the set with the larger
mixed share at its cap; within 5 points, the one with the smaller cap; a set whose non-integer golds are solved at less
than half the rate of its integer golds is restricted to integer golds and its numbers recomputed.
Usage: python pilot_analysis.py OUT ABLATION [ABLATION ...]   (writes OUT/pilot_analysis.json)
"""
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUT, ABLS = Path(sys.argv[1]), sys.argv[2:]
CAPS, DRAWN = (8192, 16384, 32768), 320
is_int = lambda a: bool(re.fullmatch(r"-?\d+", str(a).strip()))


def readings(df):
    L = np.stack([[len(x) for x in ids] for ids in df.sample_ids])  # [P, 8] generated tokens
    R = np.stack(df.sample_rewards.map(np.asarray))  # 1 / 0 / -1
    out = {"problems": int(len(df)), "tries": int(L.size)}
    for c in CAPS:
        y = (R == 1) & (L <= c)
        k = y.sum(1)
        out[f"cap{c}"] = {"cut_off": float(((R == -1) | (L > c)).mean()), "mixed": float(((k > 0) & (k < 8)).mean()),
                          "all_solved": float((k == 8).mean()), "all_failed": float((k == 0).mean()), "solve_rate": float(y.mean())}
    fin = R != -1
    out["finished_length_quantiles"] = {q: float(np.percentile(L[fin], q)) for q in (50, 90, 99)} if fin.any() else {}
    gi = df.answer.map(is_int).values
    out["gold_integer_share"] = float(gi.mean())
    for name, m in (("integer", gi), ("other", ~gi)):
        out[f"solve_rate_{name}_gold_at_32768"] = float((R[m] == 1).mean()) if m.any() else float("nan")
    return out


res = {}
for a in ABLS:
    d = OUT / a
    df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{d}/rollout/s*.prompts.parquet"))]).reset_index(drop=True)
    r = {"prompts_dropped_by_limit": DRAWN - len(df)} | readings(df)
    secs = []
    for f in glob.glob(f"{OUT}/slurm/{a}-rollout-*.out"):
        secs += [float(x) for x in re.findall(r"stage A (\d+)s", Path(f).read_text())]
    toks = int(sum(len(x) for ids in df.sample_ids for x in ids))
    r["stage_a_tokens"], r["stage_a_seconds"] = toks, float(sum(secs))
    r["tokens_per_gpu_second"] = toks / sum(secs) if secs else float("nan")
    ri, ro = r["solve_rate_integer_gold_at_32768"], r["solve_rate_other_gold_at_32768"]
    if ro == ro and ri > 0 and ro < 0.5 * ri:  # grading-failure sign: integer golds only
        r["restricted_to_integer_golds"] = readings(df[df.answer.map(is_int)].reset_index(drop=True))
    use = r.get("restricted_to_integer_golds", r)
    ok = [c for c in CAPS if use[f"cap{c}"]["cut_off"] <= 0.05]
    r["chosen_cap"] = ok[0] if ok else None
    r["mixed_at_chosen_cap"] = use[f"cap{ok[0]}"]["mixed"] if ok else None
    res[a] = r
    print(f"[pilot] {a}: {r['problems']} problems ({r['prompts_dropped_by_limit']} dropped by the prompt limit); integer golds "
          f"{r['gold_integer_share']:.0%}; solve rate integer {ri:.2f} / other {ro:.2f}; finished lengths p50/p90/p99 "
          f"{r['finished_length_quantiles']}; {r['tokens_per_gpu_second']:.0f} tokens per GPU-second", flush=True)
    for c in CAPS:
        x = use[f"cap{c}"]
        print(f"[pilot]   cap {c}: cut off {x['cut_off']:.1%}, mixed {x['mixed']:.1%}, all solved {x['all_solved']:.1%}, "
              f"all failed {x['all_failed']:.1%}, solve rate {x['solve_rate']:.2f}", flush=True)
    print(f"[pilot]   chosen cap {r['chosen_cap']}, mixed share there {r['mixed_at_chosen_cap']}"
          + (" (integer golds only)" if "restricted_to_integer_golds" in r else ""), flush=True)
cand = {a: r for a, r in res.items() if r["chosen_cap"]}
if cand:
    best = max(cand, key=lambda a: cand[a]["mixed_at_chosen_cap"])
    close = [a for a in cand if cand[best]["mixed_at_chosen_cap"] - cand[a]["mixed_at_chosen_cap"] <= 0.05]
    res["choice"] = min(close, key=lambda a: (cand[a]["chosen_cap"], -cand[a]["mixed_at_chosen_cap"]))
    print(f"[pilot] registered choice: {res['choice']}", flush=True)
(OUT / "pilot_analysis.json").write_text(json.dumps(res, indent=1))
