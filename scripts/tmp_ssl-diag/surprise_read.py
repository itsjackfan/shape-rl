"""Does a try fail where the policy went against its own prediction? (branch ssl-diag, exploratory; registered in
STATE.md on 2026-11-12 before the traces were read). Reads the traces of surprise_trace.py. No training.

A token u of a try is a VIOLATION if the sampled token is not the policy's most likely token (rank > 0); it is a
CONFIDENT violation if the most likely token had probability >= 0.9. Scores of a stretch of tokens (larger = worse):
  viol90   confident violations (PRIMARY)            viol50   violations where the top probability was >= 0.5
  against  sum over violations of the top probability   surp   summed surprisal -log p(sampled token)
  ent      summed entropy of the next-token distribution   depth24, depth16   summed KL(final || logit lens of the layer)
  ledger   summed surprisal minus entropy (added 2026-11-12 before any trace existed, descriptive; the independent
           reviewer's "luck ledger": its mean is zero given the state, so it is a valid control variate; the reviewer's
           kill rule is a squared within-problem correlation with the reward below 0.2, printed for the end column)
  maxs     largest surprisal among the confident positions

R1, the fate line (SET hard: the problems whose 8 tries end differently). The fate chart's statistic, copied from
bet_chart.py: the chance that a try whose first answer is correct outscores a same-problem try whose first answer is
wrong, both present at position t (T1 >= t), pairs pooled; "voted" pairs = the other tries of the problem hold both
outcomes; 500 bootstraps over near-duplicate components. A try's score at t is minus its badness over its first t
tokens. Comparator on the same pairs: minus the true number of tokens left (the chart's best line), with the paired
difference on the same bootstrap draws. Two more columns for the tries whose first answer comes within the cap: "end"
(badness over the whole response before the first answer; the comparator is then minus the try's length) and
"end_rate" (the same per token).
Registered: MATH Level 5, t = 1,024, voted pairs, viol90. VISIBLE = the 95% interval lies wholly above 0.530 (the
upper end of the frozen readers' intervals on these pairs); NOT VISIBLE = the interval holds 0.50; REVERSED = it lies
wholly below 0.50; WEAK otherwise.
BEYOND LENGTH = also the paired difference to the tokens-left line lies wholly above 0.

R2, blame (SET bench: 925 tries with 8 sampled continuations at 16 states). Segments = the 15 stretches between
consecutive measured states. In failed tries: the chance that the segment with the largest score is the segment with
the largest drop of the sampled value (ties broken at random, as jump_check.py), for the value from all 8
continuations (PRIMARY) and from each half. Comparators: the segment's token count (a constant hazard per token),
ent, surp; the permutation null is 1/15; two halves of the continuations agree with each other in 26.5%.
Registered: BLAME ALIVE = viol90's agreement minus the token count's agreement has a 95% interval wholly above 0
(2,000 problem bootstraps); DEAD otherwise.
Usage: python surprise_read.py OUT          (reads OUT/trace_*.npz, writes OUT/surprise_read.json)
       SELFTEST=1 python surprise_read.py   (planted data: a planted effect must read above 0.6, a null near 0.5)
Shapes: P = problems, G = 8 tries, N = tries, S = 16 states, K = 15 segments.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

G, NB, TS = 8, 500, (64, 128, 256, 512, 1024, 2048, 4096, 8192)
SCORES = ("viol90", "viol50", "against", "surp", "ent", "ledger", "depth24", "depth16", "maxs")
log = lambda *a: print("[surprise read]", *a, flush=True)
rng = np.random.default_rng(0)


def token_scores(tr):
    """tr {field: [L]} of one try -> {score: [L] per-token badness} (maxs is handled by the callers)."""
    f = {k: np.asarray(v, dtype=np.float32) for k, v in tr.items() if k != "top1"}
    dev = f["rank"] > 0
    return {"viol90": (dev & (f["pmax"] >= 0.9)).astype(np.float32), "viol50": (dev & (f["pmax"] >= 0.5)).astype(np.float32),
            "against": dev * f["pmax"], "surp": -f["lp"], "ent": f["ent"], "ledger": -f["lp"] - f["ent"],
            "depth24": f["kl24"], "depth16": f["kl16"],
            "maxs": np.where(f["pmax"] >= 0.9, -f["lp"], 0.0)}


def load_traces(out, name):
    """-> {key: {field: [L]}} from every shard of OUT/trace_{name}_*.npz."""
    tr = {}
    for fn in sorted(out.glob(f"trace_{name}_*.npz")):
        z = np.load(fn, allow_pickle=False)
        off = np.concatenate([[0], np.cumsum(z["n_tok"])])
        fields = [k for k in z.files if k not in ("key", "n_tok")]
        arr = {k: z[k] for k in fields}
        for i, key in enumerate(z["key"].tolist()):
            tr[key] = {k: arr[k][off[i]: off[i + 1]] for k in fields}
    return tr


def voted_pairs(Y, Mall):
    """bet_chart.vote's second output: pairs (a, b) whose other tries of the problem hold both outcomes. -> [P, G, G] bool."""
    eye = np.eye(G, dtype=bool)
    W = Mall[:, None, None, :] & ~eye[None, :, None, :] & ~eye[None, None, :, :]  # [P, a, b, j]: j may vote
    y = Y[:, None, None, :]
    return np.where(W, y, -np.inf).max(-1) > np.where(W, y, np.inf).min(-1)


def pair_counts(S, M, Y, pm):
    """S [P, G] scores, M [P, G] present, Y [P, G] outcomes, pm [P, G, G] pairs to keep -> [P, 2] (wins of correct over
    wrong tries, ties 1/2; pairs)."""
    d = S[:, :, None] - S[:, None, :]
    pair = (M & (Y > 0.5))[:, :, None] & (M & (Y < 0.5))[:, None, :] & pm
    return np.stack([(((d > 0) + 0.5 * (d == 0)) * pair).sum((1, 2)), pair.sum((1, 2))], 1).astype(np.float64)


def boot(counts, gcode, mask, w=None):
    """counts [P, 2], near-duplicate component of each problem, problems of the stratum -> (auroc, draws [NB], weights)."""
    gc = np.zeros((gcode.max() + 1, 2))
    np.add.at(gc, gcode[mask], counts[mask])
    if w is None:
        keep = np.flatnonzero(gc[:, 1] > 0)
        w = np.zeros((NB, len(gc)))
        w[:, keep] = rng.multinomial(len(keep), np.ones(len(keep)) / len(keep), size=NB)
    with np.errstate(invalid="ignore", divide="ignore"):
        return gc[:, 0].sum() / max(gc[:, 1].sum(), 1), (w @ gc[:, 0]) / (w @ gc[:, 1]), w


def fate_line(meta, traces):
    """meta: one row per try (pid, g, comp, level, T1, y1) with the trace key as index -> the R1 table."""
    pcode, puniq = pd.factorize(meta.pid)
    P = len(puniq)
    gcode = np.zeros(P, int)
    gcode[pcode] = pd.factorize(meta.comp)[0]
    level = np.empty(P, object)
    level[pcode] = meta.level.values
    strata = {"Level 5": level == "Level 5", "Levels 1-4": np.isin(level, ["Level 1", "Level 2", "Level 3", "Level 4"]),
              "Competition": level == "Competition", "all": np.ones(P, bool)}
    strata = {n: m for n, m in strata.items() if m.any()}
    Y, T1 = np.zeros((P, G), np.float32), np.zeros((P, G), np.float32)
    Y[pcode, meta.g.values], T1[pcode, meta.g.values] = meta.y1.values, meta.T1.values
    voted = voted_pairs(Y, T1 > 0)
    cum = {}  # per try: cumulative badness at each t of TS (nan where the try is not present)
    for key, p, g in zip(meta.index, pcode, meta.g.values):
        if key not in traces:
            continue
        ts = token_scores(traces[key])
        L = len(ts["surp"])
        for s in SCORES:
            c = np.maximum.accumulate(ts[s]) if s == "maxs" else np.cumsum(ts[s], dtype=np.float64)
            whole = c[-1] if L == T1[p, g] else np.nan  # the whole response before the first answer (not cut by the cap)
            cum[(p, g, s)] = [c[t - 1] if t <= L else np.nan for t in TS] + [whole, whole if s == "maxs" else whole / L]
    res = {}
    for ti, t in enumerate(TS + ("end", "end_rate")):  # end: totals up to the first answer; end_rate: per token
        M = np.zeros((P, G), bool)
        S = {s: np.zeros((P, G)) for s in SCORES}
        for (p, g, s), v in cum.items():
            if not np.isnan(v[ti]):
                M[p, g] = True
                S[s][p, g] = -v[ti]
        if isinstance(t, int):
            M &= T1 >= t
        if M.sum() < 100:
            continue
        res[str(t)] = {}
        c_len = pair_counts(-T1, M, Y, voted)
        for name, mask in strata.items():
            a_len, b_len, w = boot(c_len, gcode, mask)
            e = {"problems": int((c_len[mask][:, 1] > 0).sum()), "pairs": int(c_len[mask][:, 1].sum()),
                 "tokens_left": {"auroc": float(a_len), "ci95": np.nanpercentile(b_len, [2.5, 97.5]).tolist()}}
            for s in SCORES:
                a, b, _ = boot(pair_counts(S[s], M, Y, voted), gcode, mask, w)
                e[s] = {"auroc": float(a), "ci95": np.nanpercentile(b, [2.5, 97.5]).tolist(),
                        "minus_tokens_left": float(a - a_len), "minus_tokens_left_ci95": np.nanpercentile(b - b_len, [2.5, 97.5]).tolist()}
            if t == "end":  # squared within-problem correlation of the reward with the ledger over the whole response
                Mm = M & mask[:, None]
                cen = lambda A: (A - (A * Mm).sum(1, keepdims=True) / np.maximum(Mm.sum(1, keepdims=True), 1)) * Mm
                yc, lc = cen(Y), cen(S["ledger"])
                e["ledger"]["rho2_within"] = float((yc * lc).sum() ** 2 / max((yc ** 2).sum() * (lc ** 2).sum(), 1e-12))
            res[str(t)][name] = e
            if e["pairs"]:
                ci = lambda x: f"{x['auroc']:.3f} [{x['ci95'][0]:.3f}, {x['ci95'][1]:.3f}]"
                log(f"fate {t:>8} {name} ({e['problems']} problems, {e['pairs']} pairs): tokens left {ci(e['tokens_left'])}; "
                    + "; ".join(f"{s} {ci(e[s])}" for s in SCORES))
    return res


def blame(ix, traces, off):
    """ix: index.parquet rows (trace_id, prompt_id, t, v_out, reward) -> the R2 table. A state at t has read t + off + 1
    response tokens; segment k holds the tokens chosen between state k and state k + 1."""
    names = ("viol90", "against", "surp", "ent", "depth24", "count")
    rows = []
    for tid, d in ix.sort_values(["trace_id", "t"]).groupby("trace_id", sort=False):
        if tid not in traces:
            continue
        ts = token_scores(traces[tid])
        n = np.clip(d.t.values + off + 1, 0, len(ts["surp"]))
        V = np.stack([np.asarray(x) == 1 for x in d.v_out]).astype(float)  # [S, 8]; a cut-off continuation is a failure
        seg = {s: np.array([ts[s][a:b].sum() for a, b in zip(n[:-1], n[1:])]) for s in names if s != "count"}
        seg["count"] = np.diff(n).astype(float)
        rows.append((d.prompt_id.iloc[0], d.reward.iloc[0] != 1, V, seg))
    prob = pd.factorize(np.array([r[0] for r in rows]))[0]
    failed = np.array([r[1] for r in rows])
    V = np.stack([r[2] for r in rows])
    v = {"all8": V.mean(-1), "halfA": V[..., :4].mean(-1), "halfB": V[..., 4:].mean(-1)}

    def agree(score, drop):  # chance that random tie-breaking picks the same segment: largest score, largest drop
        ma, mb = score == score.max(-1, keepdims=True), drop == drop.max(-1, keepdims=True)
        return (ma & mb).sum(-1) / (ma.sum(-1) * mb.sum(-1))

    res = {"tries": len(rows), "failed_tries": int(failed.sum()), "permutation_null": 1 / (V.shape[1] - 1)}
    ps = np.unique(prob[failed])
    W = np.stack([np.bincount(rng.choice(ps, size=len(ps)), minlength=prob.max() + 1) for _ in range(2000)])  # problem bootstraps
    tot = lambda x: np.bincount(prob[failed], weights=x[failed], minlength=prob.max() + 1)
    den = W @ tot(np.ones(len(rows)))
    for vn, val in v.items():
        drop = -np.diff(val, axis=-1)
        ag = {s: agree(np.stack([r[3][s] for r in rows]), drop) for s in names}
        e = {}
        for s in names:
            b = (W @ tot(ag[s])) / den
            e[s] = {"agreement": float(ag[s][failed].mean()), "ci95": np.percentile(b, [2.5, 97.5]).tolist()}
            if s != "count":
                bd = (W @ tot(ag[s] - ag["count"])) / den
                e[s]["minus_count"] = float((ag[s] - ag["count"])[failed].mean())
                e[s]["minus_count_ci95"] = np.percentile(bd, [2.5, 97.5]).tolist()
        res[vn] = e
        log(f"blame, value from {vn}, {int(failed.sum())} failed tries: "
            + "; ".join(f"{s} {e[s]['agreement']:.3f}" + (f" (minus count {e[s]['minus_count']:+.3f} [{e[s]['minus_count_ci95'][0]:+.3f}, {e[s]['minus_count_ci95'][1]:+.3f}])" if s != "count" else "") for s in names))
    hA, hB = -np.diff(v["halfA"], axis=-1), -np.diff(v["halfB"], axis=-1)
    res["halves_agree"] = float(agree(hA, hB)[failed].mean())
    log(f"blame: the two halves of the continuations agree with each other in {res['halves_agree']:.3f} (jump_check.py: 0.265); permutation null {res['permutation_null']:.3f}")
    return res


if os.environ.get("SELFTEST") == "1":
    P, L = 300, 1200
    fake = lambda bad: {"lp": np.log(np.clip(rng.uniform(0.5, 1, L), 1e-6, 1)).astype(np.float16), "pmax": rng.uniform(0.8, 1, L).astype(np.float16),
                        "p2": np.zeros(L, np.float16), "ent": rng.uniform(0, 1, L).astype(np.float16), "top1": np.zeros(L, np.int32),
                        "rank": (rng.uniform(size=L) < (0.03 if bad else 0.02)).astype(np.int16), "lp16": np.zeros(L, np.float16),
                        "kl16": np.zeros(L, np.float16), "lp24": np.zeros(L, np.float16), "kl24": np.zeros(L, np.float16)}
    for planted in (True, False):
        y = (rng.uniform(size=(P, G)) < 0.5).astype(int)
        meta = pd.DataFrame([(f"p{p}", g, p, "Level 5", L + int(rng.integers(0, 500)), y[p, g]) for p in range(P) for g in range(G)],
                            columns=["pid", "g", "comp", "level", "T1", "y1"])
        traces = {i: fake(planted and not meta.y1[i]) for i in meta.index}
        r = fate_line(meta, traces)["1024"]["Level 5"]["viol90"]["auroc"]
        log(f"SELFTEST fate line, planted {planted}: viol90 {r:.3f}")
        assert (r > 0.6) if planted else (abs(r - 0.5) < 0.03)
    ix = []
    for i in range(400):
        t = np.sort(rng.choice(np.arange(20, L - 20), 16, replace=False))
        k = int(rng.integers(0, 15))  # the segment of the planted drop
        vv = [np.ones(8, int) if s <= k else np.zeros(8, int) for s in range(16)]
        tr = fake(False)
        tr["rank"][:] = 0
        tr["rank"][t[k]: t[k + 1]] = 1
        tr["pmax"][:] = 0.95
        traces[f"b{i}"] = tr
        ix += [(f"b{i}", f"q{i // 4}", int(t[s]), vv[s], 0) for s in range(16)]
    r = blame(pd.DataFrame(ix, columns=["trace_id", "prompt_id", "t", "v_out", "reward"]), traces, -1)
    assert r["all8"]["viol90"]["agreement"] > 0.99 and r["all8"]["viol90"]["minus_count_ci95"][0] > 0, "planted drop not found"
    log("SELFTEST passed")
    sys.exit(0)

OUT, R = Path(sys.argv[1]), Path(os.environ["O"])
res = {}
if list(OUT.glob("trace_hard_*.npz")):
    meta = pd.read_parquet(R / "ssl-diag/bet/tries.parquet", columns=["pid", "g", "comp", "level", "T1", "y1"])
    traces = load_traces(OUT, "hard")
    log(f"hard set: {len(traces)} of {len(meta)} tries have a trace")
    res["fate"] = fate_line(meta, traces)
    x = res["fate"].get("1024", {}).get("Level 5")
    if x:
        v, d = x["viol90"], x["viol90"]["minus_tokens_left_ci95"]
        reading = ("VISIBLE" if v["ci95"][0] > 0.530 else "REVERSED" if v["ci95"][1] < 0.5 else
                   "NOT VISIBLE" if v["ci95"][0] <= 0.5 else "WEAK")
        res["R1"] = {"reading": reading, "beyond_length": bool(d[0] > 0), **v, "tokens_left": x["tokens_left"], "problems": x["problems"], "pairs": x["pairs"]}
        log(f"R1 (MATH Level 5, 1,024 tokens, voted pairs, {x['problems']} problems, {x['pairs']} pairs): confident violations "
            f"{v['auroc']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]; true tokens left {x['tokens_left']['auroc']:.3f}; "
            f"difference {v['minus_tokens_left']:+.3f} [{d[0]:+.3f}, {d[1]:+.3f}] -> {reading}{', BEYOND LENGTH' if d[0] > 0 else ''}")
if list(OUT.glob("trace_bench_*.npz")):
    D = R / "cf-data/full"
    ix = pd.read_parquet(D / "index.parquet", columns=["trace_id", "prompt_id", "t", "v_out", "reward"])
    off = json.loads((OUT / "bench_alignment.json").read_text())["offset"]
    traces = load_traces(OUT, "bench")
    log(f"bench: {len(traces)} of {ix.trace_id.nunique()} tries have a trace; a state at t has read t + {off + 1} response tokens")
    res["blame"] = blame(ix, traces, off)
    e = res["blame"]["all8"]["viol90"]
    res["R2"] = {"reading": "BLAME ALIVE" if e["minus_count_ci95"][0] > 0 else "DEAD", **e}
    log(f"R2 (failed tries, value from all 8 continuations): confident violations pick the segment of the largest drop in {e['agreement']:.3f} "
        f"[{e['ci95'][0]:.3f}, {e['ci95'][1]:.3f}]; minus the token count's {e['minus_count']:+.3f} [{e['minus_count_ci95'][0]:+.3f}, {e['minus_count_ci95'][1]:+.3f}] -> {res['R2']['reading']}")
(OUT / "surprise_read.json").write_text(json.dumps(res, indent=1))
