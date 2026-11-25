"""The next test of the ending check, steps 3 and 4: a value from the endings of ALL other tries (branch ssl-diag,
exploratory; the staging, the bar and the label rule are in STATE.md, 2026-11-12 22:25 and 2026-11-13 00:47; mode `real`
runs only after its formula is registered there).

Supports: s_ik(n) = log pi(E_k | q, the first n response tokens of try i) - log pi(E_k | q) for every other try k of
the problem with a boxed answer (cert_score.py: the tries stored as correct; cert_score2.py: the others); E_k = the last
L tokens of try k up to its first boxed answer; n runs over the 16 measured states of try i.
Value of judged try i at state n, over its K = 6 or 7 endings. No constant is fitted, so no reward of a judged try
enters any value:
  z_ik(n) = (s_ik(n) - mean_k) / sd_k        the support standardized across the endings of this try at this state
  u_ik(n) = z_ik(n)                          form `state`: this state alone
          = mean of z_ik over the states read so far (n' <= n)        form `mean`: a state is one noisy reading
  w_ik(n) = exp(GAMMA u_ik(n)) / sum_k exp(GAMMA u_ik(n))
  V_i(n)  = sum_k w_ik(n) label_k
label_k: the grade of ending k's own first boxed answer (primary) or the stored reward of try k (secondary).
Why standardize: the spread across endings grows 1.8 to 2.6 times along a try and 2 to 3 times with the ending length
(cert2_scale.json), so a fixed scale would mean a different sharpness at every state.

Modes:
  table  join the two scoring passes with the labels -> OUT2/cert2_table.pt
         {trace_id: {"g" [K], "sup" [K, 16, 3], "ok" [K] primary label, "st" [K] secondary label}}
  plant  the control on the real scores. Per judged try the labels of its endings are permuted (seeded): every real
         relation between support and label is gone, the real spread, offsets and state-to-state noise stay. Then a
         known signal is added: DELTA standard deviations (of that state) times the share of the try read at the state,
         on the support of every ending whose permuted label equals the judged try's own stored outcome. Writes
         OUT2/values/p<form><gamma>d<delta>.npz for step_bench.py; delta 0 is the formula on noise alone.
         RESULT (2026-11-13, job 60273425): this signal is a ramp towards the try's final outcome, so the planted value
         knows the outcome earlier than any real value can, and the benchmark scores credit by the segment in which the
         TRUE value moves. Even 4 standard deviations read 0.03 to 0.37 against GRPO. The ramp is the wrong control;
         its delta 0 rows (the formula on noise alone) stand. Kept as it ran.
  plant2 the control that follows the true value. Same permuted labels. At each state the standardized supports of the
         endings with permuted label 1 get DELTA2 x (2 v - 1), v = the mean of sampled continuations 4-7 at that state
         (half B; the benchmark measures a learned value's slope against half A, which shares no noise with it). So the
         planted supports track the true value's level with a strength of DELTA2 standard deviations, on top of the
         real noise. Writes q<form><gamma>d<delta>.npz, and qceil.npz: the value of half B itself on the tries whose
         endings hold both labels (what a vote without noise could reach).
  real   the registered values on the real labels, and descriptive rows (STATE.md names them)
Usage: python cert2_value.py D OUT1 OUT2 table|plant|real   (needs PYTHONPATH=src; table also the tokenizer)
Shapes: N = judged tries, K = endings of one try, S = 16 states, 3 ending lengths.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT1, OUT2, MODE = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
LE, NSH, NB = (32, 128, 512), 4, 500
FORMS, GAMMAS, DELTAS, DELTAS2 = ("state", "mean"), (1.0, 2.0, 4.0), (0.0, 0.25, 0.5, 1.0, 2.0, 4.0), (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
log = lambda *a: print(f"[cert2 value, {MODE}]", *a, flush=True)  # noqa: E731
TABLE = OUT2 / "cert2_table.pt"
(OUT2 / "values").mkdir(exist_ok=True)


def standardize(S_KS):
    """S_KS [K, S] the supports of one judged try in state order -> the same, standardized across the endings at each state."""
    sd = S_KS.std(0, ddof=1)
    return (S_KS - S_KS.mean(0)) / np.where(sd > 0, sd, 1.0)


def vote(z_KS, lab_K, gamma, form):
    """z_KS [K, S] standardized supports, lab_K [K] in {0, 1} -> V [S]."""
    u = z_KS if form == "state" else np.cumsum(z_KS, 1) / np.arange(1, z_KS.shape[1] + 1)
    w = np.exp(gamma * (u - u.max(0)))
    return (w * lab_K[:, None]).sum(0) / w.sum(0)


def value(S_KS, lab_K, gamma, form):
    return vote(standardize(S_KS), lab_K, gamma, form)


def bench_rows():
    """The benchmark's tries in its own order (step_bench.py, cert_value.py): trace id, problem index, stored outcome,
    class weight, the mean stored outcome of the other seven tries, length, positions and sampled outcomes of the states."""
    ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
    prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
    rec = []
    for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
        y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
        sel = d.drop_duplicates("trace_id")
        n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
        for _, r in sel.iterrows():
            st = d[d.trace_id == r.trace_id].sort_values("t")
            y = float(r.reward == 1)
            rec.append({"tid": r.trace_id, "p": p_i, "y": y, "w": (y8 == y).sum() / n_sel[int(y)], "loo": float(np.delete(y8, r.sample_idx).mean()),
                        "T": int(r.trace_len), "ts": st.t.values, "vout": np.stack(st.v_out.map(np.asarray).values) == 1})
    return rec


if MODE == "table":
    from transformers import AutoTokenizer

    from shape_rl.rewards import _match, first_boxed

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

    def first_answer_end(ids):
        """cert_score.py's function, copied: response tokens through the end of the first complete boxed answer."""
        toks = tok.convert_ids_to_tokens(ids)
        for i in (i for i, w in enumerate(toks) if "boxed" in w):
            s = i
            while s > 0 and i - s < 3 and "\\boxed" not in tok.decode(ids[s: i + 1]):
                s -= 1
            for j in range(i, min(len(ids), i + 256)):
                b = first_boxed(tok.decode(ids[s: j + 1]))
                if b and (j + 1 == len(ids) or (first_boxed(tok.decode(ids[s: j + 2])) or b)[1] == b[1]):
                    return j + 1
        return None

    ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "answer"]).drop_duplicates("trace_id")
    prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
    c1, c2 = ({t: v for s in range(NSH) for t, v in torch.load(o / f"cert_{s}.pt", weights_only=False).items()} for o in (OUT1, OUT2))
    assert set(c1) == set(ix.trace_id) == set(c2)
    info = {}  # (problem, try) -> (end of the first box, primary label, secondary label), as cert2_scale.py
    for pid in ix.prompt_id.unique():
        r, gold = prompts.loc[pid], str(ix[ix.prompt_id == pid].answer.iloc[0])
        for g, (s, rew) in enumerate(zip(r.sample_ids, r.sample_rewards)):
            ids = [int(x) for x in s]
            e = first_answer_end(ids)
            if e is not None:
                b = first_boxed(tok.decode(ids[:e]))
                try:
                    ok = bool(b is not None and _match(gold, b[1]))
                except Exception:  # an answer string that the matcher cannot parse counts as wrong
                    ok = False
                info[(pid, g)] = (e, ok, bool(rew == 1))
    table = {}
    for tid, pid, own in zip(ix.trace_id, ix.prompt_id, ix.sample_idx):
        a, b = c1[tid], c2[tid]
        k1, k2 = np.flatnonzero(~a["placebo"]), np.flatnonzero(~b["correct"])  # pass 1: the tries stored as correct; pass 2: the others
        g = np.concatenate([a["g"][k1], b["g"][k2]]).astype(int)
        assert len(set(g)) == len(g) and own not in g and set(g) == {j for (p, j) in info if p == pid and j != own}, tid
        assert all(info[(pid, j)][2] for j in a["g"][k1]) and not any(info[(pid, j)][2] for j in b["g"][k2]), tid
        table[tid] = {"g": g, "sup": np.concatenate([a["sup"][:, k1, :], b["sup"][:, k2, :]], 1).transpose(1, 0, 2).astype(np.float64),
                      "ok": np.array([info[(pid, j)][1] for j in g]), "st": np.array([info[(pid, j)][2] for j in g])}
    torch.save(table, TABLE)
    K = np.array([len(v["g"]) for v in table.values()])
    log(f"wrote {TABLE}: {len(table)} judged tries; endings per try {dict(zip(*np.unique(K, return_counts=True)))}; "
        f"endings {int(K.sum())}, primary label correct {int(sum(v['ok'].sum() for v in table.values()))}, secondary label correct {int(sum(v['st'].sum() for v in table.values()))}")
    sys.exit()

table, rec = torch.load(TABLE, weights_only=False), bench_rows()
assert {r["tid"] for r in rec} == set(table)
TID, TS = np.array([r["tid"] for r in rec]), np.stack([r["ts"] for r in rec])
save = lambda name, V: np.savez(OUT2 / "values" / f"{name}.npz", trace_id=TID, t=TS, V=V)  # noqa: E731  t: step_bench.py checks the states
P, Y, W, T = (np.array([r[k] for r in rec]) for k in ("p", "y", "w", "T"))
VOUT, REL = np.stack([r["vout"] for r in rec]), TS / T[:, None]


def tracking(z_of, lab_of, seed=1, boot=True):
    """The tracking strength in the units of the control plant2: the slope of gap_i(n) on 2 v_i(n) - 1, where gap = the mean
    standardized support of the endings with label 1 minus that of the endings with label 0 (tries whose endings hold both
    labels) and v = the true value. The sampling noise of v is removed through the two halves of the continuations:
    slope = cov(gap, a) / cov(a, b), a = 2 vA - 1, b = 2 vB - 1. Once on levels (all states, centred over all cells) and
    once on changes between neighbouring states. The plant adds delta (2 vB - 1) to the label-1 endings, so it returns
    delta on both. z_of(i) -> [K, 16], lab_of(i) -> [K]. 500 problem bootstraps."""
    rows, G = [], []
    for i in range(len(rec)):
        lab = lab_of(i)
        if 0 < lab.sum() < len(lab):
            z = z_of(i)
            rows.append(i)
            G.append(z[lab == 1].mean(0) - z[lab == 0].mean(0))
    rows, G = np.array(rows), np.stack(G)                                   # [n], [n, 16]
    a, b, w, p = 2 * VOUT[rows][..., :4].mean(-1) - 1, 2 * VOUT[rows][..., 4:].mean(-1) - 1, W[rows], P[rows]
    wb = np.stack([np.bincount(np.random.default_rng(seed + k).integers(0, P.max() + 1, P.max() + 1), minlength=P.max() + 1)[p] for k in range(NB if boot else 0)] or [w * 0]) * w  # [NB, n]

    def slope(g, x, y, centre):
        def one(wt):
            if centre:
                m = lambda q: (wt[:, None] * q).sum() / (wt.sum() * q.shape[1])  # noqa: E731
                gg, xx, yy = g - m(g), x - m(x), y - m(y)
            else:
                gg, xx, yy = g, x, y
            return float((wt[:, None] * gg * xx).sum() / (wt[:, None] * xx * yy).sum())
        return {"slope": one(w), "ci95": np.percentile([one(wt) for wt in wb], [2.5, 97.5]).tolist() if boot else None}

    return {"tries": int(len(rows)), "levels": slope(G, a, b, True), "changes": slope(np.diff(G, axis=1), np.diff(a, axis=1), np.diff(b, axis=1), False),
            "mean_gap": float((w[:, None] * G).sum() / (w.sum() * 16))}

if MODE == "plant":
    rng, L = np.random.default_rng(0), 2  # the 512-token endings
    perm = {r["tid"]: rng.permutation(table[r["tid"]]["ok"]).astype(float) for r in rec}
    res = {"deltas": DELTAS, "gammas": GAMMAS, "forms": FORMS, "ending_tokens": LE[L], "files": {}, "movement": {}}
    for form in FORMS:
        for gamma in GAMMAS:
            for delta in DELTAS:
                V = np.empty((len(rec), 16))
                for i, r in enumerate(rec):
                    S, lab = table[r["tid"]]["sup"][:, :, L], perm[r["tid"]]
                    V[i] = value(S + delta * S.std(0, ddof=1) * (r["ts"] / r["T"]) * (lab == r["y"])[:, None], lab, gamma, form)
                name = f"p{form[0]}{gamma:g}d{delta:g}".replace(".", "")
                save(name, V)
                res["files"][name] = {"form": form, "gamma": gamma, "delta": delta}
                res["movement"][name] = {"mean_abs_change_between_states": float(np.abs(np.diff(V, axis=1)).mean()), "sd_of_the_value_at_the_last_state": float(V[:, -1].std())}
            log(f"form {form}, gamma {gamma:g}: mean |change of the value between neighbouring states| by delta: "
                + ", ".join(f"{d:g}: {res['movement'][f'p{form[0]}{gamma:g}d{d:g}'.replace('.', '')]['mean_abs_change_between_states']:.3f}" for d in DELTAS))
    (OUT2 / "cert2_plant.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {len(res['files'])} value files to {OUT2 / 'values'} and {OUT2 / 'cert2_plant.json'}")
    sys.exit()

if MODE == "plant2":
    rng, L = np.random.default_rng(0), 2  # the same permutation as mode plant; the 512-token endings
    perm = {r["tid"]: rng.permutation(table[r["tid"]]["ok"]).astype(float) for r in rec}
    vB = np.stack([r["vout"][:, 4:].mean(-1) for r in rec])  # [N, 16] half B of the sampled continuations
    res = {"deltas": DELTAS2, "gammas": GAMMAS, "forms": FORMS, "ending_tokens": LE[L], "files": {}}
    both = np.array([0 < perm[r["tid"]].sum() < len(perm[r["tid"]]) for r in rec])
    save("qceil", np.where(both[:, None], vB, np.stack([np.repeat(perm[r["tid"]].mean(), 16) for r in rec])))
    for form in FORMS:
        for gamma in GAMMAS:
            for delta in DELTAS2:
                V = np.stack([vote(standardize(table[r["tid"]]["sup"][:, :, L]) + delta * (2 * vB[i] - 1) * perm[r["tid"]][:, None], perm[r["tid"]], gamma, form) for i, r in enumerate(rec)])
                name = f"q{form[0]}{gamma:g}d{delta:g}".replace(".", "")
                save(name, V)
                res["files"][name] = {"form": form, "gamma": gamma, "delta": delta, "correlation_with_half_B_on_tries_with_both_labels": float(np.corrcoef(V[both].ravel(), vB[both].ravel())[0, 1])}
            log(f"form {form}, gamma {gamma:g}: correlation of the planted value with half B (tries with both labels) by delta: "
                + ", ".join(f"{d:g}: {res['files'][f'q{form[0]}{gamma:g}d{d:g}'.replace('.', '')]['correlation_with_half_B_on_tries_with_both_labels']:.2f}" for d in DELTAS2))
    res["tracking_selfcheck"] = {}
    for delta in DELTAS2:  # the estimator of the tracking strength must return the planted delta
        e = res["tracking_selfcheck"][str(delta)] = tracking(lambda i: standardize(table[rec[i]["tid"]]["sup"][:, :, L]) + delta * (2 * vB[i] - 1) * perm[rec[i]["tid"]][:, None], lambda i: perm[rec[i]["tid"]])
        log(f"tracking strength recovered for planted delta {delta:g}: levels {e['levels']['slope']:+.2f} {np.round(e['levels']['ci95'], 2).tolist()}, changes {e['changes']['slope']:+.2f} {np.round(e['changes']['ci95'], 2).tolist()} ({e['tries']} tries)")
    (OUT2 / "cert2_plant2.json").write_text(json.dumps(res, indent=1))
    log(f"wrote {len(res['files']) + 1} value files to {OUT2 / 'values'}; {int(both.sum())} of {len(rec)} tries have endings of both labels")
    sys.exit()

if MODE == "shuffled":  # added after the reading of 2026-11-13: the shuffled-label references of the secondary rows (128 and 32 tokens)
    rng = np.random.default_rng(0)  # the control's permutation
    perm = {r["tid"]: rng.permutation(table[r["tid"]]["ok"]).astype(float) for r in rec}
    for L in (0, 1):
        save(f"q{LE[L]}s1d0", np.stack([value(table[r["tid"]]["sup"][:, :, L], perm[r["tid"]], 1.0, "state") for r in rec]))
    chk = np.stack([value(table[r["tid"]]["sup"][:, :, 2], perm[r["tid"]], 1.0, "state") for r in rec])
    assert np.array_equal(chk, np.load(OUT2 / "values" / "qs1d0.npz")["V"])  # the same permutation as the control's file
    log("wrote values/q32s1d0.npz and values/q128s1d0.npz (this state alone, sharpness 1, the control's shuffled labels); the 512-token file equals qs1d0")
    sys.exit()

assert MODE == "real"
REG = json.loads((OUT2 / "cert2_registered.json").read_text())  # written at registration: {"primary": {...}, "secondary": {name: {...}}, ...}
vals = {}
for name, spec in {"primary": REG["primary"], **REG["secondary"]}.items():
    L, key = LE.index(spec["ending_tokens"]), {"first boxed answer": "ok", "stored reward": "st"}[spec["label"]]
    vals[spec["file"]] = np.stack([value(table[t]["sup"][:, :, L], table[t][key].astype(float), spec["gamma"], spec["form"]) for t in TID])
    save(spec["file"], vals[spec["file"]])
    log(f"{name}: wrote values/{spec['file']}.npz ({spec})")

# ---- descriptive rows (they decide nothing)
# Ranking score before 75% of the try, cert_extra.py's definition: the share of pairs of one correct and one failed
# judged try of the same problem in which the correct try has the higher score (mean over its states before 75%); each
# problem counts once; 500 problem bootstraps. A correct judged try has one correct ending fewer among its seven than a
# failed try of the same problem. So the plain average of the labels ranks failed tries higher by construction, the
# raw value inherits that (the adviser, 2026-11-13), and the two scores that remove the average still carry an offset of
# their own (dry run on shuffled labels, 2026-11-13: lift 0.61, gap 0.50 to 0.56 where chance would give 0.50):
#   lift  the value minus the plain average of the same labels
#   gap   the mean standardized support of the endings with label 1 minus that of the endings with label 0 (pairs
#         with a try whose endings hold one label only are left out)
# Every descriptive number is therefore read against the SAME statistic with the labels of each try's endings
# permuted (NPERM seeded permutations: mean and the 2.5 to 97.5% range). Permutation 0 is the control's.
NPERM = 200
rng = np.random.default_rng(0)
pairs = np.array([(i, j) for p in range(P.max() + 1) for i in np.flatnonzero((P == p) & (Y == 1)) for j in np.flatnonzero((P == p) & (Y == 0))])
pp = P[pairs[:, 0]]
probs, wpair = np.unique(pp), 1 / np.bincount(pp, minlength=P.max() + 1)[pp]
draws = np.stack([np.bincount(rng.choice(probs, len(probs)), minlength=P.max() + 1)[pp] for _ in range(NB)])
gm = lambda X, m: np.where(m, X, 0.0).sum(1) / np.maximum(m.sum(1), 1)  # noqa: E731  NaN rows stay NaN
dA, dB = np.diff(VOUT[..., :4].mean(-1), axis=1), np.diff(VOUT[..., 4:].mean(-1), axis=1)
IN = REL[:, 1:] < 0.75
wb = np.stack([np.bincount(rng.integers(0, P.max() + 1, P.max() + 1), minlength=P.max() + 1)[P] for _ in range(NB)])


def ranking(score, boot=True):
    """score [N] (NaN: none) -> the ranking score, its interval and the pairs used."""
    d = score[pairs[:, 0]] - score[pairs[:, 1]]
    m = ~np.isnan(d)
    v, wp = ((d > 0) + 0.5 * (d == 0))[m], wpair[m]
    b = (draws[:, m] * wp) @ v / np.maximum((draws[:, m] * wp).sum(1), 1e-12) if boot else None
    return {"value": float(np.average(v, weights=wp)), "ci95": np.percentile(b, [2.5, 97.5]).tolist() if boot else None, "pairs": int(m.sum())}


def movement(V, boot=True):
    dz = np.diff(V, axis=1)
    num, sq, den = (W[:, None] * dz * dA * IN).sum(1), (W[:, None] * dz ** 2 * IN).sum(1), (W[:, None] * dA * dB * IN).sum(1)
    return {"rho": float(num.sum() / np.sqrt(sq.sum() * den.sum())), "ci95": np.percentile((wb @ num) / np.sqrt((wb @ sq) * (wb @ den)), [2.5, 97.5]).tolist() if boot else None}


def describe(Z, lab, gamma, form, boot=True):
    """Z [N] of [K, 16] standardized supports, lab [N] of [K] -> the descriptive numbers of one value."""
    V = np.stack([vote(z, y, gamma, form) for z, y in zip(Z, lab)])
    gap = np.stack([z[y == 1].mean(0) - z[y == 0].mean(0) if 0 < y.sum() < len(y) else np.full(16, np.nan) for z, y in zip(Z, lab)])
    t = tracking(lambda i: Z[i], lambda i: lab[i], boot=boot)
    return {"ranking, lift": ranking(gm(V - np.array([y.mean() for y in lab])[:, None], REL < 0.75), boot), "ranking, gap": ranking(gm(gap, REL < 0.75), boot),
            "ranking, raw value (carries the built-in offset)": ranking(gm(V, REL < 0.75), boot), "ranking, plain average of the labels (the built-in offset alone)": ranking(np.array([y.mean() for y in lab]), boot),
            "movement": movement(V, boot), "tracking, changes": t["changes"], "tracking, levels": t["levels"], "mean_gap": t["mean_gap"], "tries_with_both_labels": t["tries"]}


KEYS = {"ranking, lift": "value", "ranking, gap": "value", "movement": "rho", "tracking, changes": "slope", "tracking, levels": "slope"}
f3 = lambda e, k: f"{e[k]:+.3f}" + ("" if e.get("ci95") is None else f" [{e['ci95'][0]:+.3f}, {e['ci95'][1]:+.3f}]")  # noqa: E731
res = {"registered": REG, "pairs": int(len(pairs)), "problems_with_pairs": int(len(probs)), "permutations": NPERM, "values": {}}
for name, spec in {"primary": REG["primary"], **REG["secondary"]}.items():
    L, key = LE.index(spec["ending_tokens"]), {"first boxed answer": "ok", "stored reward": "st"}[spec["label"]]
    Z, lab = [standardize(table[t]["sup"][:, :, L]) for t in TID], [table[t][key].astype(float) for t in TID]
    e = res["values"][spec["file"]] = describe(Z, lab, spec["gamma"], spec["form"])
    prng = np.random.default_rng(0)
    null = [describe(Z, [prng.permutation(y) for y in lab], spec["gamma"], spec["form"], boot=False) for _ in range(NPERM)]
    e["shuffled labels"] = {k: {"mean": float(np.mean([n[k][f] for n in null])), "range95": np.percentile([n[k][f] for n in null], [2.5, 97.5]).tolist(),
                                "share_of_shuffles_at_or_above_the_real_number": float(np.mean([n[k][f] >= e[k][f] for n in null]))} for k, f in KEYS.items()}
    log(f"{name} ({spec['file']}); each number, then the same statistic under shuffled labels (mean and 95% range of {NPERM} shuffles):")
    for k, f in KEYS.items():
        n = e["shuffled labels"][k]
        log(f"     {k}: {f3(e[k], f)}; shuffled {n['mean']:+.3f} [{n['range95'][0]:+.3f}, {n['range95'][1]:+.3f}]; share of shuffles at or above the real number {n['share_of_shuffles_at_or_above_the_real_number']:.3f}")
    log(f"     mean gap between correct and wrong endings {e['mean_gap']:+.2f} sd on {e['tries_with_both_labels']} tries; ranking of the raw value {f3(e['ranking, raw value (carries the built-in offset)'], 'value')}, "
        f"of the plain average of the labels {f3(e['ranking, plain average of the labels (the built-in offset alone)'], 'value')}; gap pairs {e['ranking, gap']['pairs']}")
res["sampled value, 4 continuations (half B)"] = {"ranking": ranking(gm(VOUT[..., 4:].mean(-1), REL < 0.75)), "movement": movement(VOUT[..., 4:].mean(-1))}
log(f"for comparison, 4 sampled continuations (half B): ranking score {f3(res['sampled value, 4 continuations (half B)']['ranking'], 'value')}; changes {f3(res['sampled value, 4 continuations (half B)']['movement'], 'rho')}")
(OUT2 / "cert2_value.json").write_text(json.dumps(res, indent=1))
log(f"wrote {OUT2 / 'cert2_value.json'}")
