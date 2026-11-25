"""Descriptive rows for the certificate test, added AFTER its registered run of 2026-11-12 (not registered; they decide
nothing; STATE.md has the reasons). The registered value form (cert_value.py) returned the constant for the 512-token
endings: the support is NEGATIVE for most pairs (an ending is an unnatural immediate continuation of a partial try, and
more so after a long prefix), so exp(lam * support) only lowers the value with position and the cross-fit picks lam = 0.
That says the FORM cannot use the score; it does not say what the score holds. This script reads the raw scores without
a value form: the within-problem ranking score (share of pairs of one correct and one failed try of the same problem
in which the correct try has the higher score; 0.50 = chance; 500 problem bootstraps, paired).
Score of try i at a state, ending length L: the MEAN support over the correct siblings' endings. The mean removes the
number of endings but not the change of the set: a correct try is scored on the other correct tries' endings, a failed
try on all of them. The block 'checks' below reads the 512-token ranking on the endings that both tries of a pair were
scored on, on the endings whose control has the same number of tokens, and with pairs pooled (reviewers, 2026-11-13).
Rows:
  real      the mean support of the real endings
  placebo   the same for the endings of another problem's correct tries (carries the prefix length, not the content)
  drift-corrected   real minus placebo of the same try and state
  sampled value     the mean of the 8 (and of 4) sampled continuations at the state: what a value read gives here
  number matching   content_match_check.py's share of the numbers written so far that a peer's full response holds,
                    mean over the correct siblings (the free comparator of the registered test, without its value form)
  tokens read       minus the prefix length (what the position alone gives)
  token overlap    the share of the ending's distinct token pairs (bigrams) that the response prefix already holds
                    (pairs that the prompt holds are left out), mean over the same endings: the lexical control
State groups: states 1-4, 5-8, 9-12, 13-16 (mean relative position 0.13, 0.35, 0.59, 0.83), and 'first three
quarters' = the mean over the try's states that lie before 75% of its length.
Subsets (the adviser's check of 'the long ending reads earliest'): a quarter of the 512-token endings are the sibling's
WHOLE response (the median try has 1,164 tokens), so a prefix that begins like a correct sibling scores high through
the sibling's beginning, not its ending.
  all            every try, every correct sibling's ending (the first run of this script)
  long           tries of at least 3,413 tokens, and only the endings of siblings of at least 3,413 tokens
                 (512 tokens are then at most 15% of the sibling; the same siblings for the three lengths)
  long, full 512 tries of at least 3,413 tokens, and only the endings that hold 512 tokens (the adviser's wording)
Usage: python cert_extra.py D OUT   (reads OUT/cert_*.pt; writes OUT/cert_extra.json; needs PYTHONPATH=src)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from shape_rl.rewards import first_boxed

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LE, NB, LONG, NUM = (32, 128, 512), 500, 3413, re.compile(r"\d+(?:\.\d+)?")
log = lambda *a: print("[cert extra]", *a, flush=True)  # noqa: E731
rng = np.random.default_rng(0)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")

ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "prompt_ids", "sample_ids", "sample_rewards"])
                     for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
cert = {}
for f in sorted(OUT.glob("cert_[0-9]*.pt")):
    cert.update(torch.load(f, weights_only=False))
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


bigrams = lambda a: set(zip(a[:-1], a[1:]))  # noqa: E731
rec = []
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    row = prompts.loc[pid]
    pn = set(NUM.findall(tok.decode(row.prompt_ids)))
    full = [set(NUM.findall(tok.decode(s))) - pn for s in row.sample_ids]
    y8 = np.asarray(row.sample_rewards) == 1
    pb = bigrams([int(x) for x in row.prompt_ids])
    ends = {}
    for tid, st in d.groupby("trace_id"):
        st, c, g = st.sort_values("t"), cert[tid], int(st.sample_idx.iloc[0])
        real, plac = np.flatnonzero(~c["placebo"]), np.flatnonzero(c["placebo"])
        assert (c["g"][real] == c["g"][plac]).all(), tid  # the j-th placebo stands beside the j-th real ending
        peers = [j for j in range(8) if j != g]
        match = np.full(16, np.nan)  # the number-matching share, mean over the correct peers
        if y8[peers].any():
            for k, t in enumerate(st.t.values):
                mine = set(NUM.findall(tok.decode(row.sample_ids[g][:t]))) - pn
                w = {n: np.log(8 / (1 + sum(n in full[j] for j in peers))) for n in mine}
                tot = sum(w.values())
                match[k] = 0.0 if tot <= 0 else np.mean([sum(w[n] for n in mine if n in full[j]) / tot for j in peers if y8[j]])
        ovl = np.zeros((16, len(real), 3))  # token overlap of each real ending with the response prefix
        own = [int(x) for x in row.sample_ids[g]]
        pre = [bigrams(own[:t]) for t in st.t.values]
        for a, k in enumerate(c["g"][real]):
            if k not in ends:
                sk = [int(x) for x in row.sample_ids[k]]
                ends[k] = sk[: first_answer_end(sk)]
            assert len(ends[k][-512:]) == c["n_tok"][real[a], 2], tid  # the same ending as cert_score.py scored
            for b, L in enumerate(LE):
                eb = bigrams(ends[k][-L:]) - pb
                for s_i in range(16):
                    ovl[s_i, a, b] = len(eb & pre[s_i]) / max(len(eb), 1)
        rec.append({"p": p_i, "y": float(st.reward.iloc[0] == 1), "T": int(st.trace_len.iloc[0]), "ts": st.t.values,
                    "vout": np.stack(st.v_out.map(np.asarray).values) == 1, "match": match, "ovl": ovl,
                    "real": c["sup"][:, real, :], "plac": c["sup"][:, plac, :], "n512": c["n_tok"][real, 2], "n512p": c["n_tok"][plac, 2], "gs": c["g"][real],
                    "siblen": np.array([len(row.sample_ids[k]) for k in c["g"][real]], int)})
N = len(rec)
P, Y, T = (np.array([r[k] for r in rec]) for k in ("p", "y", "T"))
TS, VOUT, MATCH = np.stack([r["ts"] for r in rec]), np.stack([r["vout"] for r in rec]), np.stack([r["match"] for r in rec])
REL = TS / T[:, None]
n512 = np.concatenate([r["n512"] for r in rec])
siblen = np.concatenate([r["siblen"] for r in rec])
log(f"{N} tries ({int(Y.sum())} correct, {int((1 - Y).sum())} failed); mean relative position of the states {REL.mean(0).round(2).tolist()}; mean tokens read {TS.mean(0).round(0).astype(int).tolist()}")
log(f"real endings: {len(n512)}; shorter than 512 tokens (the ending is the sibling's whole response up to its box) {np.mean(n512 < 512):.1%}; "
    f"512 tokens are more than half of the sibling's response {np.mean(siblen < 1024):.1%}; at most 15% of it {np.mean(siblen >= LONG):.1%}")


def mean_over(key, keep):
    """-> [N, 16, 3]: per try, the mean of a per-ending score over the endings that keep(r) selects (NaN when none)."""
    out = np.full((N, 16, 3), np.nan)
    for i, r in enumerate(rec):
        m = keep(r)
        if m.any():
            out[i] = r[key][:, m, :].mean(1)
    return out


SUBSETS = {"all": (np.ones(N, bool), lambda r: np.ones(len(r["n512"]), bool)),
           "long": (T >= LONG, lambda r: r["siblen"] >= LONG),
           "long, full 512": (T >= LONG, lambda r: r["n512"] == 512)}

GROUPS = {"states 1-4": np.isin(np.arange(16), range(0, 4))[None].repeat(N, 0), "states 5-8": np.isin(np.arange(16), range(4, 8))[None].repeat(N, 0),
          "states 9-12": np.isin(np.arange(16), range(8, 12))[None].repeat(N, 0), "states 13-16": np.isin(np.arange(16), range(12, 16))[None].repeat(N, 0),
          "first three quarters": REL < 0.75}
gm = lambda X, m: np.nansum(np.where(m, X, 0.0), 1) / np.maximum(m.sum(1), 1)  # noqa: E731  the mean of a per-state score over a group of states
res = {"note": "descriptive rows added after the registered run; see the docstring", "tries": int(N),
       "rel_position_by_state": REL.mean(0).tolist(), "tokens_read_by_state": TS.mean(0).tolist(),
       "share_of_512_endings_shorter_than_512": float(np.mean(n512 < 512)), "share_of_512_endings_over_half_of_sibling": float(np.mean(siblen < 1024)), "subsets": {}}
for sname, (try_ok, keep) in SUBSETS.items():
    rng = np.random.default_rng(0)  # the same draws for the first subset as in the first run of this script
    REAL, PLAC, OVL = mean_over("real", keep), mean_over("plac", keep), mean_over("ovl", keep)
    ok = try_ok & ~np.isnan(REAL[:, 0, 0])
    pairs = np.array([(i, j) for p in range(P.max() + 1) for i in np.flatnonzero((P == p) & (Y == 1) & ok) for j in np.flatnonzero((P == p) & (Y == 0) & ok)])
    pp = P[pairs[:, 0]]
    probs = np.unique(pp)
    wpair = 1 / np.bincount(pp, minlength=P.max() + 1)[pp]  # each problem counts once, as in the benchmark's bootstrap unit
    draws = np.stack([np.bincount(rng.choice(probs, len(probs)), minlength=P.max() + 1)[pp] for _ in range(NB)]) * wpair  # [NB, pairs]
    ok_d = draws.sum(1) > 0

    def wins(score):
        d = score[pairs[:, 0]] - score[pairs[:, 1]]
        return (d > 0) + 0.5 * (d == 0)

    def read(v):
        return {"value": float(np.average(v, weights=wpair)), "ci95": np.percentile((draws @ v)[ok_d] / draws.sum(1)[ok_d], [2.5, 97.5]).tolist()}

    out = res["subsets"][sname] = {"tries": int(ok.sum()), "pairs": int(len(pairs)), "problems": int(len(probs)), "groups": {}}
    log(f"=== subset '{sname}': {int(ok.sum())} tries with an ending, {len(pairs)} pairs in {len(probs)} problems")
    for gname, m in GROUPS.items():
        e = out["groups"][gname] = {"mean_rel_position": float((REL * m)[ok].sum() / m[ok].sum()), "mean_tokens_read": float((TS * m)[ok].sum() / m[ok].sum())}
        w = {"sampled value, 8 continuations": wins(gm(VOUT.mean(-1), m)), "sampled value, 4 continuations": wins(gm(VOUT[..., :4].mean(-1), m)),
             "number matching": wins(gm(MATCH, m)), "tokens read": wins(-gm(TS.astype(float), m))}
        for L, n in enumerate(LE):
            w[f"real {n}"], w[f"placebo {n}"], w[f"drift-corrected {n}"] = wins(gm(REAL[..., L], m)), wins(gm(PLAC[..., L], m)), wins(gm(REAL[..., L] - PLAC[..., L], m))
            w[f"token overlap {n}"] = wins(gm(OVL[..., L], m))
        for name, v in w.items():
            e[name] = read(v)
        for x, y in [(f"real {n}", f"placebo {n}") for n in LE] + [(f"real {n}", f"token overlap {n}") for n in LE] + [
                ("real 512", "real 32"), ("drift-corrected 512", "drift-corrected 32"), ("token overlap 512", "token overlap 32"), ("real 512", "number matching"),
                ("drift-corrected 512", "number matching"), ("drift-corrected 512", "sampled value, 4 continuations"), ("drift-corrected 512", "sampled value, 8 continuations")]:
            e[f"{x} minus {y}"] = read(w[x] - w[y])
        f = lambda k: f"{e[k]['value']:.3f} [{e[k]['ci95'][0]:.3f}, {e[k]['ci95'][1]:.3f}]"  # noqa: E731
        g = lambda k: f"{e[k]['value']:+.3f} [{e[k]['ci95'][0]:+.3f}, {e[k]['ci95'][1]:+.3f}]"  # noqa: E731
        log(f"{gname} (relative position {e['mean_rel_position']:.2f}, {e['mean_tokens_read']:.0f} tokens read): sampled value 8 {f('sampled value, 8 continuations')}, 4 {f('sampled value, 4 continuations')}; "
            f"number matching {f('number matching')}; tokens read {f('tokens read')}")
        for n in LE:
            log(f"   ending {n:3d}: real {f(f'real {n}')}; placebo {f(f'placebo {n}')}; drift-corrected {f(f'drift-corrected {n}')}; token overlap {f(f'token overlap {n}')}; "
                f"real minus placebo {g(f'real {n} minus placebo {n}')}; real minus token overlap {g(f'real {n} minus token overlap {n}')}")
        log("   paired: " + "; ".join(f"{k} {g(k)}" for k in e if " minus " in k and "placebo" not in k and "minus token overlap" not in k))

# ---- checks of the 512-token ranking before 75% of the try (the reviewers' points of 2026-11-13; subset 'all')
okc = np.array([len(r["n512"]) > 0 for r in rec])
prs = np.array([(i, j) for p_ in range(P.max() + 1) for i in np.flatnonzero((P == p_) & (Y == 1) & okc) for j in np.flatnonzero((P == p_) & (Y == 0) & okc)])
ppc = P[prs[:, 0]]
wp = 1 / np.bincount(ppc, minlength=P.max() + 1)[ppc]
rngc, prb = np.random.default_rng(0), np.unique(ppc)
drw = np.stack([np.bincount(rngc.choice(prb, len(prb)), minlength=P.max() + 1)[ppc] for _ in range(NB)])
WIN = REL < 0.75


def msup(i, key, mask):
    """mean of a per-ending score of try i over its states before 75% and the endings in mask (NaN when there is none)"""
    return float(rec[i][key][WIN[i]][:, mask, 2].mean()) if mask.any() and WIN[i].any() else np.nan


def pair_stat(fn):
    d = np.array([fn(i, j) for i, j in prs])
    m = ~np.isnan(d)
    v, w = ((d > 0) + 0.5 * (d == 0))[m], wp[m]
    b = (drw[:, m] * w) @ v / np.maximum((drw[:, m] * w).sum(1), 1e-12)
    return {"value": float(np.average(v, weights=w)), "ci95": np.percentile(b, [2.5, 97.5]).tolist(), "pairs": int(m.sum()), "pairs_pooled": float(v.mean())}


every = lambda i: np.ones(len(rec[i]["n512"]), bool)  # noqa: E731
common = lambda i, j: np.isin(rec[i]["gs"], np.intersect1d(rec[i]["gs"], rec[j]["gs"]))  # noqa: E731
same_len = lambda i: rec[i]["n512"] == rec[i]["n512p"]  # noqa: E731
n_all, n_diff = sum(len(r["n512"]) for r in rec), sum(int((r["n512"] != r["n512p"]).sum()) for r in rec)
res["checks_512_window"] = {
    "control_length_differs": {"endings": n_all, "differ": n_diff, "share": n_diff / n_all},
    "as on the page": pair_stat(lambda i, j: msup(i, "real", every(i)) - msup(j, "real", every(j))),
    "endings that both tries were scored on": pair_stat(lambda i, j: msup(i, "real", common(i, j)) - msup(j, "real", common(j, i))),
    "real, control of the same length": pair_stat(lambda i, j: msup(i, "real", same_len(i)) - msup(j, "real", same_len(j))),
    "control, same length": pair_stat(lambda i, j: msup(i, "plac", same_len(i)) - msup(j, "plac", same_len(j)))}
log(f"checks, 512 tokens, before 75%: the control's ending has another number of tokens than the real one in {n_diff} of {n_all} endings ({n_diff / n_all:.1%})")
for k_, v_ in res["checks_512_window"].items():
    if "value" in v_:
        log(f"   {k_}: {v_['value']:.3f} [{v_['ci95'][0]:.3f}, {v_['ci95'][1]:.3f}] on {v_['pairs']} pairs (each problem counts once; pairs pooled: {v_['pairs_pooled']:.3f})")

# ---- movement: does a raw score MOVE where the sampled value moves? (scale-free, so no value form is needed)
# rho = sum w dz dA / sqrt(sum w dz^2 * sum w dA dB) over the segments between measured states that lie wholly inside
# the first three quarters (cert_value.py's seg_in), and over the segments of the last quarter; dA, dB = the increments
# of the two independent halves of the continuations (the product removes the sampling noise), w = the benchmark's
# class weights; a constant reads 0, the true value 1. The 22 tries without a correct sibling ending are left out of
# numerator and denominator, so the number is conditional on a try having such an ending (with them in as constants,
# the 512-token row reads 0.072 in place of 0.073; reviewer's check, 2026-11-13).
W = np.zeros(N)
pid_of = [pid for pid, _ in ix.groupby("prompt_id")]
for p_, pid in enumerate(pid_of):
    m, y8 = P == p_, (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    for c_ in (0.0, 1.0):
        if (m & (Y == c_)).any():
            W[m & (Y == c_)] = (y8 == c_).sum() / (m & (Y == c_)).sum()
dA, dB = np.diff(VOUT[..., :4].mean(-1), axis=1), np.diff(VOUT[..., 4:].mean(-1), axis=1)  # [N, 15]: state k -> k + 1
IN, LATE = REL[:, 1:] < 0.75, REL[:, :-1] >= 0.75
rng = np.random.default_rng(1)
wb = np.stack([np.bincount(rng.integers(0, P.max() + 1, P.max() + 1), minlength=P.max() + 1)[P] for _ in range(NB)])  # [NB, N]
res["movement"] = {}
for sname in ("all", "long"):
    try_ok, keep = SUBSETS[sname]
    REAL, PLAC, OVL = mean_over("real", keep), mean_over("plac", keep), mean_over("ovl", keep)
    rows = (try_ok & ~np.isnan(REAL[:, 0, 0])).astype(float)
    Z = {"sampled value, half B": VOUT[..., 4:].mean(-1), "number matching": np.nan_to_num(MATCH), "tokens read": -TS.astype(float)}
    for L, n in enumerate(LE):
        Z[f"real {n}"], Z[f"placebo {n}"], Z[f"drift-corrected {n}"], Z[f"token overlap {n}"] = REAL[..., L], PLAC[..., L], REAL[..., L] - PLAC[..., L], OVL[..., L]
    out = res["movement"][sname] = {}
    for wname, mask in (("inside the first three quarters", IN), ("last quarter", LATE)):
        e = out[wname] = {}
        den = (W[:, None] * dA * dB * mask).sum(1) * rows
        for name, z in Z.items():
            dz = np.diff(np.nan_to_num(z), axis=1)
            num, sq = (W[:, None] * dz * dA * mask).sum(1) * rows, (W[:, None] * dz ** 2 * mask).sum(1) * rows
            e[name] = {"rho": float(num.sum() / np.sqrt(sq.sum() * den.sum())), "ci95": np.percentile((wb @ num) / np.sqrt((wb @ sq) * (wb @ den)), [2.5, 97.5]).tolist()}
        log(f"movement, subset '{sname}', {wname} ({int(rows.sum())} tries): " + "; ".join(f"{k} {v['rho']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]" for k, v in e.items()))
(OUT / "cert_extra.json").write_text(json.dumps(res, indent=1))
log(f"wrote {OUT / 'cert_extra.json'}")
