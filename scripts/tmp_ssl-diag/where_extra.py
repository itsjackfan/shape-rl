"""Descriptive rows for the 'where' chart, added AFTER its registered run of 2026-11-12 (not registered; they decide
nothing; STATE.md has the reasons). It runs the registered script's own code up to its results (same seed, selections
and bootstrap draws), then adds:
(1) Stronger position baselines. The registered one (posonly) read like a plain token count (0.244): it is built from
    absolute increments of 4 continuations, which are mostly noise. last = the latest segments first; pos_prod = the mean
    PRODUCT of the two halves' increments per token by relative position, learned on the other half of the problems;
    short = the shortest segments first (half of the measured states sit at high-entropy tokens, so a score that is
    high there selects short segments, and more segments fit into the token budget).
(2) The capture inside the first three quarters of a try: segments 1.. that end by 75% of the tokens; the budget is 25%
    of those tokens; the selection is redone inside them. count gives 0.25 by construction.
(3) Corrected locators. The registered efficiency reading is void: its sanity row failed (count read 0.66, not 1),
    because where_chart.py entered a selection as w ~ f x LEN. step_bench.py applies a segment's credit to EVERY token
    of the segment, so credit on the selected tokens only is w ~ f (count -> equal weights -> exactly GRPO).
    oracleB = the same selection rule with the second half's own |increment| per token as the score: the ceiling of
    this selection rule in the efficiency reading (its capture is biased upward and is not reported).
Usage: python where_extra.py D WHERE_OUT SURPRISE_OUT   (writes WHERE_OUT/where_extra.json and WHERE_OUT/locfix_<name>.npz)
"""
import json
from pathlib import Path

import numpy as np

src = (Path(__file__).parent / "where_chart.py").read_text()
exec(compile(src[: src.index('res = {"tries": int(N)')], "where_chart.py (registered part)", "exec"))  # noqa: data, dens, sel, select, wb, SEG, capture
log = lambda *a: print("[where extra]", *a, flush=True)  # noqa: E731
registered = {n: capture(f, have.astype(float))[0] for n, f in sel.items()}  # noqa: F821
log("registered rows reproduced: " + "; ".join(f"{n} {v:.3f}" for n, v in registered.items()))

prod = np.zeros((N, 17))  # noqa: F821
for f_ in (0, 1):
    tr = fold != f_  # noqa: F821
    prof = np.array([(W[tr, None] * dA[tr] * dB[tr] * SEG[tr] * (bins[tr] == b)).sum() / max((W[tr, None] * LEN[tr] * SEG[tr] * (bins[tr] == b)).sum(), 1e-9) for b in range(10)])  # noqa: F821
    prod[fold == f_] = prof[bins[fold == f_]]  # noqa: F821
    log(f"pos_prod profile learned without fold {f_} (value movement per token by tenth of the try, x1e6): {np.round(1e6 * prof, 1).tolist()}")
extra = {"last": MID.copy(), "short": -LEN, "pos_prod": prod, "oracleB": np.abs(dB) / np.maximum(LEN, 1)}  # noqa: F821
for name, dn in extra.items():
    dens[name] = dn  # noqa: F821
    sel[name] = select(dn)  # noqa: F821
EARLY = (B[:, 1:] <= 0.75 * T[:, None]) & SEG  # noqa: F821  segments wholly inside the first three quarters, without segment 0


def select_in(dn, mask):
    """As select(), inside the masked segments only: the top segments until 25% of the masked tokens are covered."""
    f = np.zeros((N, 17))  # noqa: F821
    for i in range(N):  # noqa: F821
        left = BUDGET * (LEN[i] * mask[i]).sum()  # noqa: F821
        for k in np.lexsort((rng.random(17), -np.where(mask[i], dn[i], -np.inf))):  # noqa: F821
            if not mask[i, k] or left <= 0:
                break
            take = min(LEN[i, k], left)  # noqa: F821
            f[i, k] = take / LEN[i, k]  # noqa: F821
            left -= take
    return f


def capture_in(f, rows, mask):
    num, den = (W[:, None] * f * dA * dB * mask).sum(1) * rows, (W[:, None] * dA * dB * mask).sum(1) * rows  # noqa: F821
    return float(num.sum() / den.sum()), (wb @ num) / (wb @ den)  # noqa: F821


ci = lambda v: np.percentile(v, [2.5, 97.5]).tolist()  # noqa: E731
BASES = ("count", "posonly", "last", "short", "pos_prod", "lex_contrast", "surp")
res = {"note": "descriptive rows added after the registered run; see the docstring", "registered_capture": registered, "all": {}, "early": {}}
rows = have.astype(float)  # noqa: F821
share = float(((W[:, None] * dA * dB * EARLY).sum(1) * rows).sum() / ((W[:, None] * dA * dB * SEG).sum(1) * rows).sum())  # noqa: F821
res["early_share_of_movement"], res["early_share_of_tokens"] = share, float((LEN * EARLY).sum() / (LEN * SEG).sum())  # noqa: F821
log(f"segments wholly inside the first three quarters hold {share:.1%} of the value's movement and {res['early_share_of_tokens']:.1%} of the tokens (segment 0 left out)")
sel_e = {n: select_in(dens[n], EARLY) for n in dens if n != "oracleB"}  # noqa: F821
sel_e["count"] = np.full((N, 17), BUDGET) * EARLY  # noqa: F821
for part, S_, cap in (("all", {n: f for n, f in sel.items() if n != "oracleB"}, lambda f: capture(f, rows)),  # noqa: F821
                      ("early", sel_e, lambda f: capture_in(f, rows, EARLY))):
    c, b = {}, {}
    for n, f in S_.items():
        c[n], b[n] = cap(f)
    for n in S_:
        res[part][n] = {"capture": c[n], "ci95": ci(b[n]), **{f"minus_{q}": c[n] - c[q] for q in BASES}, **{f"minus_{q}_ci95": ci(b[n] - b[q]) for q in BASES}}
    order = sorted(S_, key=lambda n: -c[n])
    log(f"capture, {part} (25% of the tokens): " + "; ".join(f"{n} {c[n]:.3f}" for n in order))
    for q in ("last", "short", "pos_prod", "surp"):
        log(f"  minus {q}, {part}: " + "; ".join(f"{n} {res[part][n][f'minus_{q}']:+.3f} [{res[part][n][f'minus_{q}_ci95'][0]:+.3f}, {res[part][n][f'minus_{q}_ci95'][1]:+.3f}]"
                                                 for n in ("set_contrast", "set_apart", "band_contrast", "lex_contrast", "surp", "ent", "viol90", "move") if n != q))
res["segments_selected"] = {n: float((f > 0).sum(1).mean()) for n, f in sel.items()}  # noqa: F821
log("mean number of segments touched by a selection: " + "; ".join(f"{n} {v:.1f}" for n, v in res["segments_selected"].items()))
tids = np.array([r["tid"] for r in rec])  # noqa: F821
for name, f in sel.items():  # noqa: F821  corrected locators: equal weight per selected share of a segment
    tot = f.sum(1, keepdims=True)
    w = np.where(tot > 0, f / np.maximum(tot, 1e-12), 1 / 17)
    np.savez(OUT / f"locfix_{name}.npz", trace_id=tids[have], t=TS[have], V=(LOO[:, None] + (Y - LOO)[:, None] * np.cumsum(w, 1))[:, :16][have])  # noqa: F821
(OUT / "where_extra.json").write_text(json.dumps(res, indent=1))  # noqa: F821
log(f"wrote {OUT / 'where_extra.json'} and {len(sel)} corrected locators")  # noqa: F821
