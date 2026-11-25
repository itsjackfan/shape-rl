"""Step-credit bench, analysis (branch ssl-diag, exploratory; registered in STATE.md 2026-11-11 before it ran; design
checked with the adviser). Scores value estimates by the policy gradient that their step credit gives, on the 925
Monte Carlo tries, from the per-segment gradient sketches of step_bench_grads.py (see its header).

Values per try at the 18 segment boundaries: V_0 = loo (the mean outcome of the other 7 of the problem's 8 tries),
V_1..V_16 = a value estimate at the 16 measured states in order of position, V_17 = y (a cut-off try counts as 0, as
the tries are graded). Increments delta_k = V_{k+1} - V_k. Advantage of segment k in the GAE form:
A_k(lam) = sum_{j >= k} lam^(j - k) delta_j. lam = 0 is step credit (the VinePPO macro-action advantage), lam = 1 the
baseline form y - V_k; the constant value V_k = loo at lam = 1 is GRPO's leave-one-out advantage, the reference.
Value estimates:
  s8      the mean of the 8 sampled continuations (a cut-off continuation counts as a failure)
  sA, sB  continuations 0-3 and 4-7 (independent halves)
  s8drop  cut-offs dropped, the previous value carried when none finished (baseline form; gradient_replay's mc)
  const   loo at every state (control: step credit only on the last segment)
  shuf    another try of the same problem: its s8 value at its latest state at or before the same relative position
          (control)
  len     length-only control (added 2026-11-11 before the ceiling run, the adviser's): the outcomes of the other tries
          still running at t (full length > t), shrunk toward loo: (sum of their y + loo) / (their number + 1); it knows
          only how long the try has run
  learned name=path.npz (trace_id, V [n, 16] in state order; tries absent keep V = loo), and name_hyb: the learned
          value at states before 75% of the try, sB after (sB shares no noise with half A); for these, alpha_pre75 is
          also reported on the tries present in the file (alpha_pre75_present; the adviser's: absent tries are forced
          to loo and dilute the slope)
Try gradient g_i = sum_k A_ik h_ik (token sum, as loss_type dapo) or g_i / T_i (per-try mean, as loss_type grpo);
problem gradient G_p = sum over its tries of w_i g_i (w = #tries of that outcome among the 8 / #selected of that
outcome, so the selected tries stand for all 8).
Gradient numbers: S = the trace of the covariance of G_p across problems and its ratio to loo's; for sampled values,
S_clean = the trace of the cross-covariance of the sA and sB gradients (Monte Carlo noise removed); signal side,
U-statistics of <E G_v, E G_loo> and |E G_v|^2 (underpowered: loo's noise scale is about 4,700 problems).
Value-space numbers, for values that are not sampled, in step-credit form (lam = 0), on segments 1-16 (segment 0
shares loo's noise with both halves and is left out); the true increments enter only through the independent halves,
and each segment is compared only with itself:
  alpha   = sum w delta_k delta^A_k / sum w delta^A_k delta^B_k, the signal slope of the increments (c for a value
            shrunk by c towards loo; 1 for the true value)
  rho     = sum w delta_k delta^A_k / (sum w delta_k^2 * sum w delta^A_k delta^B_k)^0.5, their noise-corrected
            correlation
  mse_rel = the noise-corrected mean squared error of the increments over the mean squared true increment
  each overall, by the relative position of the segment's start (bins 0-25-50-75-100%), and on the segments that start
  before 75% and end at a measured state (alpha_pre75: the last segment, which ends at y, is left out, since every
  estimate, the constant control included, gets y there for free); alpha_pre75 also on the tries of at most 8,192
  tokens (alpha_pre75_short: a reader trained on rewards graded at 8,192 tokens learned that longer tries fail, while
  the bench grades at 16,384).
Efficiency against loo, the effective-batch multiplier when noise dominates (as here, at 8-32 problems per step):
eff = (alpha_v / alpha_loo)^2 S_loo / S_v, reported for lam = 0 and lam = 1 only (0 < lam < 1 is descriptive), in two
conventions for the signal slopes (the adviser's request, since value space cannot tell which holds on this design):
  eff_opt   alpha = 1 for loo, for sampled values and for any baseline form (unbiased in theory); the measured
            same-segment alpha for step credit with a value that is not sampled
  eff_pess  every slope on the same measured scale: alpha_same_scale = sum w A_k delta^A_k / sum w delta^A delta^B
            for any form (for sampled values computed with sB, which shares no noise with half A); for loo this is
            1 + the all-pairs cross-segment term, per bootstrap draw. The registered readings use eff_pess.
  Both assume that the part of A_k not explained by the true increment carries no bias aligned with the gradient.
Beside each S ratio: the ratio if the segment gradients were orthogonal with their real norms (and 1 if they were all
aligned, since the increments telescope to y - loo); and the gradient-space signal ratio <E G_v, E G_loo> / |E G_loo|^2
(paired interval; wide).
Paired comparisons (registered readings), per bootstrap draw: eff of s8 in step-credit form over its own baseline
form; eff of each non-sampled value in step-credit form over the constant control's.
Distortion diagnostic: the states sit at fractions of each try's final length, not at stopping times, so the
sampled increments correlate across segments (0 for a martingale observed at stopping times); reported as
sum w (y - V^A_k) delta^B_k / sum w delta^A delta^B - 1 (future with current) and the same with y - loo (all pairs).
200 problem bootstraps, the same draws for every estimate (paired).
Usage: python step_bench.py D OUT [name=path.npz ...]   (reads OUT/sketch_*.pt; writes OUT/step_bench.json, or
OUT/step_bench_<name>....json when learned values are given; BENCH_LOCATOR=1 adds the oracle locators described at
their definition below and writes OUT/step_bench_locator.json, leaving every other number as it was)
Shapes: N = tries, K = 17 segments, M = sketch size, P = problems.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
LEARNED = dict(a.split("=", 1) for a in sys.argv[3:])
K, LAMS, WTS, BINS, NB = 17, (0.0, 0.5, 0.9, 1.0), ("sum", "mean"), [0, 0.25, 0.5, 0.75, 1.0], 200
log = lambda *a: print("[bench]", *a, flush=True)
rng = np.random.default_rng(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(16)

# ---- tries, in problem order
ix = pd.read_parquet(D / "index.parquet", columns=["prompt_id", "trace_id", "sample_idx", "reward", "trace_len", "t", "v_out"])
prompts = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_rewards"]) for f in sorted((D / "rollout").glob("s*.prompts.parquet"))])
prompts = prompts.drop_duplicates("prompt_id").set_index("prompt_id")
probs = sorted(ix.prompt_id.unique())
rec = {k: [] for k in ("tid", "p", "g", "w", "y", "loo", "T", "ts", "vout")}
for p_i, (pid, d) in enumerate(ix.groupby("prompt_id")):
    y8 = (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float)
    sel = d.drop_duplicates("trace_id")
    n_sel = {c: int((sel.reward == c).sum()) for c in (0, 1)}
    for _, r in sel.iterrows():
        st = d[d.trace_id == r.trace_id].sort_values("t")
        y = float(r.reward == 1)
        for k, v in (("tid", r.trace_id), ("p", p_i), ("g", int(r.sample_idx)), ("w", (y8 == y).sum() / n_sel[int(y)]), ("y", y),
                     ("loo", np.delete(y8, r.sample_idx).mean()), ("T", int(r.trace_len)), ("ts", st.t.values),
                     ("vout", np.stack(st.v_out.map(np.asarray).values))):
            rec[k].append(v)
tids = rec.pop("tid")
Pi, Gi, W, Y, LOO, T, TS, VOUT = (np.array(rec[k]) for k in ("p", "g", "w", "y", "loo", "T", "ts", "vout"))  # TS [N, 16], VOUT [N, 16, 8]
N, nP = len(tids), len(probs)
sk = {}
for f in sorted(OUT.glob("sketch_[0-9].pt")):
    sk.update(torch.load(f, weights_only=False))
assert set(sk) == set(tids), (len(sk), N)
for i, t in enumerate(tids):
    assert sk[t]["T"] == T[i] and (sk[t]["edges"][1:-1] == TS[i]).all(), t
H = torch.stack([sk.pop(t)["H"] for t in tids]).to(dev)  # [N, K, M] float32
log(f"{nP} problems, {N} tries, sketch size {H.shape[2]}")

# ---- value estimates at the 16 states [N, 16]
fin = lambda v: (v == 1).mean(-1)
values = {"s8": fin(VOUT), "sA": fin(VOUT[..., :4]), "sB": fin(VOUT[..., 4:])}
with np.errstate(invalid="ignore", divide="ignore"):
    drop = np.where((VOUT >= 0).any(-1), (VOUT == 1).sum(-1) / (VOUT >= 0).sum(-1), np.nan)
prev = LOO.copy()
for k in range(16):  # carry the previous value where no continuation finished (gradient_replay.py's rule)
    drop[:, k] = np.where(np.isnan(drop[:, k]), prev, drop[:, k])
    prev = drop[:, k]
values["s8drop"] = drop
values["const"] = np.repeat(LOO[:, None], 16, 1)
rel = TS / T[:, None]
shuf = np.empty((N, 16))
for p in range(nP):
    ks = np.flatnonzero(Pi == p)
    for i in ks:
        others = ks[ks != i]
        j = int(rng.choice(others)) if len(others) else i
        m = np.searchsorted(rel[j], rel[i], side="right") - 1  # partner's latest state at or before each relative position
        shuf[i] = np.where(m >= 0, values["s8"][j][np.maximum(m, 0)], LOO[i])
values["shuf"] = shuf
L8 = pd.concat([pd.read_parquet(f, columns=["prompt_id", "sample_ids"], filters=[("prompt_id", "in", probs)])
                for f in sorted((D / "rollout").glob("s*.prompts.parquet"))]).drop_duplicates("prompt_id").set_index("prompt_id")
L8 = {pid: np.array([len(x) for x in L8.loc[pid].sample_ids]) for pid in probs}  # full lengths of the 8 tries
Y8 = {pid: (np.asarray(prompts.loc[pid].sample_rewards) == 1).astype(float) for pid in probs}
vlen = np.empty((N, 16))
for i in range(N):
    pid = probs[Pi[i]]
    assert L8[pid][Gi[i]] == T[i], tids[i]
    run = (L8[pid][None, :] > TS[i][:, None]) & (np.arange(8) != Gi[i])[None, :]  # [16, 8] other tries still running
    vlen[i] = ((run * Y8[pid]).sum(1) + LOO[i]) / (run.sum(1) + 1)
values["len"] = vlen
LOCATOR = os.environ.get("BENCH_LOCATOR") == "1"
PAIR_BASE = os.environ.get("BENCH_PAIR_BASE", "")  # added 2026-11-12: also pair every learned value with this one; nothing changes when unset
if LOCATOR:  # oracle locators (registered in STATE.md 2026-11-12 before the run): credit only says WHERE the value moved; the sign is
    # the try's own outcome. A_k = (y - loo) x w_k with weights w from the sampled increments of half B (continuations 4-7: no noise
    # shared with half A, which measures the slopes). Entered as pseudo-value paths V_k = loo + (y - loo) x cumsum(w), so the bench's
    # step-credit form (lam = 0) gives exactly that credit. locB: w ~ |increment|; locB_sq: w ~ increment^2; locB_top: all credit on
    # the segment with the largest |increment|; locB_agree: w ~ the part of the increment that moves toward the outcome.
    dBf = np.diff(np.concatenate([LOO[:, None], values["sB"], Y[:, None]], 1), axis=1)  # [N, K]
    sgn = np.sign(Y - LOO)[:, None]
    top = np.zeros_like(dBf)
    top[np.arange(N), np.abs(dBf).argmax(1)] = 1.0
    for name, w in (("locB", np.abs(dBf)), ("locB_sq", dBf ** 2), ("locB_top", top), ("locB_agree", np.maximum(sgn * dBf, 0.0))):
        tot = w.sum(1, keepdims=True)
        w = np.where(tot > 0, w / np.maximum(tot, 1e-12), 1.0 / K)
        values[name] = (LOO[:, None] + (Y - LOO)[:, None] * np.cumsum(w, 1))[:, :16]
SAMPLED = {"s8", "sA", "sB", "s8drop"}
missing, present = {}, {}
for name, path in LEARNED.items():
    z = np.load(path)
    row = {t: k for k, t in enumerate(z["trace_id"])}
    V = values["const"].copy()
    for i, t in enumerate(tids):
        if t in row:
            assert (z["t"][row[t]] == TS[i]).all(), t
            V[i] = z["V"][row[t]]
    missing[name] = float(np.mean([t not in row for t in tids]))
    present[name] = present[name + "_hyb"] = np.broadcast_to(np.array([t in row for t in tids])[:, None], (N, 16))
    values[name], values[name + "_hyb"] = V, np.where(rel < 0.75, V, values["sB"])  # sB: no noise shared with half A
    log(f"learned value {name}: {missing[name]:.1%} of tries absent (V = loo)")


def advantages(V, lam):
    """[N, K] A_k(lam) and [N, K] increments, from V [N, 16] with V_0 = loo and V_17 = y."""
    delta = np.diff(np.concatenate([LOO[:, None], V, Y[:, None]], 1), axis=1)
    A, acc = np.empty_like(delta), np.zeros(N)
    for k in range(K - 1, -1, -1):
        acc = delta[:, k] + lam * acc
        A[:, k] = acc
    return A, delta


Pt = torch.as_tensor(Pi, device=dev)


def problem_grads(A, wt):
    c = torch.as_tensor(W[:, None] * A / (T[:, None] if wt == "mean" else 1.0), dtype=torch.float32, device=dev)
    return torch.zeros(nP, H.shape[2], dtype=torch.float64, device=dev).index_add_(0, Pt, torch.einsum("nk,nkm->nm", c, H).double())


def cov_trace(Kxy, c):
    """trace of the (cross-)covariance across problems from the Gram matrix, for problem counts c (1 = the data)."""
    n = c.sum()
    return (c @ np.diag(Kxy) - c @ Kxy @ c / n) / (n - 1)


def ustat(Kxy, c):
    """<E X, E Y> from pairs of distinct problem draws."""
    n = c.sum()
    return (c @ Kxy @ c - c @ np.diag(Kxy)) / (n * (n - 1))


boots = np.stack([np.bincount(rng.integers(nP, size=nP), minlength=nP) for _ in range(NB)]).astype(float)
one = np.ones(nP)
ci = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
dA = advantages(values["sA"], 0.0)[1][:, 1:]
dB = advantages(values["sB"], 0.0)[1][:, 1:]
seg_bin = np.searchsorted(BINS, rel, side="right") - 1  # [N, 16] bin of the start of segments 1..16
seg_bin = np.minimum(seg_bin, len(BINS) - 2)


def vstats(delta, wc, m=None):
    """Value-space numbers of increments delta [N, K] on segments 1-16 against the sampled halves (same segment only)."""
    m = np.ones_like(dA, bool) if m is None else m
    d, ww = delta[:, 1:], np.broadcast_to(wc[:, None], dA.shape)
    s_dA, s_AB, s_dd = ((ww * x)[m].sum() for x in (d * dA, dA * dB, d * d))
    return {"alpha": float(s_dA / s_AB), "rho": float(s_dA / np.sqrt(s_dd * s_AB)), "mse_rel": float((s_dd - 2 * s_dA + s_AB) / s_AB)}


def alpha_same_scale(A, wc):
    """Signal slope of any segment advantage A [N, K] on segments 1-16 against the sampled halves (all forms)."""
    return float((wc[:, None] * A[:, 1:] * dA).sum() / (wc[:, None] * dA * dB).sum())


pre75 = seg_bin < len(BINS) - 2  # segments that start before 75% of the try and end at a measured state (not at y)
pre75[:, -1] = False
short = np.broadcast_to((T <= 8192)[:, None], pre75.shape)  # tries a reader trained at 8,192 tokens grades as we do
wb = W[None, :] * boots[:, Pi]  # [NB, N] bootstrap try weights

# ---- distortion: the true increments of a stopped martingale are uncorrelated across segments, so these two are 0;
# states placed at fractions of the final length break that (cross-segment terms enter every lam > 0 form)
yA = Y[:, None] - values["sA"]  # [N, 16] y - V^A_k at segments 1..16
cross = lambda wc: {"future_current": float((wc[:, None] * yA * dB).sum() / (wc[:, None] * dA * dB).sum() - 1),
                    "all": float((wc[:, None] * (Y - LOO)[:, None] * dA).sum() / (wc[:, None] * dA * dB).sum() - 1)}
dist, dist_b = cross(W), [cross(wc) for wc in wb]
dist = {k: {"est": v, "ci95": ci([x[k] for x in dist_b])} for k, v in dist.items()}
log("cross-segment correlation of the sampled increments (0 for a martingale at stopping times): "
    + ", ".join(f"{k} {v['est']:+.3f} {np.round(v['ci95'], 3).tolist()}" for k, v in dist.items()))

# ---- reference: leave-one-out. Two conventions for its signal slope: 1 (theory: unbiased) or, on the same scale as
# step credit, 1 + the all-pairs term (per bootstrap draw). eff_opt uses the first, eff_pess the second.
A_loo = advantages(values["const"], 1.0)[0]
G_loo = {wt: problem_grads(A_loo, wt) for wt in WTS}
K_loo = {wt: (G_loo[wt] @ G_loo[wt].T).cpu().numpy() for wt in WTS}
S_loo = {wt: cov_trace(K_loo[wt], one) for wt in WTS}
S_loo_b = {wt: np.array([cov_trace(K_loo[wt], b) for b in boots]) for wt in WTS}
G2_loo = {wt: ustat(K_loo[wt], one) for wt in WTS}
G2_loo_b = {wt: np.array([ustat(K_loo[wt], b) for b in boots]) for wt in WTS}
a_loo, a_loo_b = alpha_same_scale(A_loo, W), np.array([alpha_same_scale(A_loo, wc) for wc in wb])
hn = torch.stack([(h.double() ** 2).sum(-1) for h in H]).cpu().numpy()  # [N, K] squared norms of the segment gradients (per try: no full double copy)


def s_orth(A, wt):
    """S if the segment gradients were orthogonal (same norms): the reference for the geometry of the real ones."""
    return float(((W[:, None] * A / (T[:, None] if wt == "mean" else 1.0)) ** 2 * hn).sum())


rep = json.loads((OUT.parent / "gradient_replay" / "gradient_replay.json").read_text())
res = {"problems": nP, "tries": N, "sketch_size": int(H.shape[2]), "learned_absent_share": missing, "cross_segment_correlation": dist,
       "alpha_same_scale_loo": {"est": a_loo, "ci95": ci(a_loo_b)}, "values": {}}
bins = [f"{BINS[b]:.2f}-{BINS[b + 1]:.2f}" for b in range(len(BINS) - 1)]
point, draws = {}, {}  # (name, lam, wt) -> (eff_opt, eff_pess) and their bootstrap draws
for name, V in values.items():
    out = res["values"][name] = {}
    proxy = values["sB"] if name in ("s8", "sA", "s8drop") else V  # same-scale slope without noise shared with half A
    for lam in ((1.0,) if name == "s8drop" else LAMS):
        A, delta = advantages(V, lam)
        Am = advantages(proxy, lam)[0]
        am, am_b = alpha_same_scale(Am, W), np.array([alpha_same_scale(Am, wc) for wc in wb])
        vs = None
        if lam == 0.0 and name not in SAMPLED:  # step-credit form: each segment compared with itself
            vs = vstats(delta, W) | {"alpha_ci95": ci(am_b), "by_bin": {b: vstats(delta, W, seg_bin == k) for k, b in enumerate(bins)},
                                     "by_bin_alpha_ci95": {b: ci([vstats(delta, wc, seg_bin == k)["alpha"] for wc in wb]) for k, b in enumerate(bins)},
                                     "alpha_pre75": vstats(delta, W, pre75)["alpha"],
                                     "alpha_pre75_ci95": ci([vstats(delta, wc, pre75)["alpha"] for wc in wb]),
                                     "alpha_pre75_short": vstats(delta, W, pre75 & short)["alpha"],
                                     "alpha_pre75_short_ci95": ci([vstats(delta, wc, pre75 & short)["alpha"] for wc in wb])}
            if name in present:
                vs |= {"alpha_pre75_present": vstats(delta, W, pre75 & present[name])["alpha"],
                       "alpha_pre75_present_ci95": ci([vstats(delta, wc, pre75 & present[name])["alpha"] for wc in wb])}
        reg = lam in (0.0, 1.0)  # registered forms; 0 < lam < 1 is descriptive
        at, at_b = (1.0, np.ones(NB)) if (name in SAMPLED or lam == 1.0) else (am, am_b)  # slope in the theory convention
        for wt in WTS:
            G = problem_grads(A, wt)
            Kv, Kvl = (G @ G.T).cpu().numpy(), (G @ G_loo[wt].T).cpu().numpy()
            S, S_b = cov_trace(Kv, one), np.array([cov_trace(Kv, b) for b in boots])
            e = {"S": S, "S_ratio": S / S_loo[wt], "S_ratio_ci95": ci(S_b / S_loo_b[wt]), "S_orth_ratio": s_orth(A, wt) / s_orth(A_loo, wt),
                 "alpha_same_scale": am, "alpha_same_scale_ci95": ci(am_b),
                 "signal_ratio": ustat(Kvl, one) / G2_loo[wt],
                 "signal_ratio_ci95": ci([ustat(Kvl, b) / g for b, g in zip(boots, G2_loo_b[wt])]),
                 "G2": ustat(Kv, one), "G2_se": float(np.std([ustat(Kv, b) for b in boots]))}
            if reg:
                eo, eo_b = at ** 2 * S_loo[wt] / S, at_b ** 2 * S_loo_b[wt] / S_b
                ep, ep_b = (am / a_loo) ** 2 * S_loo[wt] / S, (am_b / a_loo_b) ** 2 * S_loo_b[wt] / S_b
                e |= {"eff_opt": eo, "eff_opt_ci95": ci(eo_b), "eff_pess": ep, "eff_pess_ci95": ci(ep_b)}
                point[(name, lam, wt)], draws[(name, lam, wt)] = (eo, ep), (eo_b, ep_b)
            if vs:
                e["value_space"] = vs
            if name == "sA":
                GB = problem_grads(advantages(values["sB"], lam)[0], wt)
                Kab = (G @ GB.T).cpu().numpy()
                Sc, Sc_b = cov_trace(Kab, one), np.array([cov_trace(Kab, b) for b in boots])
                e |= {"S_clean": Sc, "S_clean_ratio": Sc / S_loo[wt], "S_clean_ratio_ci95": ci(Sc_b / S_loo_b[wt])}
            out[f"lam{lam:g}_{wt}"] = e
            log(f"{name:>12} lam {lam:<4g} {wt:>4}: S ratio {e['S_ratio']:.3f} {np.round(e['S_ratio_ci95'], 3).tolist()}"
                f" (orthogonal-segment reference {e['S_orth_ratio']:.3f}, aligned 1)"
                + (f" clean {e['S_clean_ratio']:.3f}" if "S_clean" in e else "")
                + ("" if not reg else f"; eff opt {e['eff_opt']:.2f} {np.round(e['eff_opt_ci95'], 2).tolist()}"
                   f" pess {e['eff_pess']:.2f} {np.round(e['eff_pess_ci95'], 2).tolist()}")
                + f"; signal ratio {e['signal_ratio']:.2f} {np.round(e['signal_ratio_ci95'], 2).tolist()}"
                + ("" if not vs else f"; alpha {vs['alpha']:.3f} {np.round(vs['alpha_ci95'], 3).tolist()}, before 75% "
                   f"{vs['alpha_pre75']:.3f} {np.round(vs['alpha_pre75_ci95'], 3).tolist()} (tries <= 8,192 tokens "
                   f"{vs['alpha_pre75_short']:.3f} {np.round(vs['alpha_pre75_short_ci95'], 3).tolist()}"
                   + ("" if "alpha_pre75_present" not in vs else f"; present tries {vs['alpha_pre75_present']:.3f} "
                      f"{np.round(vs['alpha_pre75_present_ci95'], 3).tolist()}")
                   + f"), rho {vs['rho']:.3f}, mse_rel {vs['mse_rel']:.3f}"))

# ---- paired comparisons (the registered readings)
res["paired"] = {}
for wt in WTS:
    for j, conv in enumerate(("opt", "pess")):
        comps = [("s8_step_over_s8_baseline", ("s8", 0.0), ("s8", 1.0))] + \
                [(f"{n}_step_over_const_step", (n, 0.0), ("const", 0.0)) for n in values if n not in SAMPLED | {"const"}] + \
                [(f"{n}_step_over_len_step", (n, 0.0), ("len", 0.0)) for n in values if n in LEARNED or n[:-4] in LEARNED] + \
                [(f"{n}_step_over_sB_step", (n, 0.0), ("sB", 0.0)) for n in values if n.startswith("loc")] + \
                [(f"{n}_step_over_{PAIR_BASE}_step", (n, 0.0), (PAIR_BASE, 0.0)) for n in LEARNED if PAIR_BASE in LEARNED and n != PAIR_BASE]  # optional (BENCH_PAIR_BASE)
        for key, a, b in comps:
            r_b = draws[(*a, wt)][j] / draws[(*b, wt)][j]
            res["paired"][f"{key}_{conv}_{wt}"] = {"est": point[(*a, wt)][j] / point[(*b, wt)][j], "ci95": ci(r_b)}
for k, v in res["paired"].items():
    log(f"paired {k}: {v['est']:.2f} {np.round(v['ci95'], 2).tolist()}")
mc_ratio = res["values"]["s8drop"]["lam1_sum"]["S_ratio"]
res["validation"] = {"S_loo_rel_diff": S_loo["sum"] / rep["per_advantage"]["loo"]["S"] - 1,
                     "S_mc_rel_diff": res["values"]["s8drop"]["lam1_sum"]["S"] / rep["per_advantage"]["mc"]["S"] - 1,
                     "mc_ratio": mc_ratio, "mc_ratio_gradient_replay": rep["S_ratio_mc_over_loo"]}
log("validation against gradient_replay.json: S loo {:+.2%}, S mc {:+.2%}; mc ratio {:.3f} (gradient_replay {:.3f})".format(
    res["validation"]["S_loo_rel_diff"], res["validation"]["S_mc_rel_diff"], mc_ratio, rep["S_ratio_mc_over_loo"]))
(OUT / ("step_bench" + ("_locator" if LOCATOR else "") + "".join(f"_{n}" for n in LEARNED) + ".json")).write_text(json.dumps(res, indent=1))
