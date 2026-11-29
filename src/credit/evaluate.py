"""Extract hidden states and score predicted changes in value, the chance a sampled response ends correctly.
The old set contains development problems and comp contains held-out competition problems. A try is one sampled
response. Its cue state is the hidden state after an answer prompt appended to its prefix. Its peers are other
tries for the same problem. Span credit is the predicted value at the end of a span minus the value at its start.

Usage: python -m credit.evaluate extract {old,comp} CHECKPOINT FOLDER [options]
       python -m credit.evaluate score {old,comp} FOLDER READOUT0 CHECKPOINT OUT_JSON
       python -m credit.evaluate pair A_VALUES_NPZ B_VALUES_NPZ OUT_JSON [KEY_A [KEY_B]]
N points, S spans, P problems, R draws, A references, C categories or continuations, D features, Q coefficients.
"""
import argparse
from importlib.util import find_spec
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from . import kernels
from .data import comp_points, score_points, tasks
from .estimator import Readout, STEP, peer_cosines, peer_scores

BINS = [
    "before, ends <= 256 tokens before",
    "before, ends 257-1,024 tokens before",
    "before, ends > 1,024 tokens before",
    "containing",
    "after",
]

def kind_of(ta_S, tb_S, first_S):
    gap_S = first_S - tb_S
    return np.where(
        tb_S <= first_S,
        np.where(gap_S <= 256, BINS[0], np.where(gap_S <= 1024, BINS[1], BINS[2])),
        np.where(ta_S >= first_S, BINS[4], BINS[3]),
    )


def spans(pts, step=4):
    """Return endpoint row indices for spans separated by step scored positions in the same sampled response."""
    a_S, b_S = [], []
    for _, g in pts.groupby("trace_id", sort=False):
        order_N = g.sort_values("t").index.values
        a_S += list(order_N[:-step])
        b_S += list(order_N[step:])
    return np.array(a_S, int), np.array(b_S, int)


def change_score(pred_N, y_N, prob_N, a_S, b_S):
    """Compare end-minus-start changes in predictions and sampled correctness rates. Within each problem, rank
    both sets of changes (ties get their average rank) and compute their Spearman correlation. A problem needs
    at least three spans and variation in both sets of changes. Weight its correlation by its eligible span count.
    Return zero for the mean rank correlation if no problem qualifies. Sign agreement uses all spans with nonzero
    measured change. A zero predicted change earns half a hit. Return NaN if no sign can be scored. The third
    result maps each problem with a defined correlation to (correlation, span count)."""
    dp_S, dy_S, prob_S = pred_N[b_S] - pred_N[a_S], y_N[b_S] - y_N[a_S], prob_N[a_S]
    per = {}
    for p in np.unique(prob_S):
        mask_S = prob_S == p
        if mask_S.sum() >= 3 and np.ptp(dy_S[mask_S]) > 0 and np.ptp(dp_S[mask_S]) > 0:
            per[p] = (spearmanr(dp_S[mask_S], dy_S[mask_S])[0], int(mask_S.sum()))
    nonzero_S = dy_S != 0
    rho = sum(r * n for r, n in per.values()) / max(1, sum(n for _, n in per.values()))
    hits_S = np.where(
        dp_S[nonzero_S] == 0, 0.5,
        (np.sign(dp_S[nonzero_S]) == np.sign(dy_S[nonzero_S])).astype(float),
    )
    return float(rho), float(hits_S.mean()) if nonzero_S.any() else float("nan"), per


def paired_shared(per_a, per_b, probs_P, draws_RP, shared=None):
    """Return the span-weighted rank difference A minus B, paired bootstrap differences and shared problem count.
    Use problems with ranks for both methods unless the caller supplies a common subset."""
    sh = (set(per_a) & set(per_b)) if shared is None else shared

    def side(per):
        rho_P = np.array([per[p][0] if p in sh else 0.0 for p in probs_P])
        count_P = np.array([per[p][1] if p in sh else 0.0 for p in probs_P], float)
        return (
            float((rho_P * count_P).sum() / max(count_P.sum(), 1)),
            (rho_P[draws_RP] * count_P[draws_RP]).sum(1)
            / np.maximum(count_P[draws_RP].sum(1), 1),
        )

    (oa, boot_a_R), (ob, boot_b_R) = side(per_a), side(per_b)
    return oa - ob, boot_a_R - boot_b_R, len(sh)


def score(which, folder, readout0, ck, out_json):
    """Supply shards from one extraction checkpoint and score them with its matching readout. The loader checks
    precision and kernel settings for consistency across shards. READOUT0 supplies training statistics, adapter-off
    and comparator coefficients, and the unmatched grade. The checkpoint supplies the adapted readout. Write the span
    summary to OUT_JSON and one value per method or NaN per (try ID, token position) to the sibling .values.npz."""
    readout = torch.load(readout0, weights_only=False)
    checkpoint = torch.load(ck, weights_only=False, map_location="cpu")
    shards = [np.load(path, allow_pickle=True) for _, path in _shards(folder, which)]
    computed_with = {str(z["kernels"]) if "kernels" in z.files else "unrecorded" for z in shards}
    if len(computed_with) > 1:
        raise ValueError(f"{folder}: shards computed with different kernels {sorted(computed_with)}")
    # Assume bfloat16 when a shard has no recorded precision.
    precisions = {str(z["precision"]) if "precision" in z.files else "bfloat16" for z in shards}
    if len(precisions) > 1:
        raise ValueError(f"{folder}: shards computed with different precisions {sorted(precisions)}")
    states = {
        k: np.concatenate([z[k] for z in shards])
        for k in ("keys", "ts", "on", "off", "akeys_p", "akeys_g", "aon", "aoff")
    }
    for shard in shards:
        shard.close()
    points, meta = score_points(which)
    values = _values(points, meta, states, readout, checkpoint, which)
    values_path = str(out_json).replace(".json", "") + ".values.npz"
    np.savez(
        values_path,
        keys=np.asarray(points.trace_id.values, dtype=object),
        t=points.t.values.astype(int),
        **{k.replace(" ", "_").replace(",", ""): v_N for k, v_N in values.items()},
    )
    out = _summary(points, values, which)
    Path(out_json).write_text(json.dumps(out, indent=1))


def _shards(folder, which):
    found = [(path.stem.rsplit("_", 1)[1], path) for path in sorted(Path(folder).glob(f"states_{which}_*.npz"))]
    return [(int(rank), path) for rank, path in found if rank.isdigit()]


def _values(points, meta, states, readout, checkpoint, which):
    """Each prefix needs two answered peer references and at least one answered peer prefix to centre its state.
    On the old set use the nearest prefix per peer within 128 tokens. On comp require the same token position.
    Cross A combines an adapted prefix with adapter-off references. Cross B reverses their roles. Both use the
    adapted readout. The comparator uses its own coefficients on adapter-off states."""
    xmu_D, xsd_D, amu_D, asd_D = (
        np.asarray(readout[k], np.float32) for k in ("xmu", "xsd", "amu", "asd")
    )
    par = {
        "on": checkpoint["readout"].numpy(),
        "off": np.asarray(readout["params"]),
        "cmp": np.asarray(readout["comparator"]),
    }
    unm = float(readout["unm_grade"])
    handle = checkpoint.get("handle")
    keys_N = points.trace_id.values
    prob_N, tries_N = points.prompt_id.values, points.g.values.astype(int)
    srow = {(str(k), int(t)): row for row, (k, t) in enumerate(zip(states["keys"], states["ts"]))}
    rows_N = np.array([srow.get((str(k), int(t)), -1) for k, t in zip(keys_N, points.t.values)])
    arow = {
        (problem, int(g)): row
        for row, (problem, g) in enumerate(zip(states["akeys_p"], states["akeys_g"]))
    }
    cat_of = {(problem, int(g)): int(cc) for problem, g, cc in zip(meta.prompt_id, meta.g, meta.cat)}
    y_of = {(problem, int(g)): float(grade) for problem, g, grade in zip(meta.prompt_id, meta.g, meta.y1)}
    t_N = points.t.values.astype(int)
    values = {k: np.full(len(points), np.nan) for k in ("on", "off", "cross A", "cross B", "comparator")}
    stdp = {k: (states[k].astype(np.float32) - xmu_D) / xsd_D for k in ("on", "off")}
    stda = {k: (states["a" + k].astype(np.float32) - amu_D) / asd_D for k in ("on", "off")}
    combos = {
        "on": ("on", "on", "on"), "off": ("off", "off", "off"),
        "cross A": ("on", "off", "on"), "cross B": ("off", "on", "on"),
        "comparator": ("off", "off", "cmp"),
    }

    for problem, ix_N in pd.Series(np.arange(len(points))).groupby(prob_N):
        ix_N = ix_N.values
        allg = sorted(g for (pp, g) in arow if pp == problem)
        ans = [g for g in allg if cat_of.get((problem, g), -1) >= 0]
        if len(ans) < 2:
            continue
        for name, (kp, ka, kr) in combos.items():
            anchors_AD = np.stack([stda[ka][arow[(problem, g)]] for g in ans])
            q_Q = par[kr]
            peer_match = len(q_Q) in (7, 8)
            if peer_match:
                peer_readout = Readout.from_peer_checkpoint(q_Q)
            for row in ix_N:
                if rows_N[row] < 0:
                    continue
                i = int(tries_N[row])
                # Development positions may differ across responses. Competition positions share a token grid.
                peers = [
                    peer for peer in ix_N
                    if int(tries_N[peer]) != i
                    and cat_of.get((problem, int(tries_N[peer])), -1) >= 0
                    and rows_N[peer] >= 0
                    and (t_N[peer] == t_N[row] if which == "comp"
                         else abs(t_N[peer] - t_N[row]) <= 128)
                ]
                if which == "old":
                    peers = _nearest(peers, tries_N, t_N, row)
                if not peers:
                    continue
                oth = [k for k, g in enumerate(ans) if g != i]
                if len(oth) < 2:
                    continue
                point_D = stdp[kp][rows_N[row]]
                refs_AD = anchors_AD[oth]
                categories_A = np.array([cat_of[(problem, ans[k])] for k in oth])
                grades_A = np.array([y_of[(problem, ans[k])] for k in oth])
                if peer_match:
                    peers.sort(key=lambda row: tries_N[row])
                    raw_refs_AD = np.stack([states["a" + ka][arow[(problem, ans[k])]] for k in oth])
                    values[name][row] = _peer_value(
                        states[kp][rows_N[row]], states[kp][rows_N[peers]], raw_refs_AD,
                        (xsd_D, asd_D), categories_A, grades_A, t_N[row], peer_readout, unm)
                    continue
                x_D = point_D - np.mean([stdp[kp][rows_N[peer]] for peer in peers], 0)
                centered_AD = refs_AD - refs_AD.mean(0)
                values[name][row] = _value(
                    centered_AD, x_D, categories_A, grades_A, t_N[row], q_Q, unm,
                    handle if kr == "on" else None, absolute=(point_D, refs_AD),
                )

    _average(values, keys_N, t_N)
    return values


def _nearest(peers, tries_N, t_N, row):
    best = {}
    for peer in peers:
        g = int(tries_N[peer])
        if g not in best or abs(t_N[peer] - t_N[row]) < abs(t_N[best[g]] - t_N[row]):
            best[g] = peer
    return list(best.values())


def _average(values, keys_N, t_N):
    """At each finite point t, average finite values in (t - 768, t] of its try. A missing point stays missing."""
    for k in ("on", "off"):
        averaged_N = np.full(len(t_N), np.nan)
        for _, ix_N in pd.Series(np.arange(len(t_N))).groupby(keys_N):
            ix_N = ix_N.values[np.argsort(t_N[ix_N.values])]
            for row in ix_N:
                window_N = ix_N[
                    (t_N[ix_N] <= t_N[row]) & (t_N[ix_N] > t_N[row] - 768)
                    & np.isfinite(values[k][ix_N])
                ]
                if np.isfinite(values[k][row]) and len(window_N):
                    averaged_N[row] = values[k][window_N].mean()
        values[k + ", averaged over 768 tokens"] = averaged_N


def _mismatch(point_D, refs_AD, categories_A, cands, handle):
    x_D = point_D - np.asarray(handle["point_centre"])
    bank_AD = refs_AD - np.asarray(handle["reference_centre"])
    unit_D = x_D / np.maximum(np.linalg.norm(x_D), 1e-12)
    unit_AD = bank_AD / np.maximum(np.linalg.norm(bank_AD, axis=1, keepdims=True), 1e-12)
    cosine_A = unit_AD @ unit_D
    return 1 - max(cosine_A[categories_A == c].mean() for c in cands)


@torch.no_grad()
def _peer_value(point_D, peers_ND, refs_AD, spreads, categories_A, grades_A, t, readout, unmatched):
    """Weight mean grades by forecast answer probabilities, using unmatched for the grade of an unrepresented answer."""
    membership_CA = np.unique(categories_A)[:, None] == categories_A
    point, peers, refs, xsd, asd = (torch.as_tensor(a, dtype=torch.float32)
                                    for a in (point_D, peers_ND, refs_AD, *spreads))
    score_C, count_C, miss = peer_scores(point, peers, refs, (xsd, asd), torch.from_numpy(membership_CA))
    position = score_C.new_tensor([math.log1p(t / STEP)])
    logits = readout.logits(score_C[None], count_C[None], position, unseen_cos=miss[None])
    grades_C = [grades_A[mask_A].mean() for mask_A in membership_CA]
    return float(logits[0].softmax(0).numpy() @ np.append(grades_C, unmatched))


def _value(centered_AD, x_D, categories_A, grades_A, t, q_Q, unm, handle=None, absolute=None):
    """Return the expected grade from centred state similarities and the prior grade for an unmatched answer."""
    if len(q_Q) in (7, 8):
        cosine_A = peer_cosines(torch.as_tensor(x_D), torch.as_tensor(centered_AD)).numpy()
    else:
        cosine_A = (centered_AD @ x_D) / (np.linalg.norm(centered_AD, axis=1) * np.linalg.norm(x_D) + 1e-9)
    cands = sorted(set(categories_A))
    u = np.log1p(t / 256)
    scores_C = np.array([cosine_A[categories_A == cc].mean() for cc in cands])
    count_C = np.array([(categories_A == cc).sum() for cc in cands], float)
    grade_C = np.array([grades_A[categories_A == cc].mean() for cc in cands])

    unseen = None
    if handle is not None:
        if handle.get("kind") == "match":
            feature = _mismatch(*absolute, categories_A, cands, handle)
        else:
            direction_D = np.asarray(handle["direction"], np.float32)
            feature = float(x_D @ direction_D / (np.linalg.norm(x_D) * np.linalg.norm(direction_D) + 1e-9))
        unseen = (np.asarray(handle["unseen"]), feature)
    logits_C = Readout.numpy_logits(q_Q, scores_C, count_C, u, unseen)
    probability_C = np.exp(logits_C - logits_C.max())
    probability_C /= probability_C.sum()
    return float(probability_C[:-1] @ grade_C + probability_C[-1] * unm)


def _summary(points, values, which):
    """Let d be the change in sampled correctness rate and p the predicted credit. 'true change variance' averages
    the product of changes from the first four and remaining continuations. If the halves independently estimate the
    same endpoint values without bias, this estimates mean squared true change, including any nonzero mean change.
    'raw size gain' is mean(2*d*p - p²), the reduction in squared error over predicting zero.
    'rescaled share' divides that gain by the estimated mean squared change after fitting a scale for p on the
    other fold of problems. The size ratio is sqrt(mean(p²) / estimated mean squared change). Both ratios need
    a positive denominator. ci95 gives the 2.5th and 97.5th percentiles of 1,000 whole-problem bootstrap draws."""
    prob_N = points.prompt_id.values
    y_N = points.v.values
    grades_NC = np.stack(points.v_out.values) == 1
    y_a_N, y_b_N = grades_NC[:, :4].mean(1), grades_NC[:, 4:].mean(1)
    probs_P = np.unique(prob_N)
    problem_index_N = np.searchsorted(probs_P, prob_N)
    draws_RP = _bootstrap(probs_P)
    folds_N = (np.random.default_rng(0).permutation(len(probs_P)) % 2)[problem_index_N]
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    out = {"points": int(len(points)), "valued by every method": int(finite_N.sum())}
    for step, lab, a_S, b_S, bins in _span_groups(points, finite_N, which):
        res = {}
        for kname, mask_S in bins:
            a_valid_S, b_valid_S = a_S[mask_S], b_S[mask_S]
            dy_S = y_N[b_valid_S] - y_N[a_valid_S]
            d_a_S = y_a_N[b_valid_S] - y_a_N[a_valid_S]
            d_b_S = y_b_N[b_valid_S] - y_b_N[a_valid_S]
            mp = float((d_a_S * d_b_S).mean())
            cell = {
                "spans": int(mask_S.sum()),
                "problems": int(len(set(prob_N[a_valid_S]))),
                "true change variance": round(mp, 5),
            }
            per = {}
            for nm, v_N in values.items():
                rk = change_score(v_N, y_N, prob_N, a_valid_S, b_valid_S)
                per[nm] = rk[2]
                rho_P = np.array([rk[2].get(pp, (0.0, 0))[0] for pp in probs_P])
                count_P = np.array([rk[2].get(pp, (0.0, 0))[1] for pp in probs_P], float)
                dp_S = v_N[b_valid_S] - v_N[a_valid_S]
                gain_S = _rescaled_gain(dy_S, dp_S, folds_N[a_valid_S])
                cell[nm] = {
                    "rank": round(rk[0], 4),
                    "ci95": _q95(
                        (rho_P[draws_RP] * count_P[draws_RP]).sum(1)
                        / np.maximum(count_P[draws_RP].sum(1), 1)
                    ),
                    "raw size gain": round(float((2 * dy_S * dp_S - dp_S ** 2).mean()), 5),
                    "rescaled share (diagnostic)":
                        round(float(gain_S.mean() / mp), 4) if mp > 0 else None,
                    "change size / true change size":
                        round(float(np.sqrt((dp_S ** 2).mean() / mp)), 4) if mp > 0 else None,
                }
                if step == 1:
                    cell[nm].update(_jitter(v_N, a_S, b_S, mask_S))
            for method_a, method_b in (
                ("on", "off"), ("cross A", "off"), ("cross B", "off"),
                ("on", "comparator"),
                ("on, averaged over 768 tokens", "off, averaged over 768 tokens"),
            ):
                cell[f"{method_a} minus {method_b}"] = _comparison(
                    per[method_a], per[method_b], probs_P, draws_RP,
                    empty={"mean": None, "shared_problems": 0},
                )
            res[kname] = cell
            print(
                f"== {which} {lab} | {kname} ({cell['spans']} spans): "
                + "  ".join(f"{nm} {cell[nm]['rank']:+.3f}" for nm in values)
                + f" | on minus off {cell['on minus off']}", flush=True,
            )
        out[lab] = res
    return out


def pair(a_values_npz, b_values_npz, out_json, key_a="on", key_b=None):
    """Compare two value columns on comp. Both files must match its (try ID, token position) rows in order.
    Use finite endpoints from both columns and resample whole problems together for the rank difference.
    By default both columns are 'on'. A single key selects the same column from both files."""
    fa, fb, out_json = Path(a_values_npz), Path(b_values_npz), Path(out_json)
    key = key_a
    key_b = key if key_b is None else key_b
    points = comp_points()
    with np.load(fa, allow_pickle=True) as za, np.load(fb, allow_pickle=True) as zb:
        keys_N, t_N = points.trace_id.values.astype(str), points.t.values
        for z in (za, zb):
            assert (z["keys"].astype(str) == keys_N).all()
            assert (z["t"] == t_N).all()
        values_a_N, values_b_N = za[key].astype(float), zb[key_b].astype(float)
    y_N, prob_N = points.v.values, points.prompt_id.values
    grades_NC = np.stack(points.v_out.values) == 1
    y_a_N, y_b_N = grades_NC[:, :4].mean(1), grades_NC[:, 4:].mean(1)
    probs_P = np.unique(prob_N)
    draws_RP = _bootstrap(probs_P)
    finite_N = np.isfinite(values_a_N) & np.isfinite(values_b_N)
    out = {"A": str(fa), "B": str(fb), "value A": key, "value B": key_b}
    for step, lab, a_S, b_S, bins in _span_groups(points, finite_N, "comp"):
        res = {}
        for k, mask_S in bins:
            a_valid_S, b_valid_S = a_S[mask_S], b_S[mask_S]
            mp = float((
                (y_a_N[b_valid_S] - y_a_N[a_valid_S])
                * (y_b_N[b_valid_S] - y_b_N[a_valid_S])
            ).mean())
            cell = {"spans": int(mask_S.sum()), "problems": int(len(set(prob_N[a_valid_S])))}
            per = {}
            for nm, v_N in (("A", values_a_N), ("B", values_b_N)):
                rk = change_score(v_N, y_N, prob_N, a_valid_S, b_valid_S)
                per[nm] = rk[2]
                dp_S = v_N[b_valid_S] - v_N[a_valid_S]
                cell[nm] = {
                    "rank": round(rk[0], 4),
                    "change size / true change size":
                        round(float(np.sqrt((dp_S ** 2).mean() / mp)), 4) if mp > 0 else None,
                }
                if step == 1:
                    cell[nm].update(_jitter(v_N, a_S, b_S, mask_S))
            cell["A minus B"] = _comparison(
                per["A"], per["B"], probs_P, draws_RP, empty={"mean": None},
            )
            res[k] = cell
            print(
                f"== {lab} | {k}: A {cell['A']['rank']:+.4f} B {cell['B']['rank']:+.4f} "
                f"| A minus B {cell['A minus B']}", flush=True,
            )
        out[lab] = res
    out_json.write_text(json.dumps(out, indent=1))



def _span_groups(points, finite_N, which):
    """On comp, pair sorted rows one or four scored positions apart within a try. These span 256 or 1,024 tokens
    on a complete grid. Missing grid points can make them longer. Require finite values from every compared method
    at both endpoints. Old-set endpoints are four positions apart and must fall at or before T1. Bin by distance to the
    first answer at the span's end, or by whether the span crosses or follows it. Keep bins with at least ten spans."""
    t_N = points.t.values.astype(int)
    span_sets = (
        [(4, "1,024-token spans"), (1, "256-token spans")]
        if which == "comp" else [(4, "spans of every fourth point")]
    )
    for step, label in span_sets:
        a_S, b_S = spans(points, step)
        if which == "old":
            keep_S = (t_N[a_S] <= points.T1.values[a_S]) & (t_N[b_S] <= points.T1.values[b_S])
            a_S, b_S = a_S[keep_S], b_S[keep_S]
        valid_S = finite_N[a_S] & finite_N[b_S]
        kind_S = kind_of(t_N[a_S], t_N[b_S], points["first"].values[a_S])
        bins = []
        for name in BINS + ["all spans"]:
            mask_S = valid_S & ((kind_S == name) if name in BINS else True)
            if mask_S.sum() >= 10:
                bins.append((name, mask_S))
        yield step, label, a_S, b_S, bins


def _bootstrap(probs_P):
    return np.random.default_rng(0).integers(len(probs_P), size=(1000, len(probs_P)))


def _comparison(per_a, per_b, probs_P, draws_RP, empty):
    difference, delta_R, count = paired_shared(per_a, per_b, probs_P, draws_RP)
    if count == 0:
        return empty
    return {"mean": round(difference, 4), "ci95": _q95(delta_R), "shared_problems": count}


def _rescaled_gain(dy_S, dp_S, folds_S):
    gain_S = np.zeros(len(dp_S))
    for k_ in (0, 1):
        train_S, test_S = folds_S != k_, folds_S == k_
        s_ = float((dy_S[train_S] * dp_S[train_S]).sum() / max(float((dp_S[train_S] ** 2).sum()), 1e-12))
        gain_S[test_S] = 2 * dy_S[test_S] * s_ * dp_S[test_S] - (s_ * dp_S[test_S]) ** 2
    return gain_S


def _jitter(v_N, a_S, b_S, mask_S):
    start = {int(row): i for i, row in enumerate(a_S)}
    first_S = np.array([
        i for i in np.flatnonzero(mask_S)
        if int(b_S[i]) in start and mask_S[start[int(b_S[i])]]
    ], int)
    second_S = np.array([start[int(b_S[i])] for i in first_S], int)
    if len(first_S) <= 10:
        return {}
    delta_S = v_N[b_S] - v_N[a_S]
    return {
        "jitter (consecutive-change correlation)":
            round(float(np.corrcoef(delta_S[first_S], delta_S[second_S])[0, 1]), 4),
    }


def _q95(samples_R):
    return [
        round(float(np.percentile(samples_R, 2.5)), 4),
        round(float(np.percentile(samples_R, 97.5)), 4),
    ]


def _point_problem(task):
    return str(task.key).rsplit("-", 1)[0]


def _extract_tasks(which, problems, limit):
    points, references = tasks(which)
    if limit is not None:
        points = points[:limit]
    if problems is not None:
        selected = set(list(dict.fromkeys(map(_point_problem, points)))[:problems])
        points = [task for task in points if _point_problem(task) in selected]
    if limit is not None or problems is not None:
        selected = set(map(_point_problem, points))
        references = [task for task in references if task.key[0] in selected]
    return points, references


def _state_pairs(encoder, prompt, response, positions, stream, stream_prompt, cue_mode):
    """Yield (adapted, adapter off) cue states in position order. Both reads advance through identical token
    slices. A request for only the final reference reads the response up to that position in one slice."""
    off = encoder.extend(prompt, None)
    on = encoder.extend(prompt, None, stream=stream_prompt) if stream else off
    previous = 0
    for t in positions:
        if t > previous:
            tokens = response[previous:t]
            off = encoder.extend(tokens, off)
            on = encoder.extend(tokens, on, stream=True) if stream else off
            previous = t
        adapted_D = encoder.branch(on, adapter=cue_mode).cpu().numpy()
        released_D = encoder.branch(off, adapter="off").cpu().numpy()
        yield adapted_D, released_D


def _extract_rows(encoder, requests, placements, references):
    keys, adapted, released = [], [], []
    for task in requests:
        positions = [task.position] if references else task.positions
        pairs = _state_pairs(encoder, task.prompt_ids, task.response_ids, positions, *placements)
        for position, (on_D, off_D) in zip(positions, pairs):
            keys.append(task.key if references else (str(task.key), position))
            adapted.append(on_D)
            released.append(off_D)
    return keys, adapted, released


@torch.no_grad()
def extract(which, checkpoint, folder, problems=None, limit=None, precision="bfloat16"):
    """Return the path of this rank's states_<set>_<rank>.npz. keys and ts identify each prefix by try and token
    count. on and off hold its float32 cue states with the adapter on and off. akeys_p and akeys_g identify each
    reference by problem and try index. aon and aoff hold its end states. precision names the forward arithmetic.
    kernels identifies its settings. Each rank overwrites its own shard. Reject extra ranks before any write
    because scoring reads every numbered shard. --limit caps prefix tries before --problems selects problems.
    Keep all reference requests for the selected problems."""
    if precision not in ("bfloat16", "float32"):
        raise ValueError(f"unknown extraction precision {precision!r}")
    if precision == "float32" and kernels.FAST:
        raise ValueError("float32 extraction requires standard kernels. Unset FLA_DIR to disable the bfloat16 table.")
    if precision == "float32" and any(find_spec(pkg) for pkg in ("fla", "causal_conv1d")):
        raise ValueError("float32 extraction requires a Python path without fla or causal_conv1d")

    from .encoder import Encoder
    import torch.distributed as dist

    folder = Path(folder)
    count = int(os.environ.get("WORLD_SIZE", "1"))
    stale = [path for rank, path in _shards(folder, which) if rank >= count]
    if stale:
        raise FileExistsError(f"{folder} holds {len(stale)} {which} shards of a run with more than {count} ranks")
    local = int(os.environ.get("LOCAL_RANK", "0")) % torch.cuda.device_count()
    torch.cuda.set_device(local)
    distributed = count > 1
    if distributed:  # NCCL requires a separate GPU for each local rank.
        dist.init_process_group("gloo" if count > torch.cuda.device_count() else "nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
    start = time.monotonic()

    saved = torch.load(checkpoint, weights_only=False, map_location="cpu")
    recipe = saved.get("args", {})
    stream = saved.get("stream") is not None
    r = saved["lora"][0][0].shape[0]
    stream_rank = saved["stream"][0][0].shape[0] if stream else r
    encoder = Encoder(r=r, alpha=r, stream_rank=stream_rank, stream=stream, dev=f"cuda:{local}")
    encoder.load_state_dict(saved)
    del saved
    if precision == "float32":
        # Casting after loading preserves the stored weight values for the precision comparison.
        encoder.model.float()
    placements = (stream, stream and bool(recipe.get("stream_prompt", 1)),
                  "both" if stream and recipe.get("stream_cue", 0) else "cue")
    if limit is None and os.environ.get("EVAL_LIMIT"):
        limit = int(os.environ["EVAL_LIMIT"])
    pts, refs = _extract_tasks(which, problems, limit)
    keys, on, off = _extract_rows(encoder, pts[rank::world], placements, False)
    anchors, aon, aoff = _extract_rows(encoder, refs[rank::world], placements, True)

    width = encoder.model.config.get_text_config().hidden_size
    def matrix(rows):
        return np.asarray(rows, dtype=np.float32).reshape(-1, width)

    kernels.verify()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"states_{which}_{rank}.npz"
    np.savez(path, precision=precision, kernels=np.array(kernels.fingerprint()),
             keys=np.array([k for k, _ in keys], dtype=object),
             ts=np.array([t for _, t in keys], dtype=int), on=matrix(on), off=matrix(off),
             akeys_p=np.array([p for p, _ in anchors], dtype=object),
             akeys_g=np.array([g for _, g in anchors], dtype=int), aon=matrix(aon), aoff=matrix(aoff))
    elapsed = (time.monotonic() - start) / 60
    print(f"[extract {which} {rank}] {len(keys)} points, {len(anchors)} references, {elapsed:.1f} min")
    if distributed:
        dist.barrier()
        dist.destroy_process_group()
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    extraction = modes.add_parser("extract")
    extraction.add_argument("which", choices=("comp", "old"))
    extraction.add_argument("checkpoint", type=Path)
    extraction.add_argument("folder", type=Path)
    extraction.add_argument("--problems", type=int)
    extraction.add_argument("--limit", type=int)
    extraction.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16",
                            help="Forward precision of the entire reader. Float32 requires standard kernels.")
    scoring = modes.add_parser("score")
    scoring.add_argument("which", choices=("comp", "old"))
    scoring.add_argument("folder", type=Path)
    scoring.add_argument("readout0", type=Path)
    scoring.add_argument("ck", type=Path)
    scoring.add_argument("out_json", type=Path)

    pairing = modes.add_parser("pair")
    pairing.add_argument("a_values_npz", type=Path)
    pairing.add_argument("b_values_npz", type=Path)
    pairing.add_argument("out_json", type=Path)
    pairing.add_argument("key_a", nargs="?", default="on")
    pairing.add_argument("key_b", nargs="?", default=None)
    args = vars(parser.parse_args(argv))
    mode = args.pop("mode")
    return {"score": score, "pair": pair, "extract": extract}[mode](**args)


if __name__ == "__main__":
    main()
