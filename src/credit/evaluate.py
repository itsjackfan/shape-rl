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
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import check_reader_args
from .data import comp_points, score_points
from .extract import cue_states, extract, extraction_device, state_shards
from .forecast import Forecast
from .metrics import bootstrap, change_score, comparison, q95, resampled_rank, span_groups


def score(which, folder, readout0, ck, out_json):
    """Supply shards from one extraction checkpoint and score them with its matching readout. The loader checks
    precision and kernel settings for consistency across shards. READOUT0 supplies training statistics, adapter-off
    and comparator coefficients, and the unmatched grade. The checkpoint supplies the adapted readout. Write the span
    summary to OUT_JSON and one value per method or NaN per (try ID, token position) to the sibling .values.npz."""
    readout = torch.load(readout0, weights_only=False)
    checkpoint = torch.load(ck, weights_only=False, map_location="cpu")
    check_reader_args(checkpoint.get("args", {}))
    shards = [np.load(path, allow_pickle=True) for _, path in state_shards(folder, which)]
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
    values = SavedReader(states).values(points, meta, readout, checkpoint, which)
    values_path = str(out_json).replace(".json", "") + ".values.npz"
    np.savez(
        values_path,
        keys=np.asarray(points.trace_id.values, dtype=object),
        t=points.t.values.astype(int),
        **{k.replace(" ", "_").replace(",", ""): v_N for k, v_N in values.items()},
    )
    out = _summary(points, values, which)
    Path(out_json).write_text(json.dumps(out, indent=1))


class SavedReader:
    """Match each scored prefix to the extracted states of other tries on the same problem."""

    def __init__(self, states):
        self._states = {k: states[k].astype(np.float32, copy=False) for k in ("on", "off", "aon", "aoff")}
        self._prefix = {(str(k), int(t)): i for i, (k, t) in enumerate(zip(states["keys"], states["ts"]))}
        self._reference = {(p, int(g)): i for i, (p, g) in enumerate(zip(states["akeys_p"], states["akeys_g"]))}

    def _queries(self, points, meta, which):
        by_problem = defaultdict(dict)
        for p, g, c, y in zip(meta.prompt_id, meta.g, meta.cat, meta.y1):
            by_problem[p][int(g)] = (int(c), float(y))
        t_N, try_N = points.t.to_numpy(int), points.g.to_numpy(int)
        prefix_N = np.array([self._prefix.get((str(k), t), -1) for k, t in zip(points.trace_id, t_N)])

        for problem, rows in points.groupby("prompt_id", sort=False).indices.items():
            answer = by_problem[problem]
            answered = {g for g, (category, _) in answer.items() if category >= 0}
            end_tries = sorted(g for g in answered if (problem, g) in self._reference)
            peer_rows = [i for i in rows if try_N[i] in answered and prefix_N[i] >= 0]
            for i in rows:
                bank = [g for g in end_tries if g != try_N[i]]
                if prefix_N[i] < 0 or len(bank) < 2:
                    continue
                peers = _peer_rows(peer_rows, try_N, t_N, i, which)
                if not peers:
                    continue
                ref_A = [self._reference[problem, g] for g in bank]
                cats, grades = zip(*(answer[g] for g in bank))
                order = np.argsort(try_N[peers], kind="stable")
                yield i, t_N[i], prefix_N[i], prefix_N[peers], order, ref_A, np.array(cats), np.array(grades)

    def values(self, points, meta, readout, checkpoint, which):
        """Score adapted, unadapted, and crossed prefix/reference states on the same eligible rows."""
        stats = {k: np.asarray(readout[k], np.float32) for k in ("xmu", "xsd", "amu", "asd")}
        unmatched = float(readout["unm_grade"])
        on = Forecast(stats, checkpoint["readout"].numpy(), unmatched, checkpoint.get("handle"))
        off = Forecast(stats, np.asarray(readout["params"]), unmatched)
        comparator = Forecast(stats, np.asarray(readout["comparator"]), unmatched)
        methods = {"on": ("on", "aon", on), "off": ("off", "aoff", off),
                   "cross A": ("on", "aoff", on), "cross B": ("off", "aon", on),
                   "comparator": ("off", "aoff", comparator)}
        values = {name: np.full(len(points), np.nan) for name in methods}
        for i, t, query, peers, order, refs, cats, grades in self._queries(points, meta, which):
            for name, (pk, ak, forecast) in methods.items():
                prefixes = self._states[pk]
                values[name][i] = forecast(prefixes[query], prefixes[peers], self._states[ak][refs],
                                           cats, grades, t, peer_order=order)
        _average(values, points.trace_id.to_numpy(), points.t.to_numpy(int))
        return values


def _peer_rows(rows, try_N, t_N, i, which):
    others = [j for j in rows if try_N[j] != try_N[i]]
    if which == "comp":
        return [j for j in others if t_N[j] == t_N[i]]
    nearest = {}
    for j in others:
        distance = abs(t_N[j] - t_N[i])
        previous = nearest.get(try_N[j])
        if distance <= 128 and (previous is None or distance < abs(t_N[previous] - t_N[i])):
            nearest[try_N[j]] = j
    return list(nearest.values())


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
    draws_RP = bootstrap(probs_P)
    folds_N = (np.random.default_rng(0).permutation(len(probs_P)) % 2)[problem_index_N]
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    out = {"points": int(len(points)), "valued by every method": int(finite_N.sum())}
    for step, lab, a_S, b_S, bins in span_groups(points, finite_N, which):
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
                rank, per[nm] = change_score(v_N, y_N, prob_N, a_valid_S, b_valid_S)
                _, ranks_R = resampled_rank(per[nm], probs_P, draws_RP)
                dp_S = v_N[b_valid_S] - v_N[a_valid_S]
                gain_S = _rescaled_gain(dy_S, dp_S, folds_N[a_valid_S])
                cell[nm] = {
                    "rank": round(rank, 4),
                    "ci95": q95(ranks_R),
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
                cell[f"{method_a} minus {method_b}"] = comparison(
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
    draws_RP = bootstrap(probs_P)
    finite_N = np.isfinite(values_a_N) & np.isfinite(values_b_N)
    out = {"A": str(fa), "B": str(fb), "value A": key, "value B": key_b}
    for step, lab, a_S, b_S, bins in span_groups(points, finite_N, "comp"):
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
                rank, per[nm] = change_score(v_N, y_N, prob_N, a_valid_S, b_valid_S)
                dp_S = v_N[b_valid_S] - v_N[a_valid_S]
                cell[nm] = {
                    "rank": round(rank, 4),
                    "change size / true change size":
                        round(float(np.sqrt((dp_S ** 2).mean() / mp)), 4) if mp > 0 else None,
                }
                if step == 1:
                    cell[nm].update(_jitter(v_N, a_S, b_S, mask_S))
            cell["A minus B"] = comparison(
                per["A"], per["B"], probs_P, draws_RP, empty={"mean": None},
            )
            res[k] = cell
            print(
                f"== {lab} | {k}: A {cell['A']['rank']:+.4f} B {cell['B']['rank']:+.4f} "
                f"| A minus B {cell['A minus B']}", flush=True,
            )
        out[lab] = res
    out_json.write_text(json.dumps(out, indent=1))



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    extraction = modes.add_parser("extract")
    extraction.add_argument("which", choices=("comp", "old"))
    extraction.add_argument("checkpoint", type=Path)
    extraction.add_argument("folder", type=Path)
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
