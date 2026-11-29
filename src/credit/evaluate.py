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
from contextlib import ExitStack
from typing import NamedTuple
import json
from pathlib import Path

import numpy as np
import torch

from . import check_reader_args
from .data import comp_points, score_points
from .extract import cue_states, extract, extraction_device, load_checkpoint, state_shards
from .forecast import Forecast, prefix_peers, reference_bank
from .metrics import bootstrap, change_score, comparison, q95, resampled_rank, span_groups


def score(which, folder, readout0, ck, out_json):
    """Supply shards from one extraction checkpoint and score them with its matching readout. The loader checks
    precision, kernel settings, and recorded checkpoint and process identities across shards.
    READOUT0 supplies training statistics, adapter-off
    and comparator coefficients, and the unmatched grade. The checkpoint supplies the adapted readout. Write the span
    summary to OUT_JSON and one value per method or NaN per (try ID, token position) to the sibling .values.npz."""
    readout = torch.load(readout0, weights_only=False)
    checkpoint, digest = load_checkpoint(ck)
    check_reader_args(checkpoint.get("args", {}))
    states = _load_states(folder, which, digest)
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


def _load_states(folder, which, digest):
    with ExitStack() as stack:
        ranked = state_shards(folder, which)
        shards = [stack.enter_context(np.load(path, allow_pickle=True)) for _, path in ranked]
        _check_shards(folder, shards, [rank for rank, _ in ranked], digest)
        return {
            key: np.concatenate([shard[key] for shard in shards])
            for key in ("keys", "ts", "on", "off", "akeys_p", "akeys_g", "aon", "aoff")
        }


def _check_shards(folder, shards, ranks, digest):
    computed_with = {str(z["kernels"]) if "kernels" in z.files else "unrecorded" for z in shards}
    if len(computed_with) > 1:
        raise ValueError(f"{folder}: shards computed with different kernels {sorted(computed_with)}")
    # Assume bfloat16 when a shard has no recorded precision.
    precisions = {str(z["precision"]) if "precision" in z.files else "bfloat16" for z in shards}
    if len(precisions) > 1:
        raise ValueError(f"{folder}: shards computed with different precisions {sorted(precisions)}")
    digests = {str(z['checkpoint_sha256']) if 'checkpoint_sha256' in z.files else None for z in shards}
    worlds = {int(z['world_size']) if 'world_size' in z.files else None for z in shards}
    if digests == worlds == {None}:
        return
    if None in digests or None in worlds:
        raise ValueError(f'{folder}: shards have incomplete extraction provenance')
    if digests != {digest}:
        raise ValueError(f'{folder}: shards and scoring checkpoint have different checkpoint digests')
    if len(worlds) != 1 or sorted(ranks) != list(range(next(iter(worlds)))):
        raise ValueError(f'{folder}: extraction process counts or rank set disagree')


class SavedQuery(NamedTuple):
    """A scored point and the rows selecting its query, peer prefixes, and answer references."""

    point_row: int
    position: int
    prefix_row: int
    peer_rows: np.ndarray
    peer_order: np.ndarray
    reference_rows: list[int]
    categories: np.ndarray
    grades: np.ndarray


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
        first_N = points["first"].to_numpy()
        prefix_N = np.array([self._prefix.get((str(k), t), -1) for k, t in zip(points.trace_id, t_N)])

        for problem, rows in points.groupby("prompt_id", sort=False).indices.items():
            answer = by_problem[problem]
            answered = {g for g, (category, _) in answer.items() if category >= 0}
            end_tries = sorted(g for g in answered if (problem, g) in self._reference)
            first_by_try = dict(zip(try_N[rows], first_N[rows]))
            interiors = defaultdict(dict)
            for i in rows:
                if prefix_N[i] >= 0 and t_N[i] < first_N[i]:
                    interiors[try_N[i]][t_N[i]] = prefix_N[i]
            for i in rows:
                bank = reference_bank(try_N[i], end_tries)
                if prefix_N[i] < 0 or not bank:
                    continue
                active = {g for g in bank if g in first_by_try and t_N[i] < first_by_try[g]}
                peers = prefix_peers(active, interiors, t_N[i], tolerance=128 if which == "old" else 0)
                if not peers:
                    continue
                ref_A = [self._reference[problem, g] for g in bank]
                cats, grades = zip(*(answer[g] for g in bank))
                order = np.argsort(list(peers), kind="stable")
                yield SavedQuery(i, t_N[i], prefix_N[i], np.array(list(peers.values())), order,
                                 ref_A, np.array(cats), np.array(grades))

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
        for query in self._queries(points, meta, which):
            for name, (pk, ak, forecast) in methods.items():
                prefixes = self._states[pk]
                values[name][query.point_row] = forecast(
                    prefixes[query.prefix_row], prefixes[query.peer_rows], self._states[ak][query.reference_rows],
                    query.categories, query.grades, query.position, peer_order=query.peer_order,
                )
        return values


def _summary(points, values, which):
    """Let d be the change in sampled correctness rate and p the predicted credit. 'mean squared true change' averages
    the product of changes from the first four and remaining continuations. If the halves independently estimate the
    same endpoint values without bias, this estimates mean squared true change, including any nonzero mean change.
    'raw size gain' is mean(2*d*p - p²), the reduction in squared error over predicting zero.
    The size ratio is sqrt(mean(p²) / estimated mean squared change) and needs a positive denominator.
    ci95 gives the 2.5th and 97.5th percentiles of 1,000 whole-problem bootstrap draws."""
    prob_N = points.prompt_id.values
    y_N = points.v.values
    grades_NC = np.stack(points.v_out.values) == 1
    y_a_N, y_b_N = grades_NC[:, :4].mean(1), grades_NC[:, 4:].mean(1)
    probs_P = np.unique(prob_N)
    draws_RP = bootstrap(probs_P)
    finite_N = np.all([np.isfinite(v_N) for v_N in values.values()], 0)
    out = {"points": int(len(points)), "valued by every method": int(finite_N.sum())}
    for _, lab, a_S, b_S, bins in span_groups(points, finite_N, which):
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
                "mean squared true change": round(mp, 5),
            }
            per = {}
            for nm, v_N in values.items():
                rank, per[nm] = change_score(v_N, y_N, prob_N, a_valid_S, b_valid_S)
                _, ranks_R = resampled_rank(per[nm], probs_P, draws_RP)
                dp_S = v_N[b_valid_S] - v_N[a_valid_S]
                nonzero_S = dy_S != 0
                sign_S = np.where(dp_S[nonzero_S] == 0, .5,
                                  np.sign(dp_S[nonzero_S]) == np.sign(dy_S[nonzero_S]))
                cell[nm] = {
                    "rank": round(rank, 4),
                    "ci95": q95(ranks_R),
                    "raw size gain": round(float((2 * dy_S * dp_S - dp_S ** 2).mean()), 5),
                    "sign agreement": round(float(sign_S.mean()), 4) if len(sign_S) else None,
                    "sign agreement count": int(nonzero_S.sum()),
                    "change size / true change size":
                        round(float(np.sqrt((dp_S ** 2).mean() / mp)), 4) if mp > 0 else None,
                }
            for method_a, method_b in (
                ("on", "off"), ("cross A", "off"), ("cross B", "off"),
                ("on", "comparator"),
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
    for _, lab, a_S, b_S, bins in span_groups(points, finite_N, "comp"):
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
