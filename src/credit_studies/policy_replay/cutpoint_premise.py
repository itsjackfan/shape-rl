"""Test whether low-probability tokens mark changes in the chance of a correct answer on development problems.
Print a JSON report using independent continuation samples to estimate squared changes.

A cutpoint precedes a token the frozen policy emits with probability below 0.9 at temperature one. V is the chance
of finishing correctly from the prefix within the token cap. Q is that chance with the next token fixed. Each has
eight draws. The Q bank covers the emitted token and two alternatives. "three_action_variance" weights them equally.
"covered_policy_variance" weights them by their probabilities normalized over those three actions.
"emitted_step_squared" estimates (Q(emitted) - V)^2 by multiplying independent four-draw estimates of the difference.

For a span [a,b), "cuts" counts cut tokens in a dense replay. "proxy" infers their count from just the two edges.
The JSON reports both counts against the product of the two half-sample value changes, which can be negative on an
individual span. Pointwise 95% intervals resample whole problems.

Usage: python -m credit_studies.policy_replay.cutpoint_premise [--bootstrap DRAWS] [--seed SEED]

N points, A actions, M draws, P problems, R bootstrap draws.
"""
import argparse
import json
from math import ceil
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from credit.data import A_ROOT, CF, score_points


LOG_CUT = np.log(0.9)
WIDTH = 1024
WINDOWS = 3
SEED = 20261127
CHOICE = ("three_action_variance", "covered_policy_variance", "emitted_step_squared")


def development():
    points, meta = score_points("old")
    fields = ["prompt_id", "trace_id", "t", "kind", "entropy", "action_logprobs",
              "trace_len", "prompt_len", "logprob_prev", "q_out"]
    index = pd.read_parquet(CF / "index.parquet", columns=fields)
    branch = index.loc[points.row].reset_index(drop=True)
    keys = ["prompt_id", "trace_id", "t", "kind"]
    pd.testing.assert_frame_equal(points[keys], branch[keys], check_dtype=False)
    points = points.join(branch.drop(columns=keys))
    points = points.merge(meta[["prompt_id", "g", "cat"]], on=["prompt_id", "g"],
                          validate="many_to_one", how="left")
    if points.duplicated(["trace_id", "t"]).any() or points.cat.isna().any():
        raise ValueError("Repeated point or missing development answer metadata")
    return points.sort_values(["trace_id", "t"]).reset_index(drop=True)


def choice_terms(v_NM, q_NAM, lp_NA):
    """Cross-products of independent draw halves estimate population second moments."""
    if q_NAM.shape != (len(v_NM), 3, 8) or v_NM.shape[1] != 8:
        raise ValueError("Expected 8 V draws and 8 per emitted token and two alternatives")
    if not np.isin(v_NM, [-1, 0, 1]).all() or not np.isin(q_NAM, [-1, 0, 1]).all():
        raise ValueError("Unknown rollout outcome code")
    va, vb = [(x == 1).mean(-1) for x in np.split(v_NM, 2, axis=-1)]
    qa, qb = [(x == 1).mean(-1) for x in np.split(q_NAM, 2, axis=-1)]
    prob = np.exp(lp_NA)
    mass = prob.sum(1)
    weights = prob / mass[:, None]
    uniform = ((qa - qa.mean(1, keepdims=True)) * (qb - qb.mean(1, keepdims=True))).mean(1)
    da = qa - (weights * qa).sum(1, keepdims=True)
    db = qb - (weights * qb).sum(1, keepdims=True)
    return dict(va=va, vb=vb, emitted_p=prob[:, 0], covered_mass=mass,
                three_action_variance=uniform, covered_policy_variance=(weights * da * db).sum(1),
                emitted_step_squared=(qa[:, 0] - va) * (qb[:, 0] - vb))


def measured_points(points):
    v = np.stack(points.v_out)
    lp = np.stack(points.action_logprobs)
    q = np.stack(points.q_out).reshape(len(v), lp.shape[1], v.shape[1])
    points = points.assign(**choice_terms(v, q, lp))
    by_try = points.groupby("trace_id")
    nh = points.kind.eq("entropy").groupby(points.trace_id).transform("sum")
    nr = by_try.t.transform("size") - nh
    population = points.trace_len - 2
    # Condition on the eight selected high-entropy points. The uniform sample
    # then represents every remaining eligible token, including other high-entropy ones.
    census = population == nr + nh
    complete = census | ((nh == 8) & (nr == 8))
    weight = np.where(points.kind.eq("entropy"), 1., (population - nh) / nr.clip(lower=1))
    return points.assign(weight=np.where(complete, weight, np.nan),
                         cut=lp[:, 0] < LOG_CUT, v_truncated=(v == -1).mean(1),
                         q_truncated=(q == -1).mean((1, 2)))


def bench_logprobs():
    folder = A_ROOT.parent / "surprise"
    with np.load(folder / "trace_bench_0.npz", allow_pickle=False) as archive:
        ids, lengths, values = archive["key"], archive["n_tok"], archive["lp"]
    if len(set(ids)) != len(ids) or lengths.sum() != len(values):
        raise ValueError("Invalid development trace archive")
    return dict(zip(ids, np.split(values, lengths.cumsum()[:-1]), strict=True))


def trace_geometry(group, lp):
    """State t has read [0,t). The two observed edge tokens in [a,b) are a and b-1."""
    t = group.t.to_numpy()
    if len(lp) != group.trace_len.iat[0] or not np.isfinite(lp).all():
        raise ValueError(f"Incomplete teacher-forced trace {group.trace_id.iat[0]}")
    cut = lp.astype(np.float64) < LOG_CUT
    prefix = np.r_[0, np.cumsum(cut)]
    length = np.diff(t)
    left, right = group.cut.to_numpy()[:-1], (group.logprob_prev.to_numpy() < LOG_CUT)[1:]
    edge_rate = (left.astype(float) + right) / 2
    da, db = np.diff(group.va), np.diff(group.vb)
    first = group["first"].iat[0]
    answered = group.cat.iat[0] >= 0 and np.isfinite(first)
    early_end = int(min(first - WIDTH - 1, group.T1.iat[0])) if answered else 0
    early = t[1:] <= early_end
    spans = pd.DataFrame(dict(prompt_id=group.prompt_id.iat[0], trace_id=group.trace_id.iat[0],
                              length=length, cuts=np.diff(prefix[t]), proxy=length * edge_rate,
                              squared=da * db, early=early,
                              abs_lower=(np.sign(da)*db + np.sign(db)*da) / 2,
                              abs_upper=np.abs((da+db)/2)))
    # A threshold crossing can differ between generation and replay at either edge of a span.
    saved = np.log(group.emitted_p.to_numpy())
    mismatch = cut[t] != group.cut.to_numpy()
    replay = dict(eligible_tokens=len(cut)-2, eligible_cuts=int(cut[1:-1].sum()),
                  measured=len(t), flipped=int(mismatch.sum()), previous_flipped=int(
                      (cut[t-1] != (group.logprob_prev.to_numpy() < LOG_CUT)).sum()),
                  lp_abs_error=float(np.abs(lp[t].astype(float) - saved).sum()),
                  early_tokens=max(0, early_end), early_cuts=int(prefix[max(0, early_end)]))
    return spans, replay


class ProblemBootstrap:
    """Pool weighted observations, then resample whole problems with the same draws throughout."""

    def __init__(self, ids, reps, seed):
        self.ids = pd.Index(pd.unique(ids))
        n = len(self.ids)
        rng = np.random.default_rng(seed)
        self.weights = np.vstack([np.ones(n), rng.multinomial(n, np.full(n, 1/n), size=reps)])

    def totals(self, frame, columns):
        sums = frame.groupby("prompt_id")[columns].sum().reindex(self.ids, fill_value=0)
        return self.weights @ sums.to_numpy(dtype=float)

    def means(self, frame, columns, weight=None):
        w = np.ones(len(frame)) if weight is None else frame[weight].to_numpy()
        values = frame[columns].mul(w, axis=0).assign(weight_sum=w, prompt_id=frame.prompt_id)
        totals = self.totals(values, [*columns, "weight_sum"])
        with np.errstate(divide="ignore", invalid="ignore"):
            result = totals[:, :-1] / totals[:, -1:]
        return dict(zip(columns, result.T))


def interval(series):
    finite = np.isfinite(series[1:])
    ci = np.quantile(series[1:][finite], [.025, .975]).tolist() if finite.any() else None
    return dict(estimate=float(series[0]) if np.isfinite(series[0]) else None,
                ci95=ci, defined_resamples=int(finite.sum()))


def describe(boot, frame, columns, weight=None):
    means = boot.means(frame, columns, weight)
    return dict(rows=len(frame), problems=frame.prompt_id.nunique(),
                **{name: interval(value) for name, value in means.items()})


def point_report(points, boot):
    cols = [*CHOICE, "covered_mass", "v_truncated", "q_truncated"]
    by_kind = {k: g for k, g in points.groupby("kind")}
    report = {k: describe(boot, g, cols) for k, g in by_kind.items()}
    high, random = (boot.means(by_kind[k], cols) for k in ("entropy", "random"))
    report["entropy_minus_random"] = {k: interval(high[k] - random[k]) for k in CHOICE}
    complete = points.dropna(subset=["weight"]).copy()
    report["incomplete_sampling_tries_excluded_from_token_estimates"] = (
        points.trace_id.nunique() - complete.trace_id.nunique())
    for field, edges in [("emitted_p", [0, .5, .9, .99, np.inf]),
                         ("entropy", [0, .1, .5, 1., np.inf])]:
        bins = pd.cut(complete[field], edges, right=False)
        report[field + "_bins"] = {str(k): describe(boot, g, cols, "weight")
                         for k, g in complete.groupby(bins, observed=False)}
    for name in CHOICE:
        complete["cut_variance"] = complete.cut * complete[name]
        means = boot.means(complete, [name, "cut_variance", "cut"], "weight")
        denominator = interval(means[name])
        positive = denominator["ci95"] and denominator["ci95"][0] > 0 and means[name][0] > 0
        share = np.full_like(means[name], np.nan)
        if positive:
            np.divide(means["cut_variance"], means[name], out=share, where=means[name] != 0)
        report[name + "_concentration"] = dict(total_mean=denominator, token_share=interval(means["cut"]),
                variance_share=interval(share), excess_over_token_share=interval(share - means["cut"]))
    # One half of E[(Q_i-Q_j)^2] over two independent policy actions. All pairs
    # inside the measured set contribute mass^2 * conditional variance. Every
    # remaining squared difference lies in [0,1]. These generally loose bounds
    # do not assume the two alternative actions represent the missing tail.
    complete["covered_pair_term"] = complete.covered_mass**2 * complete.covered_policy_variance
    complete["missing_pair_bound"] = .5 * (1 - complete.covered_mass**2).clip(lower=0)
    for cut, group in complete.groupby("cut"):
        report[f"policy_pair_terms_cut_{bool(cut)}"] = describe(
            boot, group, ["covered_pair_term", "missing_pair_bound"], "weight")
    return report


def slopes(spans, fields, boot):
    """Within-try linear slopes of signed cross-products. Units: 100 tokens or 10 cutpoints."""
    scales = dict(length=100, cuts=10, proxy=10, squared=1)
    cols = [*fields, "squared"]
    raw = spans[cols] / pd.Series({f: scales[f] for f in cols})
    within = raw - raw.groupby(spans.trace_id).transform("mean")
    x = within[fields].to_numpy()
    per_row = x[:, :, None] * within.to_numpy()[:, None, :]
    stats = pd.DataFrame(per_row.reshape(len(spans), len(fields)*len(cols)), index=spans.index)
    totals = boot.totals(stats.assign(prompt_id=spans.prompt_id), list(stats))
    matrices = totals.reshape(-1, len(fields), len(cols))
    gram = matrices[:, :, :-1]
    good = np.linalg.matrix_rank(gram) == len(fields)
    beta = np.full((len(gram), len(fields)), np.nan)
    beta[good] = np.linalg.solve(gram[good], matrices[good, :, -1:])[:, :, 0]
    return {f: interval(series) for f, series in zip(fields, beta.T)}


def span_report(spans, boot):
    cols = ["squared", "abs_lower", "abs_upper", "length", "cuts", "proxy"]
    result = describe(boot, spans, cols)
    for field, bounds in [
        ("length", [1, 64, 256, 768, 1281, np.inf]),
        ("cuts", [0, 1, 5, 20, 100, np.inf]),
        ("proxy", [0, 1, 5, 20, 100, np.inf])
    ]:
        bins = pd.cut(spans[field], bounds, right=False)
        result[field + "_bins"] = {
            str(k): describe(boot, g, cols) for k, g in spans.groupby(bins, observed=False)
        }

        median = spans[field].median()
        below = boot.means(spans[spans[field] <= median], ["abs_lower", "abs_upper", "squared"])
        above = boot.means(spans[spans[field] > median], ["abs_lower", "abs_upper", "squared"])
        result[field + "_above_minus_at_or_below_median"] = dict(
            median=float(median) if np.isfinite(median) else None,
            abs_difference_lower=interval(above["abs_lower"] - below["abs_upper"]),
            abs_difference_upper=interval(above["abs_upper"] - below["abs_lower"]),
            squared_difference=interval(above["squared"] - below["squared"]))

    fits = [["length"], ["cuts"], ["proxy"], ["length", "cuts"], ["length", "proxy"]]
    result["within_try_slopes"] = {"+".join(f): slopes(spans, f, boot) for f in fits}
    return result


def window_candidates(group, tolerance):
    """Choose at most one end per measured start using positions alone."""
    g = group.reset_index(drop=True)
    t = g.t.to_numpy()
    ends = np.flatnonzero((t <= g.T1.iat[0]) & (g["first"].iat[0] - t > WIDTH))
    rows = []
    for a, start in enumerate(t):
        later = ends[ends > a]
        if not len(later):
            continue
        b = later[np.argmin(np.abs(t[later] - start - WIDTH))]
        length = t[b] - start
        if abs(length - WIDTH) > tolerance:
            continue
        gap = int(g["first"].iat[0] - t[b])
        # Calibrate from measured windows of similar length and answer distance.
        cell = (int(np.log2(length)), int(np.log2(gap)))
        rows.append((cell, bool(g.cut.iat[a]), g.kind.iat[a] == "random",
                     g.va.iat[b] - g.va.iat[a], g.vb.iat[b] - g.vb.iat[a]))
    return rows


def paired_ranks(rows, rng):
    """Match windows by length and answer distance. A random start can also be a low-probability token."""
    pairs = []
    for cell in sorted({r[0] for r in rows}):
        block = [r for r in rows if r[0] == cell]
        cut = [r[3:] for r in block if r[1]]
        blind = [r[3:] for r in block if r[2]]
        n = min(len(cut), len(blind))
        pairs.extend(zip(rng.permutation(cut)[:n], rng.permutation(blind)[:n]))
    if len(pairs) < WINDOWS:
        return None
    selected = np.asarray(pairs)[rng.choice(len(pairs), WINDOWS, replace=False)]
    return split_ranks(selected)


def split_ranks(selected):
    """Return one split-half Spearman per arm on that arm's signed changes."""
    ranks = rankdata(selected, axis=0)
    centered = ranks - ranks.mean(axis=0)
    norms = np.linalg.norm(centered, axis=0)
    if (norms == 0).any():
        return (np.nan, np.nan)
    u = centered / norms
    return tuple((u[:, :, 0] * u[:, :, 1]).sum(0))


def blind_calibration(group, rng):
    """Paired SD for two blind sets of three adjacent early stretches on the same try."""
    t = group.t.to_numpy()
    keep = (t[1:] <= group.T1.iat[0]) & (group["first"].iat[0] - t[1:] > WIDTH)
    deltas = np.diff(group[["va", "vb"]].to_numpy(), axis=0)[keep]
    if len(deltas) < 2 * WINDOWS:
        return None
    return split_ranks(rng.permutation(deltas)[:2*WINDOWS].reshape(WINDOWS, 2, 2))


def power_n(sd, difference):
    """Two-sided 5% normal test, 80% power, independent paired problem scores."""
    if not np.isfinite(sd) or sd <= 0 or not np.isfinite(difference) or difference == 0:
        return None
    z = NormalDist().inv_cdf(.975) + NormalDist().inv_cdf(.8)
    return max(2, ceil((z * sd / difference)**2))


def rank_plan(points, boot, seed):
    # Choosing a response before reading labels avoids selecting for agreement between its two sample halves.
    rng = np.random.default_rng(seed)
    tries = points.drop_duplicates("trace_id").sort_values(["prompt_id", "trace_id"])
    chosen = [rng.choice(g.trace_id.to_numpy()) for _, g in tries.groupby("prompt_id")]
    groups = [g for _, g in points[points.trace_id.isin(chosen)].groupby("trace_id")
              if g.cat.iat[0] >= 0 and np.isfinite(g["first"].iat[0])]
    report = {}
    for label, tolerance in [("exact_1024", 0), ("within_256", 256), ("nearest_measured", np.inf),
                             ("blind_adjacent_variance_only", None)]:
        matched = []
        for g in groups:
            scores = (paired_ranks(window_candidates(g, tolerance), rng) if tolerance is not None
                      else blind_calibration(g, rng))
            if scores is not None:
                matched.append((g.prompt_id.iat[0], *scores))
        frame = pd.DataFrame(matched, columns=["prompt_id", "cut", "blind"]).astype(
            {"cut": float, "blind": float})
        paired = frame.dropna().copy()
        paired["difference"] = paired.cut - paired.blind
        sd, difference = paired.difference.std(), paired.difference.mean()
        # A few scored problems give unstable or even zero empirical variance.
        # Preserve those contrasts and their support, but do not size a study from them.
        planning_sd = sd if len(paired) >= 20 else np.nan
        n = power_n(planning_sd, difference) if tolerance is not None else None
        targets = [.05, .094, .10, .20]
        report[label] = dict(
            matched_problems=len(frame), scored_problems=len(paired), nominated_problems=len(chosen),
            rank=describe(boot, paired, ["cut", "blind", "difference"]),
            sd=float(sd) if np.isfinite(sd) else None, scored_n_at_observed_difference=n,
            nominated_n_at_development_yield=ceil(n * len(chosen)/len(paired)) if n else None,
            scored_n_by_assumed_rank_gap={str(d): power_n(planning_sd, d) for d in targets})
    # A paired Spearman difference is in [-2,2]; SD <= 2. This sensitivity
    # stays defined if sparse points cannot identify a paired rank contrast.
    report["conservative_scored_n_by_assumed_rank_gap"] = {str(d): power_n(2, d) for d in targets}
    return report


def partition_cost(tries, boot):
    """Partition the eligible prefix, including its end. Adjacent windows share that endpoint."""
    early = tries[tries.early_tokens > 0].copy()
    if early.empty:
        return {"answered_tries_with_early_tokens": 0}
    spacing = WIDTH * early.early_cuts.sum() / early.early_tokens.sum()
    matched_k = max(1, round(spacing))
    data = {"fixed_1024": np.ceil(early.early_tokens / WIDTH).astype(int)}
    # Use the actual last cut position. The remainder needs an end measurement
    # even when the last full group of k cuts ends before the prefix ends.
    for k in {5, matched_k}:
        data[f"every_{k}_cuts"] = early.early_cuts // k + (
            (early.early_cuts == 0) | (early.early_cuts % k != 0) | ~early.last_early_token_cut)
    windows = early.assign(**data)
    return dict(early_tries=len(early), density_matched_k=matched_k,
                mean_windows_per_eligible_try=describe(boot, windows, list(data)),
                suffix_draws_if_measuring_all_endpoints_at_8={
                    name: int(8*(s.sum()+len(s))) for name, s in data.items()})


def analyze(points, archive, reps, seed):
    points = measured_points(points)
    boot = ProblemBootstrap(points.prompt_id, reps, seed)
    spans, traces = [], []
    for trace, group in points.groupby("trace_id", sort=False):
        lp = archive[trace]
        block, counts = trace_geometry(group, lp)
        end = counts["early_tokens"]
        counts["last_early_token_cut"] = end > 0 and float(lp[end-1]) < LOG_CUT
        counts["prompt_id"] = group.prompt_id.iat[0]
        spans.append(block)
        traces.append(counts)
    spans, traces = pd.concat(spans, ignore_index=True), pd.DataFrame(traces)
    totals = boot.totals(traces, ["eligible_cuts", "eligible_tokens"])
    return dict(
        methods=METHODS, seed=seed, problem_bootstraps=reps, problems=len(boot.ids),
        points=len(points), tries=len(traces), adjacent_spans=len(spans),
        replay=dict(eligible_token_share=interval(totals[:, 0] / totals[:, 1]),
                    eligible_response_tokens=int(totals[0, 1]), measured_tokens=int(traces.measured.sum()),
                    current_token_cut_disagreements=int(traces.flipped.sum()),
                    previous_token_cut_disagreements=int(traces.previous_flipped.sum()),
                    mean_abs_emitted_logprob_difference=traces.lp_abs_error.sum()/len(points)),
        points_by_selection=point_report(points, boot),
        all_stretches=span_report(spans, boot), far_pre_answer=span_report(spans[spans.early], boot),
        matched_rank_planning=rank_plan(points, boot, seed), early_partition_cost=partition_cost(traces, boot))


METHODS = {
    "scope":
        "Development score_points('old'). Mixed-pass problems and up to two correct and two incorrect finished tries. "
        "Intervals resample problems, keeping all their points and tries together. Descriptive, pointwise 95% percentiles.",
    "point":
        "Q blocks are emitted token then two highest-ranked admissible alternatives, eight draws each. "
        "V has eight separate draws. Success means grade 1 by the cap. Split each block first four/last four. "
        "Cross-covariance estimates equally weighted variance of the three true Qs. Covered-policy variance "
        "renormalizes their saved probabilities. Emitted-step squared estimates (Q(emitted)-V)^2. "
        "These estimands differ. No outcomes for other actions or all unmeasured tokens.",
    "sampling":
        "Entropy uses top-20 probabilities and a single residual bucket. Up to eight positions from the top "
        "within-try quintile, then eight uniform from all remaining interior positions. Kind contrast uses "
        "observed points. Token curves and concentration weight each selected entropy point once and each "
        "random point by remaining population / random sample size. Restrict to census or complete 8+8 tries. "
        "Report unbounded cross-product estimates; withhold variance shares when total CI reaches zero.",
    "stretch":
        "Adjacent measured states a,b span emitted tokens [a,b). Product of independent half-deltas estimates "
        "squared true change. Eight draws cannot identify mean absolute change without assumptions. "
        "The sign from one half times the other half bounds its mean below in expectation; the absolute pooled "
        "delta bounds it above by Jensen. Each bound has its own sampling interval. Report the identified "
        "absolute-change contrast bounds above versus at/below each pooled sample median, held fixed in the "
        "bootstrap. Opposite moves can cancel. "
        "Within-try linear slopes use mean-centered observations, with length per 100 tokens and counts per 10. "
        "Joint fits estimate conditional linear associations. Adjacent spans share endpoints.",
    "cut_counts":
        "Sparse proxy = length times mean cut indicator of first and last token in [a,b). Endpoint selection "
        "can bias this proxy. Dense count thresholds same-policy teacher-forced float16 log probabilities "
        "from surprise/trace_bench_0.npz; numerical replay can flip boundary cases. No attention saved. "
        "Full vocabulary entropy requires the full softmax. No additional GPU-hours on this development set. "
        "Earlier pass including lens outputs scored 3,048,037 response tokens in 598 seconds on one A100-40GB "
        "(0.166 GPU-hours for timed scoring). Excludes initialization. New tries need a fresh pass.",
    "early_design":
        "Open development tranche. Preselect one try per problem independently of its outcome. Use answered "
        "tries with endpoints before the first box starts and >1024 tokens before the first written answer. "
        "Draw three distinct 1024-token windows per arm on that try. Start just before the emitted cut token. "
        "Choose blind starts uniformly without reading token probabilities; they may coincide with cuts. "
        "Use the same 64-token end-to-answer distance bins in both arms (maximum mismatch 63); exact "
        "distance on the same try would duplicate the window. Within each bin sample uniformly; "
        "drop an unmatched pair before drawing labels. Record exact gap imbalance and geometric eligibility. "
        "Use identical draw budgets and a shared bank per identical endpoint. Primary placement outcome is "
        "within-try Spearman agreement of signed changes from independent continuation halves. Report ties "
        "and paired scoreability. Use the same windows for reader-vs-continuation rank if evaluating readers.",
    "power":
        "One fixed measured development try per problem; choose windows without V/Q. Take the closest measured end "
        "to start+1024 within each tolerance. Pair cut starts to blind random-kind starts, same try, same floor(log2) "
        "length and end-to-answer distance. Random-kind points exclude the eight entropy picks. Allow overlap across "
        "arms. Keep three matched pairs; report common nonflat ranks and yield. Sample size uses paired problem SD, "
        "two-sided 5%, 80% power at observed magnitude or explicit assumed gaps. 0.094 is historical long-minus-short "
        "half-rank agreement (0.115 minus 0.021), only a planning scale. Sparse and relaxed-width calibrations "
        "cannot establish the exact-width rank gain. Also calibrate SD using two random disjoint triplets of "
        "early adjacent spans per nominated try, without attributing that contrast to cutpoints. Withhold sizing "
        "from fewer than 20 scoreable problems or zero SD. Re-estimate variance and yield on the open high-draw tranche. "
        "The proxy uses 4+4 draws. A changed draw budget changes ties and precision.",
    "partition":
        "Every-k advances through the kth emitted cut, ending immediately after that token. Keep the last "
        "partial stretch. Report k=5 and a density-matched k for comparable mean branch budgets. Counts include "
        "one start and one end plus interior boundaries per try. Shared prompt starts could reduce draws further. "
        "Variable width changes target variation, numbers of rankable windows, and the length cue.",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    report = analyze(development(), bench_logprobs(), args.bootstrap, args.seed)
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
