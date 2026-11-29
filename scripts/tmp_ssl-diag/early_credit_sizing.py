"""Use development responses to estimate precision and token cost for ranking changes in answer correctness probability.
For --design P J S N, draw J eligible tries per problem from P problems. Sample S consecutive spans per selected try
and N continuations at each of its S+1 distinct prefixes. Repeat the flag to compare designs. The old set (development
problems) supplies eight measured outcomes per point. Larger draw counts are projections.

The JSON cells report split-half rank agreement and interval widths. availability counts eligible spans on a grid
starting at token 256. distance_cost_bins gives generated tokens per continuation by remaining response length.
designs projects token cost, interval half-width and the effect detectable with 80% power for each comparison.

N points in arrays, S spans, J responses, P problems, M predictors, D continuation splits, R bootstrap samples.

Usage: python scripts/tmp_ssl-diag/early_credit_sizing.py OUTPUT [--design P J S N]
"""
import argparse
import json
from itertools import groupby, product
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from credit.data import A_ROOT, CAP, CF, load_tries, score_points
from credit.evaluate import BINS, kind_of
from old_set_duplicates import reader_ids
from credit_studies.yardstick import saved_values

TAGS = ("ext_spr_s1", "data_half_s1_u900_pinned", "peer_banks_half_s1_u1000", "rate_control_s1")
NAMES = (*TAGS, "ext_spr_s1:off")
PAIRS = [(0, i) for i in (4, 1, 2, 3)]
METRICS = [*NAMES, *(f"{NAMES[a]} minus {NAMES[b]}" for a, b in PAIRS)]
LENGTHS = (512, 1024)
ALL = "all before"
FAR = BINS[2]
ORIGIN = 256
DISTANCES = np.array([0, 512, 1024, 2048, 4096, 8192, 16384])
DESIGNS = [(64, 1, 3, 8), (128, 1, 3, 8), (128, 1, 3, 16), (128, 2, 3, 16),
           (128, 2, 4, 16), (256, 2, 4, 32), (256, 2, 4, 64)]


def longest_chain(rows, t, ends, width, tolerance):
    """Longest connected chain with allowed end positions. Earlier endpoints break equal-length ties."""
    if width == 0:
        end_rows = np.flatnonzero(ends & (np.arange(len(rows)) > 0))
        return rows[end_rows[0]-1:end_rows[-1]+1] if end_rows.size else rows[:0]
    count = np.zeros(len(rows), int)
    parent = np.full(len(rows), -1)
    for j in np.flatnonzero(ends):
        d = t[j] - t[:j]
        candidates = np.flatnonzero(np.abs(d - width) <= tolerance * width)
        if candidates.size:
            i = candidates[np.argmax(count[candidates])]
            count[j], parent[j] = count[i] + 1, i
    j = np.argmax(count)
    chain = [j]
    while parent[j] >= 0:
        j = parent[j]
        chain.append(j)
    return rows[chain[::-1]]


def geometry(points, finite, width, tolerance, cell):
    groups = {}
    lengths = []
    for trace, block in points.groupby("trace_id", sort=False):
        block = block.sort_values("t")
        block = block[finite[block.index] & (block.t <= block.T1) & (block.t <= block["first"])]
        if block.empty:
            continue
        t = block.t.to_numpy()
        ends = kind_of(t, t, block["first"].to_numpy()) == cell if cell != ALL else np.ones(len(t), bool)
        chain = longest_chain(block.index.to_numpy(), t, ends, width, tolerance)
        if len(chain) >= 4:
            groups.setdefault(block.prompt_id.iloc[0], []).append(chain)
            lengths.extend(np.diff(points.t.to_numpy()[chain]))
    return groups, lengths


def sample_groups(groups, quota, rng):
    """With a quota, sample responses uniformly per problem and one consecutive block uniformly per response."""
    result = []
    for problem, tries in enumerate(groups):
        if quota:
            j, s = quota
            tries = [tries[i] for i in rng.choice(len(tries), j, replace=False)]
            starts = [rng.integers(len(chain) - s) for chain in tries]
            tries = [chain[a:a+s+1] for chain, a in zip(tries, starts)]
        result.extend((problem, chain) for chain in tries)
    return result


def eligible_groups(groups, quota):
    j, s = quota or (1, 3)
    enough = [[chain for chain in tries if len(chain) > s] for tries in groups.values()]
    return [tries for tries in enough if len(tries) >= j]


def unit_ranks(changes):
    ranks = rankdata(changes, axis=-1)
    centered = ranks - ranks.mean(-1, keepdims=True)
    return centered / np.maximum(np.linalg.norm(centered, axis=-1, keepdims=True), 1e-20)


def rank_terms(groups, readers_MN, target_N, problems, common_N=None):
    """Average rank correlations across eligible responses per problem, then weight problems by span count."""
    sums_PM = np.zeros((problems, len(readers_MN)))
    tries_P = np.zeros(problems)
    spans_P = np.zeros(problems)
    sorted_groups = sorted(groups, key=lambda item: len(item[1]))
    for length, batch in groupby(sorted_groups, key=lambda item: len(item[1])):
        ids, rows = zip(*batch)
        rows = np.stack(rows)
        dy = np.diff(target_N[rows])
        keep = np.ptp(dy, axis=-1) > 0
        if common_N is not None:
            keep &= np.ptp(np.diff(common_N[rows]), axis=-1) > 0
        p = np.asarray(ids)[keep]
        if not p.size:
            continue
        predictions = np.diff(readers_MN[:, rows[keep]])
        ranks_MJ = np.einsum("mjs,js->mj", unit_ranks(predictions), unit_ranks(dy[keep]))
        np.add.at(sums_PM, p, ranks_MJ.T)
        np.add.at(tries_P, p, 1)
        np.add.at(spans_P, p, length - 1)
    sums_PM *= (spans_P / np.maximum(1, tries_P))[:, None]
    return np.column_stack((sums_PM, spans_P))


def ratios(sums):
    denominator = sums[..., -1:]
    return np.divide(sums[..., :-1], denominator, out=np.full_like(sums[..., :-1], np.nan),
                     where=denominator > 0)


def permuted_outcomes(outcomes, rng):
    order = rng.random(outcomes.shape).argsort(axis=1)
    return np.take_along_axis(outcomes, order, axis=1)


def mean_finite(x):
    x = np.asarray(x)
    return float(x[np.isfinite(x)].mean()) if np.isfinite(x).any() else np.nan


def average_rows(rows):
    counts = np.isfinite(rows).sum(0)
    return np.divide(np.nansum(rows, axis=0), counts, out=np.full(counts.shape, np.nan), where=counts > 0)


def bootstrap_average(terms_DP2, weights_RP):
    """Use the same problem multiplicities for every split, then average their scores."""
    scores = ratios(terms_DP2.sum(1))[..., 0]
    boot_DR = ratios(weights_RP @ terms_DP2)[..., 0]
    boot = average_rows(boot_DR)
    finite = boot[np.isfinite(boot)]
    support = (terms_DP2[..., -1] > 0).sum(1)
    bounds = np.quantile(finite, [.025, .975]) if finite.size and np.any(support >= 2) else [np.nan]*2
    return dict(rank=mean_finite(scores), ci95=bounds, defined_directions=int(np.isfinite(scores).sum()),
                defined_bootstraps=len(finite), mean_scored_problems=support.mean())


def spearman_brown(r4, n):
    if not 0 <= r4 <= 1:
        return np.nan
    k = n / 4
    return k*r4 / (1 + (k-1)*r4)


def reliability(groups, splits, boot, seed, quota=None, ms=(1, 2, 4)):
    p = len(groups)
    if not p:
        return {}
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(p, np.full(p, 1/p), size=boot).astype(float)
    terms = {m: [] for m in ms}
    for outcomes in splits:
        tries = sample_groups(groups, quota, rng)
        for m in ms:
            a, b = outcomes[:, :m].mean(1), outcomes[:, m:2*m].mean(1)
            for x, y in ((a, b), (b, a)):
                terms[m].append(rank_terms(tries, x[None], y, p))
    results = {m: bootstrap_average(np.stack(rows), weights) for m, rows in terms.items()}
    r4 = np.clip(results[4]["rank"], -1, 1)
    predicted = {n: spearman_brown(r4, n) for n in (1, 2, 8, 16, 32, 64)}
    gaps = {m: results[m]["rank"] - predicted[m] for m in ms if m < 4}
    return dict(observed=results, spearman_brown=predicted, observed_minus_prediction=gaps)


def with_pairs(terms):
    diff = np.stack([terms[:, a] - terms[:, b] for a, b in PAIRS], axis=1)
    return np.column_stack((terms[:, :-1], diff, terms[:, -1]))


def fit_width(rows):
    good = [r for r in rows if np.isfinite(r["half_width"])]
    if not good:
        return {}
    p, n, h = np.array([[r[k] for k in ("P", "n", "half_width")] for r in good]).T
    if (h == 0).all() and len(set(p)) >= 2 and len(set(n)) >= 2:
        return dict(zero_surface=True, rmse=0., max_abs_error=0., fitted_cells=len(h))
    positive = h > 0
    X = np.column_stack((np.ones(len(h)), np.log(p), 1/n))
    if not positive.any() or np.linalg.matrix_rank(X[positive]) < 3:
        return {}
    coefs = np.linalg.lstsq(X[positive], np.log(h[positive]), rcond=None)[0]
    error = np.exp(X @ coefs) - h
    return dict(coefficients=coefs, fitted_cells=int(positive.sum()), zero_cells=int((~positive).sum()),
                rmse=sqrt(np.mean(error**2)), max_abs_error=np.abs(error).max())


def predicted_width(fit, p, n):
    if fit.get("zero_surface"):
        return 0.
    if not fit:
        return np.nan
    a, b, c = fit["coefficients"]
    return np.exp(a + b*np.log(p) + c/n)


def precision(groups, splits, readers, boot, seed, quota=None):
    p = len(groups)
    if not p:
        return dict(grid=[], fits={}, expected=[])
    rng = np.random.default_rng(seed)
    sizes = sorted({max(2, round(p*f)) for f in (.25, .5, .75, 1)}) if p >= 2 else []
    widths, supports, scores = {}, {}, {n: [] for n in (2, 4, 8)}
    for outcomes in splits:
        tries = sample_groups(groups, quota, rng)
        order = rng.permutation(p)
        draws = {k: rng.multinomial(k, np.full(k, 1/k), size=boot).astype(float) for k in sizes}
        full = outcomes.mean(1)
        for n in scores:
            y = outcomes[:, :n].mean(1)
            terms = with_pairs(rank_terms(tries, readers, y, p))
            common = rank_terms(tries, readers, y, p, full)
            reference = rank_terms(tries, readers, full, p, y)
            scores[n].append([ratios(terms.sum(0))[:len(readers)], ratios(common.sum(0)),
                              ratios(reference.sum(0)), np.full(len(readers), (terms[:, -1] > 0).sum())])
            for k in sizes:
                selected = terms[order[:k]]
                vals = ratios(draws[k] @ selected)
                valid = vals[np.isfinite(vals[:, 0])]
                support = (selected[:, -1] > 0).sum()
                h = np.full(len(METRICS), np.nan)
                if support >= 2 and len(valid):
                    h = np.diff(np.quantile(valid, [.025, .975], axis=0), axis=0)[0] / 2
                widths.setdefault((k, n), []).append(h)
                supports.setdefault((k, n), []).append((support, len(valid)))

    grid = []
    for (k, n), draws in widths.items():
        half_width = average_rows(np.stack(draws))
        support, resamples = np.mean(supports[k, n], axis=0)
        for name, w in zip(METRICS, half_width):
            grid.append(dict(metric=name, P=k, n=n, half_width=w, mean_scored_problems=support,
                             defined_draws=int(np.isfinite(np.asarray(draws)[:, 0]).sum()),
                             mean_defined_bootstraps=resamples))
    fits = {name: fit_width([r for r in grid if r["metric"] == name]) for name in METRICS}
    expected = []
    full_score = average_rows(np.asarray(scores[8])[:, 0])
    for n, rows in scores.items():
        observed, common, reference, support = average_rows(np.stack(rows))
        paired_change = average_rows(np.asarray(rows)[:, 1] - np.asarray(rows)[:, 2])
        for i, name in enumerate(NAMES):
            expected.append(dict(reader=name, n=n, rank=observed[i], minus_n8=observed[i]-full_score[i],
                                 same_tries_rank=common[i], same_tries_n8=reference[i],
                                 same_tries_minus_n8=paired_change[i], mean_scored_problems=support[i]))
    return dict(grid=grid, fits=fits, expected=expected)


def cost_curve(points):
    index = pd.read_parquet(CF / "index.parquet",
                            columns=["trace_id", "t", "trace_len", "prompt_len", "gen_tokens", "q_out"])
    rows = index.loc[points.row].reset_index(drop=True)
    np.testing.assert_array_equal(rows[["trace_id", "t"]].values, points[["trace_id", "t"]].values)
    continuations = points.v_out.map(len).to_numpy() + rows.q_out.map(len).to_numpy()
    return binned_cost(rows.trace_len - rows.t, rows.gen_tokens, continuations)


def binned_cost(remaining, tokens, continuations):
    frame = pd.DataFrame(dict(bin=np.searchsorted(DISTANCES, remaining, side="right")-1,
                              tokens=tokens, continuations=continuations))
    sums = frame.groupby("bin").sum()
    sums["points"] = frame.groupby("bin").size()
    sums["tokens_per_continuation"] = sums.tokens / sums.continuations
    return sums


def training_tries():
    cache = A_ROOT / "cache_cue"
    ids = reader_ids(cache)["train"]
    columns = ["prompt_id", "g", "source", "cat", "T1"]
    files = sorted(cache.glob("meta_*.parquet"))
    meta = pd.concat([pd.read_parquet(f, columns=columns, filters=[("prompt_id", "in", ids)])
                      for f in files if (cache / f"done_{f.stem.split('_')[1]}").exists()])
    raw = load_tries(ids, set(meta.source))
    rows = [(p, g, length) for p, entry in raw.items() for g, length in enumerate(entry[3])]
    lengths = pd.DataFrame(rows, columns=["prompt_id", "g", "length"])
    written = pd.read_parquet(A_ROOT / "readout/written.parquet", columns=["prompt_id", "g", "t_written"])
    tries = lengths.merge(meta, how="left", on=["prompt_id", "g"], validate="one_to_one")
    tries = tries.merge(written, how="left", on=["prompt_id", "g"], validate="one_to_one")
    return tries, len(ids)


def capacities(tries, width):
    """Count whole spans from the first sampled position. Box-relative cutoffs require an answered response."""
    first = tries.t_written.where(tries.t_written >= 0, tries.T1)
    end = np.minimum(tries.length, CAP)
    def blocks(limit):
        return ((np.minimum(limit, end)-ORIGIN).clip(lower=0).fillna(0) // width).astype(int)
    far_end = np.minimum(tries.T1, first - 1025).where(tries.cat >= 0)
    half = np.minimum(tries.T1, np.floor(first/2)).where(tries.cat >= 0)
    return {FAR: blocks(far_end), "first half of pre-answer tokens": blocks(half),
            "first half of stored response, before any recorded answer":
                blocks(np.minimum(np.floor(end/2), np.minimum(first, tries.T1).where(tries.cat >= 0, end)))}


def availability(tries, counts):
    rows = []
    bins = pd.cut(tries.length, [0, 1024, 2048, 4096, 8192, 16384, np.inf],
                  right=True, include_lowest=True)
    groups = [("all", tries.index), *bins.groupby(bins, observed=True).groups.items()]
    for label, ids in groups:
        c = counts.loc[ids]
        maximum = c.groupby(tries.prompt_id.loc[ids]).max()
        rows.append(dict(response_length=str(label), tries=len(c), problems=len(maximum),
                         stretches_per_try_histogram=c.value_counts().sort_index().to_dict(),
                         try_share_ge2=(c >= 2).mean(), problem_share_ge2=(maximum >= 2).mean(),
                         try_share_ge3=(c >= 3).mean(), problem_share_ge3=(maximum >= 3).mean()))
    return rows


def design_cost(tries, counts, curve, p, j, s, n, width):
    eligible = tries.loc[counts >= s]
    eligible = eligible[eligible.groupby("prompt_id").g.transform("size") >= j]
    problems = eligible.prompt_id.nunique()
    base = dict(pool_problems=tries.prompt_id.nunique(), eligible_pool_problems=problems,
                endpoints_per_try=s+1)
    if not problems:
        return dict(**base, rollout_tokens=np.nan, continuation_tokens=np.nan, total_tokens=np.nan)
    proxy = []
    extrapolated = []
    occupied = curve.index.to_numpy()
    for row in eligible.itertuples():
        k = counts.at[row.Index]
        remaining = row.length - ORIGIN - width*np.arange(k+1)
        bins = np.searchsorted(DISTANCES, remaining, side="right")-1
        closest = occupied[np.abs(bins[:, None] - occupied).argmin(1)]
        cost = curve.tokens_per_continuation.loc[closest].to_numpy()
        blocks = np.lib.stride_tricks.sliding_window_view(cost, s+1)
        proxy.append(blocks.sum(1).mean())
        missing = np.lib.stride_tricks.sliding_window_view(bins != closest, s+1)
        extrapolated.append(missing.mean())
    by_problem = pd.DataFrame(dict(prompt=eligible.prompt_id, cost=proxy, extrapolated=extrapolated))
    means = by_problem.groupby("prompt").mean().mean()
    rollout = p * tries.length.sum() / problems
    continuation = p*j*n*means.cost
    return dict(**base, rollout_tokens=rollout, continuation_tokens=continuation,
                endpoints_using_nearest_bin_share=means.extrapolated, total_tokens=rollout+continuation)


def project(candidates, p, n, metric):
    """Choose the first identifiable width fit in order of geometric match, regardless of estimated precision.
    For half-width h, the detectable effect is h * (1 + z(.8)/z(.975)), where z is the standard normal quantile.
    The latent-scale estimates divide both quantities by the square root of projected rank reliability.
    """
    for source, entry in candidates:
        fit = entry["precision"]["fits"].get(metric)
        if not fit:
            continue
        h = predicted_width(fit, p, n)
        reliability4 = entry["reliability"]["observed"][4]["rank"]
        r = spearman_brown(np.clip(reliability4, -1, 1), n)
        scale = sqrt(r) if r > 0 else np.nan
        z = NormalDist().inv_cdf
        mde = h*(1 + z(.8)/z(.975))
        return dict(calibration=source, calibration_problems=entry["problems"],
                    observed_scale_half_width=h, observed_scale_mde80=mde,
                    assumed_rank_reliability=r, latent_scale_half_width=h/scale, latent_scale_mde80=mde/scale)
    return dict(calibration=None, calibration_problems=0, observed_scale_half_width=np.nan,
                observed_scale_mde80=np.nan, assumed_rank_reliability=np.nan,
                latent_scale_half_width=np.nan, latent_scale_mde80=np.nan)


def measure(points, readers, args):
    y = np.stack(points.v_out) == 1
    rng = np.random.default_rng(args.seed)
    splits = [permuted_outcomes(y, rng) for _ in range(max(args.splits, args.draws))]
    finite = np.isfinite(readers).all(0) & points.answered.to_numpy()
    quotas = sorted({(j, s) for _, j, s, _ in args.design})
    cases = [("adjacent", 0, 0), *((f"{w} exact", w, 0) for w in LENGTHS),
             *((f"{w} within 25 percent", w, .25) for w in LENGTHS)]
    output = {}
    for name, w, tol in cases:
        for cell in (ALL, *BINS[:3]):
            # Include responses without a boxed answer when estimating agreement across continuation splits.
            groups, lengths = geometry(points, np.ones(len(points), bool), w, tol, cell)
            result = dict(problems=len(groups), tries=sum(map(len, groups.values())),
                          width_min_median_max=np.quantile(lengths, [0, .5, 1]) if lengths else [],
                          reliability=reliability(list(groups.values()), splits[:args.splits],
                                                  args.bootstrap, args.seed))
            output[name, cell, None] = result
            if cell != FAR:
                continue
            shared, _ = geometry(points, finite, w, tol, cell)
            for quota in (None, *quotas):
                pool = eligible_groups(shared, quota)
                key = (name, cell, quota)
                result = output.setdefault(key, {})
                result["reader_support"] = dict(problems=len(pool), tries=sum(map(len, pool)))
                result["paired_reliability"] = reliability(pool, splits[:args.splits], args.bootstrap,
                                                            args.seed, quota, ms=(4,))
                result["precision"] = precision(pool, splits[:args.draws], readers, args.bootstrap,
                                                args.seed, quota)
    return output


def calibration(measured, width, quota):
    for q in (quota, None):
        for name in (f"{width} exact", f"{width} within 25 percent", "adjacent"):
            entry = measured[name, FAR, q]
            label = f"{name}; " + (f"{q[0]} tries x {q[1]} stretches" if q else "natural development counts")
            yield label, dict(problems=entry["reader_support"]["problems"], precision=entry["precision"],
                              reliability=entry["paired_reliability"])


ASSUMPTIONS = {
    "rank": "Spearman correlation of endpoint value changes inside a try, with average ranks for ties. "
            "Use three or more stretches with nonconstant measured change. A constant reader scores zero. "
            "Average eligible tries equally in each problem, then weight problems by eligible stretches.",
    "geometry":
        "Use one longest connected disjoint chain per try and distance cell, breaking ties by earliest "
        "end then earliest predecessor. Adjacent joins successive observed eligible points. All endpoints "
        "satisfy t <= corrected T1 and t <= first, as in the old yardstick. Distance is first minus end. "
        "Far reader analyses require an answered try and finite values from every named read at both endpoints. "
        "Measured starts may be off the prospective 256-token-origin grid. "
        "The yardstick can use the try end when no first answer was recorded.",
    "reliability": "Independently permute the eight outcomes at each point. Reuse that permutation whenever the "
                   "point is a shared endpoint. Average the two directional yardstick ranks over random splits. "
                   "One bootstrap multiplicity vector applies to all splits of a problem. The interval reflects "
                   "problem sampling conditional on the eight stored outcomes. Omit undefined scores, report support.",
    "extrapolation": "Spearman-Brown treats each half rank as a parallel measurement of a common latent rank, "
                     "with independent equal-variance continuation noise decaying as 1/n. Ties, shared endpoints "
                     "and changing rank eligibility can break this approximation. Negative split agreement gives "
                     "no classical reliability projection. Only n <= 8 was measured.",
    "precision": "Uniformly permute geometrically eligible problems without replacement per outer draw. Use "
                 "nested subsets of approximately 25%, 50%, 75%, and 100%. Subsample 2, 4, 8 outcomes without "
                 "replacement per point. Both readers share points, tries, outcomes, problems and resamples. "
                 "Average half the 2.5-to-97.5 percentile width across draws. Exclude empty bootstrap samples "
                 "and outer draws with fewer than two scoring problems from width estimates.",
    "fit": "Fit log(half-width) = a + b log(P) + c/n by unweighted least squares over positive mean widths. "
           "Report in-grid root mean squared and maximum absolute error in rank units, including zero cells. "
           "An entirely zero surface is reported separately. Missing means the surface was unidentifiable. "
           "The plateau at large n and the power in P are extrapolation assumptions. Errors are in-sample.",
    "attenuation": "Expected scores average over draws for each fixed reader. The same-tries comparison at n "
                   "and 8 retains only tries with variable measured changes under both measurements. "
                   "The eight-outcome reference also contains noise.",
    "design": "P counts recruited problems with at least J geometrically eligible tries. Choose J eligible tries "
              "uniformly without replacement inside each problem, and one uniform block of S consecutive early "
              "stretches per selected try. Retain tied-label tries in the sampling frame. Transfer the paired "
              "development variance to independent new problems with the same recruitment and scoring mix.",
    "calibration": "For each contrast use the first identifiable fit: exact width, then within 25%, then adjacent "
                   "measured points, all with the requested J and S. If none is estimable, repeat with natural "
                   "development counts and assume no precision change from J and S. The source is named per row. "
                   "Transferring a proxy assumes comparable rank noise, reader differences and problem heterogeneity.",
    "resolution": "Observed-scale MDE80 is the expected score difference detectable with approximately 80% power "
                  "at a two-sided 5% level under a normal equal-SE alternative. Half-width uses 1.96 SE. "
                  "Latent scale divides each by sqrt(projected label reliability), assuming the same classical "
                  "attenuation for both readers and unchanged eligible population. No multiplicity correction.",
    "availability":
        "All eight stored tries of the eligible reader-training problems form the proxy pool. "
        "Raw lengths define the length strata. Grid starts at token 256 and stops at the stored cap. "
        "For answered tries use pool's first written answer, falling back to T1, and stop at T1. "
        "Unanswered or missing answer metadata contributes zero to box-relative capacity. "
        "Half-response counts also include unanswered tries. Problem shares within a length bin use "
        "problems having a try in that bin. Availability measures geometry before label ties or missing reads.",
    "cost": "Use development point rows only. trace_len and t are response-relative. gen_tokens covers v_out and "
            "q_out, so the pooled tokens per generation assumes equal mean lengths for value and action-conditioned "
            "continuations at the same remaining distance. Use left-closed distance bins, borrowing the nearest "
            "occupied bin by index when empty. A block shares endpoints and measures S+1 points. Average over all "
            "eligible block starts and tries within each eligible pool problem, then over problems. Full-try cost "
            "assumes eight generated tries per screened problem, retaining every qualifying problem until P; "
            "expected token costs include rejected problems. Exclude prompt processing, grading and reader inference.",
}
SELECTION = {
    "Uniform problems from the intended source":
        "Equal inclusion probabilities preserve that source distribution.",
    "Fixed source quotas":
        "They change the source mix unless the quotas or analysis weights reproduce the target mix.",
    "Filter by correctness, answer diversity or pass rate":
        "These rules select problems and tries by realized difficulty and can change the rank.",
    "Uniform eligible tries and blocks":
        "Conditional on the stated eligible population and grid, the draw does not favor a reader or outcome.",
    "Require J long, answered tries with S stretches":
        "This defines a length- and answer-conditioned population. Its rank need not transfer to all problems.",
    "Require finite predictions from all readers":
        "This preserves pairing but can select tries with better reference coverage.",
    "Choose points by reader value, uncertainty or measured change":
        "This selects on a predictor or its label and changes the ordering task.",
    "Use a fixed token grid":
        "It does not use scores or grades. The grid origin and distance rule still define which parts of a try are represented.",
    "Choose only variable measured changes":
        "The yardstick requires this to define a rank. Eligibility changes with n and can favor easier-to-order tries.",
    "Choose continuation indices uniformly before grading":
        "Exchangeable continuations preserve the sampling law. Optional stopping on observed grades can change it.",
    "Use development values or training-pool lengths as proxies":
        "Reader tuning and pool recruitment can change performance or yield on new problems.",
}


def json_value(x):
    if isinstance(x, dict):
        return {str(k): json_value(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [json_value(v) for v in x]
    if isinstance(x, (float, np.floating)) and not np.isfinite(x):
        return None
    return x.item() if isinstance(x, np.generic) else x


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="development sizing JSON")
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--splits", type=int, default=64)
    parser.add_argument("--draws", type=int, default=24)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--design", nargs=4, action="append", type=int, metavar=("P", "J", "S", "N"))
    args = parser.parse_args()
    args.design = args.design or DESIGNS
    if any(p < 2 or j < 1 or s < 3 or n < 1 for p, j, s, n in args.design):
        parser.error("a design needs P >= 2, J >= 1, S >= 3 and n >= 1")

    points, meta = score_points("old")
    keys = ["prompt_id", "g"]
    categories = meta.set_index(keys).cat.reindex(pd.MultiIndex.from_frame(points[keys]))
    points = points.assign(answered=categories.to_numpy() >= 0)

    folder = A_ROOT / "adapter/eval_iter"
    files = [f"{folder}/{tag.split(':')[0]}/score_old.values.npz" for tag in NAMES]
    readers = np.stack([saved_values(f"{path}:{mode}", points.trace_id.to_numpy(str), points.t.to_numpy())
                        for path, mode in zip(files, ["on"]*len(TAGS) + ["off"])])
    measured = measure(points, readers, args)
    curve = cost_curve(points)

    tries, requested = training_tries()
    capacities_by_length = {w: capacities(tries, w) for w in LENGTHS}
    available = [dict(width=w, early=rule, by_length=availability(tries, counts))
                 for w, rules in capacities_by_length.items() for rule, counts in rules.items()]

    designs = []
    for (p, j, s, n), w in product(args.design, LENGTHS):
        costs = design_cost(tries, capacities_by_length[w][FAR], curve, p, j, s, n, w)
        for metric in METRICS[len(NAMES):len(NAMES)+2]:
            estimate = project(calibration(measured, w, (j, s)), p, n, metric)
            designs.append(dict(P=p, tries=j, stretches=s, n=n, width=w, contrast=metric, **estimate, **costs))

    cells = [dict(length_rule=name, distance=cell, quota=quota, **v)
             for (name, cell, quota), v in measured.items()]
    report = dict(dataset="old", points=len(points), measured_problems=points.prompt_id.nunique(),
                  outcome_count_per_point=points.v_out.map(len).value_counts().to_dict(),
                  training_problem_ids_requested=requested, stored_training_problems=tries.prompt_id.nunique(),
                  inputs=dict(values=dict(zip(NAMES, files)), index=str(CF / "index.parquet"),
                              training_cache=str(A_ROOT / "cache_cue")),
                  source_lines=dict(development="src/credit/data.py::score_points", pool="src/credit/data.py::pool",
                                    tries="src/credit/data.py::load_tries", distance="src/credit/evaluate.py::kind_of",
                                    rank="src/credit_studies/yardstick.py::per_problem",
                                    disjoint="src/credit_studies/span_change/step_correction_error.py::chain_spans",
                                    tokens="src/shape_rl/rollout.py::branch_chunk"),
                  seed=args.seed, splits=args.splits, draws=args.draws, bootstrap=args.bootstrap,
                  assumptions=ASSUMPTIONS, selection=SELECTION, cells=cells, availability=available,
                  distance_cost_bins=curve.assign(lower_inclusive=DISTANCES[curve.index]).to_dict("records"),
                  cost_bin_edges=DISTANCES, designs=designs)

    args.output.write_text(json.dumps(json_value(report), indent=1, allow_nan=False) + "\n")
    columns = ["P", "tries", "stretches", "n", "width", "contrast", "calibration", "observed_scale_half_width",
               "latent_scale_mde80", "eligible_pool_problems", "total_tokens"]
    print(pd.DataFrame(designs)[columns].to_string(index=False, na_rep="unavailable", float_format="%.4g"))


if __name__ == "__main__":
    main()
