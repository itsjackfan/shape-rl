"""Report how spacing between scored positions changes the share of token credit assigned before the answer.
Credit is the change in success probability estimated from sampled continuations.

For each try (one sampled response), start at the problem's mean first-answer grade and end at the try's grade.
Interior values are fractions of eight last-box continuations that finish correctly. A span of width w with
value change d contributes (w/E) |d|/(s + 0.0001) absolute mass, where E is active length and s is the sample
standard deviation of first-answer grades. Flat groups contribute zero. Each try has unit sequence weight.
All subsets divide by total mass, including direct transitions from group mean to reward with no interior read.

"early" ends strictly more than 1,024 tokens before the box starts. "before_mention" uses the first written answer
instead. Both exclude the initial and terminal spans. The printed table compares changes from two four-draw halves
by within-try rank and pooled correlation r. The projected eight-draw reliability is 2r/(1+r). Paired differences
from the 1,024-token spacing use the same problem resamples as the individual columns.

Usage: python -m credit_studies.policy_replay.credit_share_by_width [--outputs DIR]

N points, C continuation draws, S spans, P problems, R bootstrap draws.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


OUTPUTS = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs")
WIDTHS = (256, 512, 1024, 2048)


def development(root):
    """Join measured token positions to sampled continuations by response identity and token offset."""
    bench = root / "ssl-diag/anscat"
    points = pd.read_parquet(bench / "bench/bench_points.parquet").query("row >= 0").copy()
    columns = ["trace_id", "t", "prompt_id", "sample_idx", "v_out"]
    index = pd.read_parquet(root / "cf-data/full/index.parquet", columns=columns)
    selected = index.iloc[points.row].set_axis(points.index)
    keys = ["trace_id", "t"]
    if not points[keys].equals(selected[keys]) or points.duplicated(keys).any():
        raise ValueError("Point order or identity mismatch")
    points = selected.rename(columns={"sample_idx": "g"}).sort_values(keys)
    grades_NC = np.stack(points.v_out)
    if grades_NC.shape != (len(points), 8) or not np.isin(grades_NC, [-1, 0, 1]).all():
        raise ValueError("Expected eight scored endings per point")
    half_a, half_b = np.split(grades_NC == 1, 2, axis=1)
    points["a"], points["b"] = half_a.mean(axis=1), half_b.mean(axis=1)

    group = ["prompt_id", "g"]
    meta = pd.read_parquet(bench / "bench/bench_meta.parquet").set_index(group)
    flags = pd.read_parquet(bench / "flags.parquet").query("where == 'bench'").set_index(group)
    if not (flags.ans_old == flags.ans_new).all():
        raise ValueError("A box correction requires regrading")
    meta.loc[flags.index, ["T1", "E"]] = flags[["T1_new", "E_new"]].to_numpy()
    peers = meta.groupby(level="prompt_id").y1
    if meta.index.has_duplicates or not peers.count().eq(8).all():
        raise ValueError("Expected eight first-answer grades per group")
    meta["mean"], meta["std"] = peers.transform("mean"), peers.transform("std")
    meta = meta[["T1", "E", "has_box", "y1", "mean", "std"]]
    panel = points.join(meta, on=group, validate="many_to_one")
    mentions = pd.read_parquet(bench / "readout/bench_first.parquet").set_index("trace_id")
    panel = panel.join(mentions["first"].rename("mention"), on="trace_id", validate="many_to_one")
    if panel.isna().any().any():
        raise ValueError("Missing point or try metadata")
    sizes = panel.groupby("trace_id").size()
    if not sizes.eq(16).all():
        raise ValueError("Expected 16 measured positions per try")
    return panel


def stretches(trace, width):
    """Use the first measured position at least width tokens past each accepted position, stopping before the answer."""
    row = trace.iloc[0]
    start, end = int(row.T1), int(row.E)
    if not 0 <= start <= end or end <= 0:
        raise ValueError("Invalid box or loss end")
    cuts, previous = [], 0
    for point in trace.itertuples():
        if point.t >= start or row["std"] == 0:
            break
        if point.t >= previous + width:
            cuts.append((point.t, point.a, point.b))
            previous = point.t

    edges, a, b = np.array([(0, row["mean"], row["mean"]), *cuts,
                            (end, row.y1, row.y1)], dtype=float).T
    lengths = np.diff(edges)
    da, db = np.diff(a), np.diff(b)
    delta = (da + db) / 2
    scale = 1 / (row["std"] + 1e-4) if row["std"] else 0.
    exposure = lengths / end * scale
    mass = exposure * np.abs(delta)
    # Orient each held-out change with the other half. Opposite signs subtract mass.
    replicated = exposure * (np.sign(da) * db + np.sign(db) * da) / 2
    interior = (edges[:-1] > 0) & (edges[1:] < end)
    early = interior & (start - edges[1:] > 1024)
    before_mention = interior & (row.mention - edges[1:] > 1024)
    return pd.DataFrame(dict(problem=row.prompt_id, trace=row.trace_id, length=lengths,
                             interior=interior, early=early, before_mention=before_mention,
                             mass=mass, replicated=replicated, a=da, b=db))


def rank_rows(frame):
    """Equal weight per try with at least two increments and both rankings defined."""
    rows = []
    for (problem, _), trace in frame.groupby(["problem", "trace"], sort=False):
        if len(trace) < 2:
            continue
        a, b = trace.a.to_numpy(), trace.b.to_numpy()
        defined = bool(np.ptp(a) and np.ptp(b))
        rho = np.corrcoef(rankdata(a), rankdata(b))[0, 1] if defined else 0.
        rows.append((problem, 1, int(defined), rho))
    return pd.DataFrame(rows, columns=["problem", "eligible", "defined", "rho"]).groupby("problem").sum()


def metrics(totals):
    count, sx, sy, xx, yy, xy, interior, replicated, total, rank, defined = totals.T
    with np.errstate(invalid="ignore", divide="ignore"):
        r = (xy - sx * sy / count) / np.sqrt((xx - sx**2 / count) * (yy - sy**2 / count))
        return np.column_stack((100 * interior / total, rank / defined, r,
                                2 * r / (1 + r), 100 * replicated / total))


def cell(frame, subset, draws_RP):
    """Divide the subset’s credit mass by the mass of all spans, including direct transitions to the final reward."""
    total = frame.groupby("problem").mass.sum().rename("total")
    spans = frame.loc[frame[subset]]
    moments = spans.assign(count=1, xx=spans.a**2, yy=spans.b**2, xy=spans.a * spans.b)
    columns = ["count", "a", "b", "xx", "yy", "xy", "mass", "replicated"]
    by_problem = moments.groupby("problem")[columns].sum()
    ranks = rank_rows(spans)
    totals = pd.concat([by_problem, total, ranks[["rho", "defined"]]], axis=1)
    totals = totals.reindex(total.index).fillna(0).to_numpy(float)
    estimate = metrics(totals.sum(axis=0, keepdims=True))[0]
    bootstrap = metrics(draws_RP @ totals)
    counts = (spans.trace.nunique(), len(spans), int(ranks.defined.sum()), int(ranks.eligible.sum()))
    spacing = spans.length.quantile([.25, .5, .75]).to_numpy()
    return counts, spacing, estimate, bootstrap


def intervals(estimate, bootstrap):
    cells = []
    for value, replicates in zip(estimate, bootstrap.T):
        finite = replicates[np.isfinite(replicates)]
        if not np.isfinite(value) or not len(finite):
            cells.append("undefined")
            continue
        lo, hi = np.quantile(finite, [.025, .975])
        cells.append(f"{value:.3f} [{lo:.3f}, {hi:.3f}]")
    return " | ".join(cells)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", type=Path, default=OUTPUTS)
    args = parser.parse_args()
    panel = development(args.outputs)
    traces = list(panel.groupby("trace_id", sort=False))
    problems = panel.prompt_id.nunique()
    draws_RP = np.random.default_rng(0).multinomial(problems, np.full(problems, 1 / problems), size=2000)
    print(f"{len(traces)} measured tries, {problems} problems, "
          f"{panel.loc[panel['std'].eq(0), 'trace_id'].nunique()} flat-group tries, "
          f"{panel.loc[~panel.has_box, 'trace_id'].nunique()} boxless tries")
    print("target | subset | tries, stretches, defined ranks, eligible ranks | width Q1/median/Q3 | "
          "mass % | within-try Spearman | pooled Pearson | projected eight-draw reliability | "
          "cross-half signed mass %")
    results = {}
    for width in WIDTHS:
        frame = pd.concat([stretches(trace, width) for _, trace in traces], ignore_index=True)
        for subset in ("interior", "early", "before_mention"):
            counts, spacing, estimate, bootstrap = cell(frame, subset, draws_RP)
            results[width, subset] = estimate, bootstrap
            print(width, subset, counts, spacing, intervals(estimate, bootstrap), sep=" | ")

    print("Paired differences from target 1024 in the same column order (mass in percentage points)")
    for (width, subset), (estimate, bootstrap) in results.items():
        if width != 1024:
            ref, ref_boot = results[1024, subset]
            print(width, subset, intervals(estimate - ref, bootstrap - ref_boot), sep=" | ")


if __name__ == "__main__":
    main()
