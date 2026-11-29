"""Count development spans with finite predictions at both ends and enough variation to compare ranks.
A span joins two scored positions in one sampled response.

The old set (development problems) pairs each position with the fourth following measured point of the same try.
Both endpoints must be at or before the box start and have finite on and adapter-off values. The yardstick keeps
distance bins with at least ten such spans. "all" pools the retained pre-answer bins. "early" ends more than
1,024 tokens before the first answer mention. "endpoints" counts distinct positions in that subset.

A rank needs at least three spans and varying measured changes in the problem (pooled) or try (within_try).
Constant predictions count as rank zero. Within-try coverage includes a problem if any of its tries qualifies.

N measured endpoints, S spans.
"""
import numpy as np

from credit import evaluate
from credit_studies.yardstick import per_problem


def coverage(points, on_N, off_N):
    """Count shared finite endpoints and spans with defined ranks by problem and within response."""
    finite_N = np.isfinite(on_N) & np.isfinite(off_N)
    (_, label, a_S, b_S, bins), = evaluate._span_groups(points, finite_N, "old")
    before_S = np.zeros(len(a_S), dtype=bool)
    early_S = before_S.copy()
    for name, mask_S in bins:
        if name.startswith("before"):
            before_S |= mask_S
        if name == evaluate.BINS[2]:
            early_S = mask_S

    report = {
        "points": len(points),
        "endpoints_with_value": int(np.isfinite(on_N).sum()),
        "endpoints_on_table_mask": int(finite_N.sum()),
        "omitted_standard_endpoints": int((np.isfinite(off_N) & ~finite_N).sum()),
        "span_construction": label,
        "early_rule": "ends > 1,024 tokens before first answer",
        "bin_rule": "The table retains distance bins with at least 10 finite spans.",
    }
    for subset, mask_S in (("all", before_S), ("early", early_S)):
        starts_S, ends_S = a_S[mask_S], b_S[mask_S]
        change_S = on_N[ends_S] - on_N[starts_S]
        measured_S = points.v.values[ends_S] - points.v.values[starts_S]
        problems_S = points.prompt_id.values[starts_S]
        tries_S = points.trace_id.values[starts_S]
        cell = {
            "spans": int(mask_S.sum()),
            "endpoints": int(len(np.unique(np.concatenate((starts_S, ends_S))))),
        }
        for level, groups_S in (("pooled", None), ("within_try", tries_S)):
            per = per_problem(change_S, measured_S, problems_S, groups_S)
            cell[level] = {
                "rankable_problems": len(per),
                "rankable_spans": sum(count for _, count in per.values()),
            }
        report[subset] = cell
    return report
