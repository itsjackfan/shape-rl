"""Test which spans remain rankable when an endpoint forecast is missing or predictions are constant.
Each span connects scored positions four indices apart in one sampled response.

N scored points.
"""
import numpy as np
import pandas as pd

from credit_studies.intermediate_target.future_value_coverage import coverage


def _points(tries, first):
    return pd.DataFrame([
        dict(trace_id=f"try{j}", prompt_id=f"problem{j // 2}", t=256 * k,
             T1=4096, first=first, v=k ** 2)
        for j in range(tries) for k in range(10)
    ])


def test_coverage_fixed_spans_missing_endpoints_and_constant_prediction():
    points = _points(4, 4096)
    on_N = np.ones(len(points))
    on_N[4] = np.nan
    report = coverage(points, on_N, np.ones(len(points)))
    assert report["endpoints_with_value"] == 39
    assert report["omitted_standard_endpoints"] == 1
    # Removing point 4 drops spans (0, 4) and (4, 8), leaving 22 of the original 24.
    assert report["all"]["spans"] == 22
    assert report["all"]["pooled"] == {"rankable_problems": 2, "rankable_spans": 22}
    assert report["all"]["within_try"] == {"rankable_problems": 2, "rankable_spans": 22}


def test_coverage_strict_early_boundary_and_small_bin_rule():
    points = _points(12, 3072)
    on_N = np.ones(len(points))
    report = coverage(points, on_N, on_N)
    assert report["all"]["spans"] == 72
    assert report["early"]["spans"] == 48
    # With two responses, each distance bin falls below the minimum of ten spans.
    points = _points(2, 3072)
    on_N = np.ones(len(points))
    report = coverage(points, on_N, on_N)
    assert report["all"]["spans"] == 0
    assert report["early"]["pooled"]["rankable_problems"] == 0
