"""Test how predicted changes in the chance of a correct answer rank against changes measured from continuations.
Each span connects two scored positions of a sampled response.
"""
from early_credit_score import score


def record(name, probabilities, first=100):
    """Build one response with the given number of successes in each identical four-draw half at each position."""
    points = []
    for t, successes in enumerate(probabilities):
        half = [1] * successes + [0] * (4 - successes)
        points.append(dict(
            t=t, kind="paragraph",
            draws=[
                dict(index=i, half=int(i >= 4), seed=i, outcome=x, length=1, finish_reason="stop")
                for i, x in enumerate(half + half)
            ]
        ))
    return dict(prompt_id=name, try_index=0, token_hash=name, complete=True,
                first_box_start=first, first_written_start=first, answer_paragraph_start=first,
                config=dict(draws=8, rule="paragraph", include_empty=True),
                prefixes=points, stretches=[dict(start=t, end=t+1, line_end=t+1, kind="paragraph")
                                           for t in range(len(points)-1)])


def test_control_uses_common_starts_with_width_and_early_limits():
    r = record("a", [0, 1, 4, 2], first=6)
    r["stretches"][1]["line_end"] = 3
    result = score([r], config=dict(bootstrap=8, control_tolerance=.25))
    assert result["cells"]["matched_paragraph_single_stretches"]["geometry_coverage"] == {"2": 1}
    assert result["cells"]["matched_line_single_stretches"]["geometry_coverage"] == {"2": 1}
