"""Test boxed-answer rewards and per-response advantages."""
import torch
import pytest

from shape_rl.advantage import AdvantageEstimator, ZeroAdvantage
from shape_rl.rewards import Correctness

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_correctness_finished_only():
    reward = Correctness(TINY)
    eos = next(iter(reward.stops))
    completions = [[{"role": "assistant", "content": c}] for c in ["so \\boxed{\\frac{1}{2}}", "\\boxed{3}", "so \\boxed{\\frac{1}{2}}"]]
    # The third response contains the correct answer but ends without a stop token.
    ids = [[1, 2, eos], [1, eos], [1, 2, 3]]
    assert reward(completions, answer=["0.5", "4", "0.5"], completion_ids=ids) == [1.0, 0.0, 0.0]


def test_zero_estimator_shapes():
    rewards_N = torch.rand(12)
    adv = ZeroAdvantage()(rewards_N, 4, slice(4, 8), {})
    assert isinstance(ZeroAdvantage(), AdvantageEstimator) and adv.shape == (4,) and (adv == 0).all()


@pytest.mark.parametrize("argument, expected", [
    (r"a < \frac{3}{4}", 1.0),
    (r"a \le \frac{3}{4}", 0.0),
    (r"a \le 0", 0.0),
    (r"a > \frac{3}{4}", 0.0),
])
def test_interval_reference_accepts_only_equivalent_inequality(argument, expected):
    from shape_rl.rewards import first_grade

    assert first_grade(r"\left(-\infty, \frac{3}{4}\right)", argument) == expected


def test_complete_answer_list_requires_all_values():
    from shape_rl.rewards import first_grade

    assert first_grade("1,9", "9,1") == 1.0
    assert first_grade("1,9", "9") == 0.0
    assert first_grade("1,9", "1,9,10") == 0.0


def test_first_and_last_box_conventions_remain_distinct():
    from shape_rl.rewards import _first_box, first_grade, grade, last_boxed

    class Characters:
        def decode(self, ids, **kwargs):
            return "".join(map(chr, ids))

    text = r"\boxed{2} then \boxed{3}"
    box = _first_box(Characters(), list(map(ord, text)), set())[2]
    assert first_grade("2", box[2]) == 1.0
    assert last_boxed(text) == "3"
    assert grade(text, True, "3") == 1
    assert grade(text, False, "3") == -1
