"""Test boxed-answer rewards and per-response advantages."""
import torch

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
