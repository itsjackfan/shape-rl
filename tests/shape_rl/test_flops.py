"""Check forward-pass operation counts and their invariance to parameter partitioning."""

import pytest
import torch

from shape_rl.flops import FlopModel

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_flop_model_counts():
    """For L tokens the fixture costs 2 * 4,344,752 * L for weights plus 2 * 1,024 * L * (L + 1) for attention."""
    fm = FlopModel(TINY)
    f = lambda *L: fm.forward(torch.tensor(L))
    assert f(3) == 26_093_088 and f(5) == 43_508_960
    assert f(3, 5) == f(3) + f(5) and f(0) == 0 and f(10) > 2 * f(5)


def test_flop_model_under_zero3():
    pytest.importorskip("deepspeed")
    from transformers.integrations import HfDeepSpeedConfig

    lengths = torch.tensor([3, 5])
    plain = FlopModel(TINY).forward(lengths)
    # The integration holds a weak reference, so the configuration needs a live owner.
    keep = HfDeepSpeedConfig({"zero_optimization": {"stage": 3}, "train_batch_size": 1})  # noqa: F841
    from transformers.integrations import is_deepspeed_zero3_enabled

    assert is_deepspeed_zero3_enabled()
    assert FlopModel(TINY).forward(lengths) == plain
    assert is_deepspeed_zero3_enabled()
    del keep  # Release the configuration before other tests run.
