import pytest
import torch

from shape_rl.flops import FlopModel

TINY = "trl-internal-testing/tiny-Qwen3_5MoeForConditionalGeneration-3.6"


def test_flop_model_counts():
    """Config facts of the tiny model; per-sequence costs add up; an empty sequence costs 0; attention makes cost
    superlinear in length."""
    fm = FlopModel(TINY)
    assert fm.F == 1 and fm.A == 4 * 256 and fm.P > 0
    f = lambda *L: fm.forward(torch.tensor(L))
    assert f(3) == 26_093_088 and f(5) == 43_508_960  # pinned: the tiny model's parameter and attention counts
    assert f(3, 5) == f(3) + f(5) and f(0) == 0 and f(10) > 2 * f(5)


def test_flop_model_under_zero3():
    pytest.importorskip("deepspeed")
    from transformers.integrations import HfDeepSpeedConfig

    plain = FlopModel(TINY).P
    keep = HfDeepSpeedConfig({"zero_optimization": {"stage": 3}, "train_batch_size": 1})  # noqa: F841 (a live weakref enables ZeRO-3)
    from transformers.integrations import is_deepspeed_zero3_enabled

    assert is_deepspeed_zero3_enabled() and FlopModel(TINY).P == plain and is_deepspeed_zero3_enabled()
    del keep  # end ZeRO-3 for the other tests
