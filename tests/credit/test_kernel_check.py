"""Test kernel configuration checks for forward-only inference and for training with a backward pass."""
import sys
import types
from types import SimpleNamespace

import pytest
import torch.distributed as dist

from credit import kernels


def _tuner(name, pinned):
    """Build a fake tuning cache that matches the expected warp count when pinned and doubles it otherwise."""
    config = SimpleNamespace(kwargs={"BV": 32}, num_warps=4 if not pinned else 2, num_stages=2, num_ctas=1, maxnreg=None)
    return SimpleNamespace(base_fn=SimpleNamespace(__name__=name), cache={("key",): config})


def test_forward_only_skips_backward_kernels(monkeypatch):
    monkeypatch.setattr(kernels, "FAST", True)
    monkeypatch.setattr(dist, "is_initialized", lambda: False)
    cache = types.ModuleType("fla.ops.utils.cache")
    cache.AutotuneKey = lambda autotune_key: autotune_key
    table = {"kwargs": {"BV": 32}, "num_warps": 2, "num_stages": 2, "num_ctas": 1, "maxnreg": None}
    cache.load_cached_config = lambda name, key: table
    for name in ("fla", "fla.ops", "fla.ops.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.utils.cache", cache)

    tuned_backward = [_tuner("chunk_fwd_kernel_o", True), _tuner("chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64", False)]
    monkeypatch.setattr(kernels, "_tuners", lambda: tuned_backward)
    kernels.verify(forward_only=True)
    with pytest.raises(RuntimeError, match="fast-kernel settings"):
        kernels.verify()

    tuned_forward = [_tuner("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", False)]
    monkeypatch.setattr(kernels, "_tuners", lambda: tuned_forward)
    with pytest.raises(RuntimeError, match="fast-kernel settings"):
        kernels.verify(forward_only=True)
