"""The reader inside a policy run checks forward kernels only (credit.kernels.verify(forward_only=True))."""
import sys
import types
from types import SimpleNamespace

from credit import kernels


def _tuner(name, pinned):
    config = SimpleNamespace(kwargs={"BV": 32}, num_warps=4 if not pinned else 2, num_stages=2, num_ctas=1, maxnreg=None)
    return SimpleNamespace(base_fn=SimpleNamespace(__name__=name), cache={("key",): config})


def test_forward_only_skips_backward_kernels(monkeypatch):
    cache = types.ModuleType("fla.ops.utils.cache")
    cache.AutotuneKey = lambda autotune_key: autotune_key
    table = {"kwargs": {"BV": 32}, "num_warps": 2, "num_stages": 2, "num_ctas": 1, "maxnreg": None}
    cache.load_cached_config = lambda name, key: table
    for name in ("fla", "fla.ops", "fla.ops.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "fla.ops.utils.cache", cache)

    tuned_backward = [_tuner("chunk_fwd_kernel_o", True), _tuner("chunk_gated_delta_rule_bwd_kernel_dhu_blockdim64", False)]
    monkeypatch.setattr(kernels, "_tuners", lambda: tuned_backward)
    assert kernels._unpinned(forward_only=True) == []
    # The reader-training check still sees the backward kernel.
    assert len(kernels._unpinned()) == 1

    tuned_forward = [_tuner("chunk_gated_delta_rule_fwd_kernel_h_blockdim64", False)]
    monkeypatch.setattr(kernels, "_tuners", lambda: tuned_forward)
    # A forward kernel off the table is still refused.
    assert len(kernels._unpinned(forward_only=True)) == 1
