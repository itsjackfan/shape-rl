"""Fast recurrent-layer kernels (fla) with fixed settings, so every run, rank and resume computes the same bits.

On first use each fla kernel times a few settings and keeps the fastest. Some settings round differently: extracted
states move by up to 2% and adapter gradients by up to 12%, so the choice must not vary between jobs. kernel_table/
holds one setting per kernel and input shape, chosen by agreement with float32 (job 63677248,
anscat/adapter/diag/kernel_table_2026-11-25). fla reads it in fuzzy mode: an exact shape match first, else the entry
whose key differs only in numbers (the batch count varies with the workload; data types and flags must match).
verify() raises when a kernel ran with a setting other than the table's; fingerprint() names the kernels a result was
computed with. CREDIT_KERNEL_TABLE names another table folder for a controlled comparison of kernel settings (the
kernel replay of 2026-11-26); every other run uses the table beside this file.
"""
import hashlib
import os
import sys
from pathlib import Path

TABLE = Path(os.environ.get('CREDIT_KERNEL_TABLE') or Path(__file__).with_name('kernel_table'))
FAST = bool(os.environ.get('FLA_DIR'))


def setup():
    """Put fla on the path with the table in force. Call before transformers loads the model code."""
    if not FAST:
        return
    loaded = sys.modules.get('fla.ops.utils.cache')
    if loaded is not None and str(loaded.FLA_CACHE_MODE.value).lower() != 'fuzzy':
        raise RuntimeError('fla was imported before credit.kernels.setup(), so it reads no table')
    import torch

    if torch.cuda.is_available() and torch.cuda.get_device_capability() != (9, 0):
        raise RuntimeError(f'the kernel table was chosen on H100/H200 GPUs (compute capability 9.0), '
                           f'not {torch.cuda.get_device_name()}')
    sys.path.insert(0, os.environ['FLA_DIR'])
    os.environ['FLA_CACHE_MODE'] = 'fuzzy'
    os.environ['FLA_CONFIG_DIR'] = str(TABLE)


def fingerprint():
    """'torch' for the standard kernels, else a hash of the table."""
    if not FAST:
        return 'torch'
    digest = hashlib.sha256()
    for path in sorted(TABLE.glob('*.json')):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()[:16]


def _tuners():
    from triton.runtime.autotuner import Autotuner

    found = {}
    for module in list(sys.modules.values()):
        name = getattr(module, '__name__', '')
        if name == 'fla' or name.startswith('fla.'):
            for value in vars(module).values():
                for _ in range(4):  # triton.heuristics wraps some autotuners
                    if isinstance(value, Autotuner):
                        found[id(value)] = value
                        break
                    value = getattr(value, 'fn', None)
    return found.values()


def verify(forward_only=False):
    """Raise if any fla kernel ran with a setting other than the one fla's own lookup gives from the table: a kernel
    or key structure the table lacks falls back to timing, as does a setting the kernel's pruning rejects. Under a
    process group every rank must call it at the same point; all ranks raise if any rank found such a setting.
    forward_only: check forward kernels only. The reader inside a policy run calls it this way: the policy's own
    training step runs backward kernels with key structures the table lacks (fla times them), and no reader state
    passes through a backward kernel (2026-11-27: the step arm stopped at its second update on this)."""
    if not FAST:
        return
    import torch
    import torch.distributed as dist

    wrong = _unpinned(forward_only)
    if dist.is_available() and dist.is_initialized():
        count = torch.tensor([len(wrong)], device='cuda')
        dist.all_reduce(count)
        if count.item() and not wrong:
            raise RuntimeError(f'{count.item()} fast-kernel settings on other ranks are not in {TABLE}')
    if wrong:
        raise RuntimeError(f'{len(wrong)} fast-kernel settings are not in {TABLE}: ' + '; '.join(wrong))


def _unpinned(forward_only=False):
    from fla.ops.utils.cache import AutotuneKey, load_cached_config

    wrong = []
    for tuner in _tuners():
        name = tuner.base_fn.__name__
        if forward_only and '_bwd_' in name:
            continue
        for key, config in tuner.cache.items():
            pinned = load_cached_config(name, AutotuneKey(autotune_key=key))
            used = {'kwargs': dict(config.kwargs), 'num_warps': config.num_warps, 'num_stages': config.num_stages,
                    'num_ctas': config.num_ctas, 'maxnreg': config.maxnreg}
            if pinned is None or {k: pinned.get(k) for k in used} != used:
                wrong.append(f'{name} {key}: {config}')
    return wrong
