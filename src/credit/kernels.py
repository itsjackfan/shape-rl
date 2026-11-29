"""Load fixed settings for fast recurrent attention kernels and check the settings used for each input shape.
On first use a kernel can time several settings. The fastest can vary, and different settings can round the same
calculation differently. FLA_DIR enables the fast kernels. Their table targets compute capability 9.0 and uses
settings selected for agreement with float32. CREDIT_KERNEL_TABLE overrides the table beside this module.
The lookup tries the exact key first. Fuzzy matching allows numeric shape differences, such as the batch size,
while data types and flags must still match.
"""
import hashlib
import os
import sys
from pathlib import Path

TABLE = Path(os.environ.get('CREDIT_KERNEL_TABLE') or Path(__file__).with_name('kernel_table'))
FAST = bool(os.environ.get('FLA_DIR'))


def setup():
    """Set the fast kernel search path and table before the model loader imports the kernels."""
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
    """Return 'torch' for standard kernels or a digest of the fast kernel table's filenames and contents."""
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
                for _ in range(4):  # A heuristics wrapper can hide an autotuner under its fn attribute.
                    if isinstance(value, Autotuner):
                        found[id(value)] = value
                        break
                    value = getattr(value, 'fn', None)
    return found.values()


def verify(forward_only=False):
    """Raise if a used kernel configuration differs from the table. Set forward_only to skip backward kernels.
    A missing key or a setting rejected by kernel pruning can trigger timing. Check the setting actually used
    against the table lookup. A frozen reader needs only forward kernels even when the policy also runs backward.
    All distributed ranks must call this at the same point so a mismatch reaches every rank."""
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
