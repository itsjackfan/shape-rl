"""Extract the cue states at each scored response prefix and answered endpoint.

D hidden features. A numbered shard holds this rank's points and references.
"""
from importlib.util import find_spec
import hashlib
import os
from pathlib import Path
import time

import numpy as np
import torch

from . import check_reader_args, kernels
from .data import tasks


def load_checkpoint(path):
    """Load and hash the same open checkpoint, including across atomic path replacements."""
    with open(path, 'rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        stream.seek(0)
        saved = torch.load(stream, weights_only=False, map_location='cpu')
    return saved, digest


def state_shards(folder, which):
    found = [(path.stem.rsplit("_", 1)[1], path) for path in sorted(Path(folder).glob(f"states_{which}_*.npz"))]
    return [(int(rank), path) for rank, path in found if rank.isdigit()]


def cue_states(encoder, prompt, response, positions, adapters=("cue", "off")):
    """Yield one cue state per adapter mode at each increasing response offset, including the bare prompt at zero."""
    cache = encoder.extend(prompt, None)
    previous = 0
    for t in positions:
        if t > previous:
            tokens = response[previous:t]
            cache = encoder.extend(tokens, cache)
            previous = t
        yield tuple(encoder.branch(cache, adapter=mode).cpu().numpy() for mode in adapters)


def _extract_rows(encoder, requests, references):
    keys, adapted, released = [], [], []
    for task in requests:
        positions = [task.position] if references else task.positions
        pairs = cue_states(encoder, task.prompt_ids, task.response_ids, positions)
        for position, (on_D, off_D) in zip(positions, pairs):
            keys.append(task.key if references else (str(task.key), position))
            adapted.append(on_D)
            released.append(off_D)
    return keys, adapted, released


def extraction_device():
    """Select this process's GPU and initialize its extraction group under torchrun."""
    import torch.distributed as dist

    world = int(os.environ.get("WORLD_SIZE", "1"))
    devices = torch.cuda.device_count()
    local = int(os.environ.get("LOCAL_RANK", "0")) % devices
    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("gloo" if world > devices else "nccl")
    return f"cuda:{local}", dist.get_rank() if world > 1 else 0, world


@torch.no_grad()
def extract(which, checkpoint, folder, precision="bfloat16"):
    """Return the path of this rank's states_<set>_<rank>.npz. keys and ts identify each prefix by try and token
    count. on and off hold its float32 cue states with the adapter on and off. akeys_p and akeys_g identify each
    reference by problem and try index. aon and aoff hold its end states. precision names the forward arithmetic.
    kernels identifies its settings. checkpoint_sha256 identifies its checkpoint and world_size its process count.
    Each rank overwrites its own shard. Reject extra ranks before any write
    because scoring reads every numbered shard."""
    if precision not in ("bfloat16", "float32"):
        raise ValueError(f"unknown extraction precision {precision!r}")
    if precision == "float32" and kernels.FAST:
        raise ValueError("float32 extraction requires standard kernels. Unset FLA_DIR to disable the bfloat16 table.")
    if precision == "float32" and any(find_spec(pkg) for pkg in ("fla", "causal_conv1d")):
        raise ValueError("float32 extraction requires a Python path without fla or causal_conv1d")

    from .encoder import extraction_encoder
    import torch.distributed as dist

    folder = Path(folder)
    count = int(os.environ.get("WORLD_SIZE", "1"))
    stale = [path for rank, path in state_shards(folder, which) if rank >= count]
    if stale:
        raise FileExistsError(f"{folder} holds {len(stale)} {which} shards of a run with more than {count} ranks")
    saved, digest = load_checkpoint(checkpoint)
    check_reader_args(saved.get("args", {}))
    device, rank, world = extraction_device()
    start = time.monotonic()

    encoder = extraction_encoder(saved, device)
    del saved
    if precision == "float32":
        # Casting after loading preserves the stored weight values for the precision comparison.
        encoder.use_float32()
    pts, refs = tasks(which)
    keys, on, off = _extract_rows(encoder, pts[rank::world], False)
    anchors, aon, aoff = _extract_rows(encoder, refs[rank::world], True)

    width = encoder.width
    def matrix(rows):
        return np.asarray(rows, dtype=np.float32).reshape(-1, width)

    kernels.verify()
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"states_{which}_{rank}.npz"
    np.savez(path, precision=precision, kernels=np.array(kernels.fingerprint()),
             checkpoint_sha256=digest, world_size=world,
             keys=np.array([k for k, _ in keys], dtype=object),
             ts=np.array([t for _, t in keys], dtype=int), on=matrix(on), off=matrix(off),
             akeys_p=np.array([p for p, _ in anchors], dtype=object),
             akeys_g=np.array([g for _, g in anchors], dtype=int), aon=matrix(aon), aoff=matrix(aoff))
    elapsed = (time.monotonic() - start) / 60
    print(f"[extract {which} {rank}] {len(keys)} points, {len(anchors)} references, {elapsed:.1f} min")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return path
