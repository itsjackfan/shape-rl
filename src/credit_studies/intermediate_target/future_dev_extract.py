"""Save mean hidden states from later tokens in other responses to the same development problem.
The cues command fills missing cue states, the hidden states after appending a short answer prompt at a given depth.

For each measured prefix of length t, take answered peers (other tries on the same problem) whose first answer
mention and box start both come strictly after t + 512. Request windows only when at least two peers qualify.
The means command reads layer 32 ordinary states at depths t + 32, t + 64, ..., t + 512. It rounds the samples
to float16, averages in float32 and stores one float16 vector per peer and depth in means.npz.

The cues command reuses exact-depth cue states from STANDARD. It extracts missing query and peer cues and recomputes
up to 50 reused cues to report the largest absolute and relative differences. Only missing rows go in the output.
Both modes key states by (problem, g, t), where g indexes the try and t counts response tokens. Means use a single
process. Each cue process writes its own cues_RANK_of_WORLD.npz with the checkpoint and input locations.

Usage: python -m credit_studies.intermediate_target.future_dev_extract means OUTPUT
       python -m credit_studies.intermediate_target.future_dev_extract cues CHECKPOINT STANDARD MEANS OUTPUT

N endpoints, W samples per window, L sequence positions, D features.
"""
import argparse
from itertools import groupby
import os
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch

from credit import kernels
from credit.data import A_ROOT, _old_ends, load_tries, score_points
from credit.encoder import Encoder, MODEL
from credit.evaluate import _shards
from shape_rl.hidden import load_model


def first_written(tokenizer, response, answer, end):
    """Return the shortest decoded prefix containing a separate occurrence of the answer, or end if absent."""
    pattern = re.compile(r"(?<![0-9A-Za-z.])" + re.escape(answer) + r"(?![0-9A-Za-z])")
    def contains(t):
        return bool(pattern.search(tokenizer.decode(response[:t])))
    if not answer or not contains(end):
        return end
    lo, hi = 0, end
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if contains(mid) else (mid, hi)
    return hi


def peer_requests(points, meta):
    """Return peer positions needed by at least one endpoint with two eligible peers."""
    candidates = points[['prompt_id', 'g', 't']].drop_duplicates().merge(
        meta[['prompt_id', 'g', 'cutoff']], on='prompt_id', suffixes=('_own', ''))
    peers = candidates[(candidates.g != candidates.g_own) & (candidates.t + 512 < candidates.cutoff)]
    counts = peers.groupby(['prompt_id', 'g_own', 't']).g.transform('size')
    needed = peers[counts >= 2]
    return set(zip(needed.prompt_id, needed.g, needed.t))


def development():
    points, _ = score_points('old')
    meta = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet')
    tries = load_tries(points.prompt_id.unique(), set(meta.source))
    return points, meta, tries


def window_requests(points, meta, tries):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    measured = points.drop_duplicates(['prompt_id', 'g']).set_index(['prompt_id', 'g'])['first']
    meta = meta[meta.cat >= 0].copy()
    ends = _old_ends(meta.prompt_id, meta.g, meta.T1)
    cutoffs = []
    for row, end in zip(meta.itertuples(), ends):
        key = (row.prompt_id, row.g)
        if key in measured and end == row.T1:
            first = measured[key]
        else:
            first = first_written(tokenizer, tries[row.prompt_id][2][row.g].tolist(), row.ans, end)
        cutoffs.append(min(first, end))
    return peer_requests(points, meta.assign(cutoff=cutoffs))


def stretch_means(hidden_LD, prefix, depths):
    offsets_W = torch.arange(32, 513, 32, device=hidden_LD.device)
    depths_N = torch.as_tensor(depths, device=hidden_LD.device)
    indices_NW = prefix - 1 + depths_N[:, None] + offsets_W
    samples_NWD = hidden_LD[indices_NW].half()
    means_ND = samples_NWD.float().mean(1)
    return means_ND.half().cpu().numpy()


def frozen_reader():
    model = load_model(MODEL).to('cuda')
    layer = model.get_decoder().layers[31]

    def read(prompt, response, depths):
        states = []
        def capture(module, inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            states.append(stretch_means(hidden[0], len(prompt), depths))
        hook = layer.register_forward_hook(capture)
        try:
            tokens = np.concatenate((prompt, response[:depths[-1] + 512]))
            model(input_ids=torch.as_tensor(tokens, device='cuda', dtype=torch.long)[None],
                  use_cache=False, logits_to_keep=1)
        finally:
            hook.remove()
        return states[0]
    return read


def cue_reader(checkpoint):
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    recipe = saved['args']
    if (recipe['future_label'], recipe['future_keys'], recipe['future_horizon']) != ('mean512', 'ordinary', 512):
        raise ValueError('expected M, the ordinary-key stretch checkpoint')
    rank = saved['lora'][0][0].shape[0]
    encoder = Encoder(r=rank, alpha=rank)
    encoder.load_state_dict(saved)

    def read(prompt, response, depths):
        cache = encoder.extend(prompt.tolist(), None)
        previous = 0
        cues = []
        for t in depths:
            if t > previous:
                cache = encoder.extend(response[previous:t].tolist(), cache)
            cues.append(encoder.branch(cache, adapter='cue').cpu().numpy())
            previous = t
        return cues
    return read


def standard_cues(folder, points, *, vectors):
    identity = points.drop_duplicates('trace_id').set_index('trace_id')
    lookup = dict(zip(identity.index, zip(identity.prompt_id, identity.g)))
    states = {}
    for _, path in _shards(folder, 'old'):
        with np.load(path, allow_pickle=True) as shard:
            keys = [(*lookup[k], int(t)) for k, t in zip(shard['keys'], shard['ts'])]
            states.update(zip(keys, shard['on']) if vectors else dict.fromkeys(keys))
    if not states:
        raise FileNotFoundError(f'no standard development cues in {folder}')
    return states


def identities(shard):
    return list(zip(shard['problem'], shard['g'], shard['t']))


def cue_requests(args, points):
    with np.load(args.means / 'means.npz') as shard:
        wanted = set(identities(shard)) | set(zip(points.prompt_id, points.g, points.t))
    standard = standard_cues(args.standard, points, vectors=True)
    reused = sorted(wanted & standard.keys())
    sample = np.random.default_rng(1234).choice(len(reused), min(50, len(reused)), replace=False)
    checks = {reused[i]: standard[reused[i]] for i in sample}
    missing = wanted - standard.keys()
    print(f'{len(reused)} exact cues reused, {len(missing)} missing', flush=True)
    return missing | checks.keys(), checks


@torch.no_grad()
def extract(args):
    rank = int(os.environ.get('LOCAL_RANK', 0))
    world = int(os.environ.get('WORLD_SIZE', 1))
    means = args.mode == 'means'
    if means and world != 1:
        raise ValueError('use one process for shared development means')
    name = 'means' if means else f'cues_{rank}_of_{world}'
    destination = args.output / f'{name}.npz'
    if destination.exists():
        raise FileExistsError(destination)
    torch.cuda.set_device(rank % torch.cuda.device_count())
    points, meta, tries = development()
    checks = {}
    if means:
        requests = window_requests(points, meta, tries)
        reader = frozen_reader()
        extra = {}
    else:
        requests, checks = cue_requests(args, points)
        reader = cue_reader(args.checkpoint)
        extra = dict(standard=str(args.standard.resolve()), checkpoint=str(args.checkpoint.resolve()),
                     means=str(args.means.resolve()), kernels=kernels.fingerprint())

    groups = groupby(sorted(requests), key=lambda key: key[:2])
    checked_tries = {key[:2] for key in checks}
    errors = []
    keys, vectors = [], []
    for i, ((p, g), entries) in enumerate(groups):
        # One rank reads the sampled tries so the printed maxima cover the full sample.
        owner = 0 if (p, g) in checked_tries else i % world
        if owner != rank:
            continue
        batch = list(entries)
        _, prompt, responses, _ = tries[p]
        states = reader(prompt, responses[g], [t for _, _, t in batch])
        for key, vector in zip(batch, states, strict=True):
            if key in checks:
                reference = checks[key].astype(np.float32)
                absolute = np.max(np.abs(vector.astype(np.float32) - reference))
                scale = np.max(np.abs(reference))
                relative = absolute / scale if scale else (np.inf if absolute else 0.)
                errors.append((absolute, relative))
            else:
                keys.append(key)
                vectors.append(vector)

    kernels.verify()
    if not means and rank == 0:
        maxima = np.max(errors, axis=0) if errors else (np.nan, np.nan)
        print(f'{len(errors)} reused cues checked, max absolute difference {maxima[0]:.8g}, '
              f'max relative infinity-norm difference {maxima[1]:.8g}', flush=True)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    # Linking the completed shard prevents concurrent writers from overwriting it.
    temporary = output / f'.{name}.{os.getpid()}.npz'
    np.savez(temporary, problem=np.array([p for p, _, _ in keys], dtype=str),
             g=np.array([g for _, g, _ in keys], int), t=np.array([t for _, _, t in keys], int),
             states=np.asarray(vectors), **extra)
    try:
        os.link(temporary, destination)
    finally:
        temporary.unlink()
    print(f'{destination}: {len(keys)} states', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('means').add_argument('output', type=Path)
    cue = sub.add_parser('cues')
    for arg in ('checkpoint', 'standard', 'means', 'output'):
        cue.add_argument(arg, type=Path)
    extract(parser.parse_args())
