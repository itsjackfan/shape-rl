"""Encode 512-token windows from sampled responses in isolation with a frozen decoder.
Each shard_N.npz stores prefix and later row indices, the train mask and four separate window-by-feature arrays in
matching row order. text and text_last_l32 hold the last-token outputs of blocks 16 and 32. text_mean_l16 and
text_mean_l32 average the corresponding block outputs over all tokens in the window.

N windows, B batch rows, T tokens, K summaries, D state width.

Usage: python -m credit_studies.next_state.chunk_states OUTPUT SHARD ...
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit.data import A_ROOT, load_tries

HORIZON = 512
PLAIN = A_ROOT / 'cache_plain'
LAYER = 16
LAYER_SLOT = (8, 16, 24, 32).index(LAYER)
SUMMARIES = ('text', 'text_last_l32', 'text_mean_l16', 'text_mean_l32')  # 'text' is the layer-16 last-token state.


def windows(meta, index, written, development_groups):
    """Return one row per window with prefix and later as row indices in the same shard's ordinary-state array.
    Both endpoints belong to the same try. The prefix is nonempty. The later endpoint must precede the first box
    and any recorded earlier appearance of the answer. Exclude whole near-duplicate groups of development problems.
    """
    rows = meta.iloc[index['try']].reset_index(drop=True)
    rows['t'] = index.t.to_numpy()
    keys = pd.MultiIndex.from_frame(rows[['prompt_id', 'g']])
    first_N = written.reindex(keys).to_numpy()
    end_N = rows.T1.to_numpy()
    cutoff_N = np.where(first_N >= 0, np.minimum(first_N, end_N), end_N)

    future_N = rows.t.to_numpy() + HORIZON
    positions = pd.MultiIndex.from_frame(index[['try', 't']])
    later_N = positions.get_indexer(pd.MultiIndex.from_arrays([index['try'], future_N]))
    keep_N = (rows.t > 0) & (later_N >= 0) & (future_N < cutoff_N) & ~rows.group.isin(development_groups)
    return rows.assign(prefix=np.arange(len(rows)), later=later_N).loc[keep_N]


def shard_windows(shard):
    meta = pd.read_parquet(PLAIN / f'meta_{shard}.parquet',
                           columns=['prompt_id', 'g', 'group', 'source', 'T1', 'split'])
    index = pd.read_parquet(PLAIN / f'index_{shard}.parquet')
    written = pd.read_parquet(A_ROOT / 'readout/written.parquet', columns=['prompt_id', 'g', 't_written'])
    bench = pd.read_parquet(A_ROOT / 'bench/bench_meta.parquet', columns=['prompt_id'])
    pool = pd.read_parquet(A_ROOT / 'cache/pool.parquet', columns=['prompt_id', 'group']).set_index('prompt_id')
    return windows(meta, index, written.set_index(['prompt_id', 'g']).t_written, pool.group.loc[bench.prompt_id])


@torch.inference_mode()
def summaries(decoder, rows, tries):
    """Read response tokens [t, t + 512) alone. Return float16 states [B, K, D] in SUMMARIES order.
    The first two summaries use the last token at layers 16 and 32. The next two average all tokens at those layers.
    """
    device = next(decoder.parameters()).device
    chunks = [tries[r.prompt_id][2][r.g][r.t:r.t + HORIZON] for r in rows.itertuples()]
    ids_BT = torch.as_tensor(np.stack(chunks).reshape(len(rows), HORIZON), device=device, dtype=torch.long)
    # Capture the outputs of blocks 16 and 32. The block 32 hook runs before final normalization.
    kept = {}
    hooks = [decoder.layers[layer - 1].register_forward_hook(
        lambda module, inputs, output, layer=layer: kept.update({layer: output[0] if isinstance(output, tuple) else output}))
        for layer in (LAYER, 32)]
    decoder(input_ids=ids_BT, use_cache=False)
    for hook in hooks:
        hook.remove()
    last = [kept[layer][:, -1].float() for layer in (LAYER, 32)]
    mean = [kept[layer].float().mean(dim=1) for layer in (LAYER, 32)]
    return torch.stack(last + mean, dim=1).to(device='cpu', dtype=torch.float16).numpy()


def extract(decoder, shard, output):
    if (output / f'shard_{shard}.npz').exists():
        return
    rows = shard_windows(shard)
    tries = load_tries(rows.prompt_id.unique(), rows.source.unique())
    text_NKD = np.concatenate([summaries(decoder, rows.iloc[i:i + 16], tries) for i in range(0, len(rows), 16)])
    with (output / f'shard_{shard}.npz').open('xb') as file:
        np.savez(file, prefix=rows.prefix.to_numpy(), later=rows.later.to_numpy(),
                 train=rows.split.to_numpy() == 'train', **dict(zip(SUMMARIES, text_NKD.swapaxes(0, 1))))
    print(f'Shard {shard} saved {len(rows)} text summaries.', flush=True)


def main():
    from shape_rl.hidden import load_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('shards', type=int, nargs='+')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model('Qwen/Qwen3.5-4B', dtype=torch.bfloat16)
    decoder = model.get_decoder().to('cuda')
    for shard in args.shards:
        extract(decoder, shard, args.output)


if __name__ == '__main__':
    main()
