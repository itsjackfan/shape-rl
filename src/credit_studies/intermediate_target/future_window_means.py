"""Build a cache of mean hidden states over windows of 16 positions spaced 32 tokens apart.
Read ordinary states, the hidden states of response tokens without an appended answer prompt.

SOURCE supplies stride-32 states. PLAIN gives the order and endpoint t of each output row. For the same problem
and try, average the states at t - 480, t - 448, ..., t from --layer. Thus a window ending at t = prefix + 512
starts 32 tokens after the prefix. Each states_SHARD.npy holds float16 rows in PLAIN order, with NaN for a window
missing any of its 16 depths. Repeated contributions at the same depth are an error.
Each rows_SHARD.parquet records the problem, try, and endpoint for those rows.

Usage: python -m credit_studies.intermediate_target.future_window_means SOURCE PLAIN OUTPUT [OPTIONS]

N cache rows, B batch rows, L layers, D features.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


def _shards(folder):
    return [file.stem.split('_')[1] for file in sorted(folder.glob('meta_*.parquet'))
            if (folder / f"done_{file.stem.split('_')[1]}").exists()]


def _rows(folder, shard):
    meta = pd.read_parquet(folder / f'meta_{shard}.parquet', columns=['prompt_id', 'g'])
    index = pd.read_parquet(folder / f'index_{shard}.parquet')
    rows = meta.iloc[index['try']].reset_index(drop=True)
    return rows.assign(t=index.t.to_numpy())


def _accumulate(source, shards, wanted, sums, seen, starts, layer, batch_size):
    offsets = np.arange(0, 512, 32)
    for shard in shards:
        rows = _rows(source, shard)
        saved_NLD = np.load(source / f'states_{shard}.npy', mmap_mode='r')
        for start in range(0, len(rows), batch_size):
            batch = rows.iloc[start:start + batch_size]
            keys = pd.MultiIndex.from_arrays([
                np.repeat(batch.prompt_id.to_numpy(), 16),
                np.repeat(batch.g.to_numpy(), 16),
                (batch.t.to_numpy()[:, None] + offsets).ravel(),
            ])
            destinations = wanted.get_indexer(keys)
            matched = np.flatnonzero(destinations >= 0)
            destination_shards = np.searchsorted(starts[1:], destinations[matched], side='right')
            states_BD = np.asarray(saved_NLD[start:start + len(batch), layer], dtype=np.float32)
            for target in np.unique(destination_shards):
                entries = matched[destination_shards == target]
                local_rows = destinations[entries] - starts[target]
                ordinals = entries % 16
                bits = np.left_shift(np.uint16(1), ordinals.astype(np.uint16))
                repeated = len(np.unique(local_rows * 16 + ordinals)) != len(entries)
                if repeated or np.any(seen[target][local_rows] & bits):
                    raise ValueError('duplicate source problem, try and position in a requested window')
                np.add.at(sums[target], local_rows, states_BD[entries // 16])
                np.bitwise_or.at(seen[target], local_rows, bits)
        print(f'read source shard {shard}', flush=True)


def _publish(output, shard, sums_ND, seen_N, batch_size):
    temporary = output / f'states_{shard}.npy.tmp'
    means_ND = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float16,
                                       shape=sums_ND.shape)
    missing = 0
    for start in range(0, len(seen_N), batch_size):
        stop = start + batch_size
        full_B = seen_N[start:stop] == 0xffff
        means_BD = np.asarray(sums_ND[start:stop]) / np.float32(16)
        means_BD[~full_B] = np.nan
        means_ND[start:stop] = means_BD
        missing += int((~full_B).sum())
    means_ND.flush()
    del means_ND
    temporary.replace(output / f'states_{shard}.npy')
    return missing


def build_means(source: Path, plain: Path, output: Path, layer=32, batch_size=1024):
    """Read source vectors once in batches and accumulate float32 sums on disk. Each pending row needs a 16-bit mask.
    Restart only unpublished shards. Return (rows written, rows missing at least one depth) for this call."""
    started = time.monotonic()
    source, plain, output = Path(source), Path(plain), Path(output)
    layer_index = (8, 16, 24, 32).index(layer)
    if output.resolve() in (source.resolve(), plain.resolve()):
        raise ValueError('output directory must differ from both input caches')
    output.mkdir(parents=True, exist_ok=True)
    config = dict(source=str(source.resolve()), plain=str(plain.resolve()), layer=layer)
    manifest = output / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError('output directory contains a different window-mean configuration')
    temporary = output / 'config.tmp.json'
    if not manifest.exists() and any(path != temporary for path in output.iterdir()):
        raise ValueError('nonempty output directory has no window-mean configuration')
    temporary.write_text(json.dumps(config, indent=2) + '\n')
    temporary.replace(manifest)

    shards = [shard for shard in _shards(plain) if not (output / f'states_{shard}.npy').exists()]
    rows = [_rows(plain, shard) for shard in shards]
    if not rows:
        print(f'rows written 0; rows without a full window 0; seconds {time.monotonic() - started:.1f}')
        return 0, 0
    wanted = pd.MultiIndex.from_frame(pd.concat(rows, ignore_index=True))
    starts = np.cumsum([0] + [len(frame) for frame in rows])
    source_shards = _shards(source)
    width = np.load(source / f'states_{source_shards[0]}.npy', mmap_mode='r').shape[-1]
    sums, seen = [], []
    for shard, frame in zip(shards, rows):
        sums_ND = np.lib.format.open_memmap(output / f'sums_{shard}.npy.tmp', mode='w+',
                                          dtype=np.float32, shape=(len(frame), width))
        sums_ND[:] = 0
        sums.append(sums_ND)
        seen.append(np.zeros(len(frame), dtype=np.uint16))

    _accumulate(source, source_shards, wanted, sums, seen, starts, layer_index, batch_size)
    missing = 0
    for shard, frame, sums_ND, seen_N in zip(shards, rows, sums, seen):
        identities = output / f'rows_{shard}.parquet.tmp'
        frame.to_parquet(identities, index=False)
        identities.replace(output / f'rows_{shard}.parquet')
        shard_missing = _publish(output, shard, sums_ND, seen_N, batch_size)
        missing += shard_missing
        (output / f'sums_{shard}.npy.tmp').unlink()
        print(f'shard {shard}: rows written {len(seen_N)}; '
              f'rows without a full window {shard_missing}', flush=True)
    written = int(starts[-1])
    print(f'rows written {written}; rows without a full window {missing}; '
          f'seconds {time.monotonic() - started:.1f}', flush=True)
    return written, missing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='stride-32 ordinary cache')
    parser.add_argument('plain', type=Path, help='cache_plain defining the output row order')
    parser.add_argument('output', type=Path)
    parser.add_argument('--layer', type=int, choices=(8, 16, 24, 32), default=32)
    parser.add_argument('--batch-size', type=int, default=1024)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    build_means(args.source, args.plain, args.output, args.layer, args.batch_size)


if __name__ == '__main__':
    main()
