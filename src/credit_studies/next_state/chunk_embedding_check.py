"""Compare random pairs of mean token embeddings from 64-token chunks and random pairs of layer-16 hidden states.
Use complete, nonoverlapping spans before the first box in 300 training tries. For comparison, sample 5,000
ordinary states at offsets divisible by 64 in the same shard. Pair each vector with a randomly permuted vector.
Report mean cosine before and after centering and scaling each coordinate. The chunk norm ratio divides
the length of the mean vector by the mean distance from that vector.

N vectors, D embedding or state width.

Usage: python -m credit_studies.next_state.chunk_embedding_check OUT_JSON
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from credit_studies.spr.anscat_common import LAYERS, MODEL, load_tries
from shape_rl.hidden import load_model

DELTA = 64
cache = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/cache')


def pair_cosine(x_ND, rng):
    x_ND = x_ND / np.linalg.norm(x_ND, axis=1, keepdims=True)
    return float((x_ND * x_ND[rng.permutation(len(x_ND))]).sum(1).mean())


if __name__ == "__main__":
    emb = (
        load_model(MODEL).get_input_embeddings().weight
        .detach().float().cpu().numpy()
    )
    meta, index = pd.read_parquet(cache / 'meta_0.parquet'), pd.read_parquet(cache / 'index_0.parquet')
    tries = load_tries(meta.prompt_id.unique(), set(meta.source))
    rng = np.random.default_rng(0)

    chunks = []
    for row in meta[meta.split == 'train'].sample(300, random_state=0).itertuples():
        resp = tries[row.prompt_id][2][int(row.g)][: int(row.T1)]
        for t in range(0, len(resp) - DELTA + 1, DELTA):
            chunks.append(emb[resp[t:t + DELTA]].mean(0))
    chunks = np.stack(chunks)

    states = np.load(cache / 'states_0.npy', mmap_mode='r')
    rows = np.sort(rng.choice(np.flatnonzero(index.t.values % DELTA == 0), 5000, replace=False))
    h = np.asarray(states[rows, LAYERS.index(16)], dtype=np.float32)

    standard = lambda x: (x - x.mean(0)) / (x.std(0) + 1e-6)
    report = {'chunks': len(chunks), 'chunk input, raw: mean cosine of random pairs': pair_cosine(chunks, rng),
              'chunk input, standardised: mean cosine of random pairs': pair_cosine(standard(chunks), rng),
              'chunk input: norm of the mean vector over norm of a typical deviation': float(
                  np.linalg.norm(chunks.mean(0)) / np.linalg.norm(chunks - chunks.mean(0), axis=1).mean()),
              'layer-16 state, raw: mean cosine of random pairs': pair_cosine(h, rng),
              'layer-16 state, standardised: mean cosine of random pairs': pair_cosine(standard(h), rng)}

    Path(sys.argv[1]).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
