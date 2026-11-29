"""Read-alone cue states of the stretches between competition scoring points (one GPU, frozen model).

Usage: PYTHONPATH=<repo>/src python chunk_alone_extract.py OUT_NPZ

For every competition try and every span of its scoring points that the scorer uses (credit.evaluate.spans with steps
of 1 and 4 points, that is 256 and 1,024 tokens) and that ends at or before the try's first answer: the frozen model
reads response[t_a:t_b] alone from an empty cache, then the answer cue (Encoder.read_alone). Writes keys (trace id),
start, end and the layer-32 states (float16), with the kernels' fingerprint.
"""
import sys

import numpy as np

from credit import evaluate, kernels
from credit.data import score_points, tasks
from credit.encoder import Encoder


def main():
    points, _ = score_points('comp')
    responses = {str(task.key): task.response_ids for task in tasks('comp')[0]}
    trace_N, t_N, first_N = points.trace_id.values.astype(str), points.t.values.astype(int), points['first'].values
    wanted = set()
    for step in (1, 4):
        a_S, b_S = evaluate.spans(points, step)
        before_S = t_N[b_S] <= first_N[a_S]
        wanted |= set(zip(trace_N[a_S][before_S], t_N[a_S][before_S], t_N[b_S][before_S]))
    wanted = sorted(wanted, key=lambda key: (key[2] - key[1], key[0], key[1]))  # equal lengths batch together
    encoder = Encoder()
    states = encoder.read_alone([responses[trace][a:b] for trace, a, b in wanted]).cpu().numpy()
    kernels.verify()
    np.savez(sys.argv[1], keys=np.array([key[0] for key in wanted], dtype=object),
             start=np.array([key[1] for key in wanted]), end=np.array([key[2] for key in wanted]),
             states=states.astype(np.float16), kernels=np.array(kernels.fingerprint()))
    print(len(wanted), 'chunks;', sum(1 for key in wanted if key[2] - key[1] == 256), 'of 256 tokens', flush=True)


if __name__ == '__main__':
    main()
