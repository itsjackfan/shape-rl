"""Average the adapter's weight change over several checkpoints of ONE run (a test of iterate noise).

Usage: python average_checkpoints.py OUT_PT CHECKPOINT_PT CHECKPOINT_PT ...

The adapter changes a weight by B @ A (scale 1: alpha equals the rank). The mean of n such changes is written
exactly as one adapter of n times the rank: A' stacks the A_i, B' stacks the B_i / n, so B' @ A' = mean_i B_i @ A_i.
(Averaging the factors themselves, as the first version of this script did, adds cross terms B_i @ A_j that are
small only for close checkpoints.) The readout coefficients are averaged; the other entries are the last
checkpoint's. The output is for extraction and scoring only (its optimizer state belongs to the last checkpoint).

Prints, over all adapted matrices together, the size of each checkpoint's weight change and the cosine between the
first and the last one. If a run's checkpoints are noisy iterates around a better mean, the average should score
near or above the better of them; if the run's state moved, it should score between them.

Dimensions: R rank, I inputs, O outputs.
"""
import sys

import torch


def inner(first, second):
    """Frobenius inner product of two adapters' weight changes, summed over matrices, from R x R products only."""
    total = 0.
    for (a1_RI, b1_OR), (a2_RI, b2_OR) in zip(first, second):
        outputs_RR = b1_OR.double().T @ b2_OR.double()
        inputs_RR = a1_RI.double() @ a2_RI.double().T
        total += float((outputs_RR * inputs_RR).sum())
    return total


def main():
    out, paths = sys.argv[1], sys.argv[2:]
    checkpoints = [torch.load(path, map_location='cpu', weights_only=False) for path in paths]
    result, count = checkpoints[-1], len(checkpoints)
    assert all(c['args']['tag'] == result['args']['tag'] and c['args']['seed'] == result['args']['seed'] for c in checkpoints)
    adapters = [c['lora'] for c in checkpoints]
    sizes = [inner(adapter, adapter) ** 0.5 for adapter in adapters]
    cosine = inner(adapters[0], adapters[-1]) / (sizes[0] * sizes[-1])
    print('updates', [c['state']['update'] for c in checkpoints], '| size of each weight change',
          [round(size, 4) for size in sizes], '| cosine of the first and last weight change', round(cosine, 4))

    pairs = range(len(result['lora']))
    stacked = [(torch.cat([adapter[k][0] for adapter in adapters], 0),
                torch.cat([adapter[k][1] / count for adapter in adapters], 1)) for k in pairs]
    mean_size = inner(stacked, stacked) ** 0.5
    print('size of the mean weight change', round(mean_size, 4), '| rank', stacked[0][0].shape[0])
    readouts = torch.stack([c['readout'].float() for c in checkpoints])
    result.update(lora=stacked, readout=readouts.mean(0).to(result['readout'].dtype), averaged=[str(p) for p in paths])
    torch.save(result, out)


if __name__ == '__main__':
    main()
