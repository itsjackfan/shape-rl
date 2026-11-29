"""Size and direction of the adapter's weight change at saved checkpoints.

Usage: python adapter_size.py CHECKPOINT_PT [CHECKPOINT_PT ...]

For each checkpoint: its update, the Frobenius size of the weight change B @ A summed over all adapted matrices, and
the cosine with the previous checkpoint on the command line (average_checkpoints.inner). A weight vector that moves by
independent random steps has cosine sqrt(t1 / t2) between updates t1 < t2 and a size that grows as sqrt(t).
"""
import sys

import torch

from average_checkpoints import inner


def main():
    previous = None
    for path in sys.argv[1:]:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        update, adapter = saved['state']['update'], saved['lora']
        size = inner(adapter, adapter) ** 0.5
        line = f'{path} | update {update} | size {size:.2f}'
        if previous is not None:
            cosine = inner(adapter, previous[1]) / (size * previous[2])
            walk = (min(update, previous[0]) / max(update, previous[0])) ** 0.5
            line += f' | cosine with the previous {cosine:.3f} (independent steps would give {walk:.3f})'
        print(line, flush=True)
        previous = (update, adapter, size)


if __name__ == '__main__':
    main()
