"""Scale the adapter's weight change of one checkpoint by a factor (a test of size against direction).

Usage: python scale_checkpoint.py OUT_PT CHECKPOINT_PT FACTOR

Multiplies every B factor by FACTOR, so each weight change B @ A keeps its direction and changes its size by FACTOR.
The readout and everything else are unchanged. The output is for extraction and scoring only.
"""
import sys

import torch


def main():
    out, path, factor = sys.argv[1], sys.argv[2], float(sys.argv[3])
    saved = torch.load(path, map_location='cpu', weights_only=False)
    saved['lora'] = [(a_RI, b_OR * factor) for a_RI, b_OR in saved['lora']]
    saved['scaled'] = {'source': str(path), 'factor': factor}
    torch.save(saved, out)


if __name__ == '__main__':
    main()
