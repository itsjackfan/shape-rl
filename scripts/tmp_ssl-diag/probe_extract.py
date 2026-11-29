"""Cue states of one trained checkpoint at several layers and cue tokens, old set (one GPU, no training).

Usage: PYTHONPATH=<repo>/src python probe_extract.py CHECKPOINT_PT OUT_DIR [PROBLEMS]
       (under `python -m torch.distributed.run --nproc_per_node=K` each rank takes every K-th try, all on GPU 0,
       and writes its own shard; the ranks do not communicate)

The counted read takes the last cue token ("{") at layer 32. This script keeps, for every measured point and every
reference of the old set, with the adapter on and off:
    layers  16, 24, 28, 32 (LAYERS);
    reads   the cue tokens "\\n\\n" (first, the nearest to a read without a cue), " answer", " is", "{" (last, the
            counted one), the mean over all nine cue tokens (READS), and the try's own last text token before the
            cue (no cue; the adapter does not act there, so its "on" and "off" states are the same).
The reads follow credit.evaluate.extract for a cue-only adapter (same token boundaries, same cue pass); the states
come from forward hooks on the decoder layers during that pass. Writes OUT_DIR/probe_old_<rank>.npz:
    keys, ts, on_NLRD, off_NLRD (points), akeys_p, akeys_g, aon_ALRD, aoff_ALRD (references), layers, reads, kernels.
PROBLEMS limits the run to the first problems (a smoke test). The adapter was trained for the layer-32 last-token
read only, so other cells show what the trained and the frozen network carry there, not what training there would give.

Dimensions: N points, A references, L layers, R reads, D features.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from credit import kernels
from credit.encoder import Encoder
from credit.evaluate import _extract_tasks

LAYERS = (16, 24, 28, 32)
READS = {'first cue token': 0, 'answer': 4, 'is': 5, 'last cue token': 8}


class Probe:
    """Collects the cue pass's hidden states at LAYERS after each Encoder.branch call."""
    def __init__(self, encoder):
        self.encoder, self._seen = encoder, {}
        decoder = encoder.model.get_decoder()
        for layer in LAYERS:
            decoder.layers[layer - 1].register_forward_hook(self._hook(layer))

    def _hook(self, layer):
        def keep(module, inputs, output):
            self._seen[layer] = output[0] if isinstance(output, tuple) else output
        return keep

    def text_state(self):
        """(L, D) states of the last token of the forward that just ran (the try's own text, no cue)."""
        return torch.stack([self._seen[layer][0, -1].float() for layer in LAYERS])

    def read(self, cache, adapter, text_LD):
        """(L, R, D) half-precision states of one cue pass, then the mean over the cue tokens and the text state."""
        final_D = self.encoder.branch(cache, adapter=adapter)
        rows = []
        for layer, text_D in zip(LAYERS, text_LD):
            cue_TD = self._seen[layer][0].float()
            rows.append(torch.cat([cue_TD[list(READS.values())], cue_TD.mean(0, keepdim=True), text_D[None]]))
        states_LRD = torch.stack(rows)
        assert torch.allclose(states_LRD[LAYERS.index(32), list(READS).index('last cue token')], final_D, atol=1e-4)
        return states_LRD.half().cpu().numpy()


def states_of(probe, prompt, response, positions):
    """Adapter-on and adapter-off states at each position of one try (credit.evaluate._state_pairs, cue-only)."""
    cache, previous = probe.encoder.extend(prompt, None), 0
    text_LD = probe.text_state()
    for t in positions:
        if t > previous:
            cache, previous = probe.encoder.extend(response[previous:t], cache), t
            text_LD = probe.text_state()
        yield probe.read(cache, 'cue', text_LD), probe.read(cache, 'off', text_LD)


@torch.no_grad()
def main():
    checkpoint, out = sys.argv[1], Path(sys.argv[2])
    problems = int(sys.argv[3]) if len(sys.argv) > 3 else None
    saved = torch.load(checkpoint, weights_only=False, map_location='cpu')
    assert saved.get('stream') is None, 'cue-only checkpoints'
    rank = saved['lora'][0][0].shape[0]
    encoder = Encoder(r=rank, alpha=rank, dev='cuda:0')
    encoder.load_state_dict(saved)
    probe = Probe(encoder)
    rank, world = int(os.environ.get('RANK', '0')), int(os.environ.get('WORLD_SIZE', '1'))
    points, references = _extract_tasks('old', problems, None)
    points, references = points[rank::world], references[rank::world]

    keys, ts, on, off = [], [], [], []
    for count, task in enumerate(points):
        pairs = states_of(probe, task.prompt_ids, task.response_ids, task.positions)
        for position, (on_LRD, off_LRD) in zip(task.positions, pairs):
            keys.append(str(task.key))
            ts.append(position)
            on.append(on_LRD)
            off.append(off_LRD)
        if count % 200 == 0:
            print(f'[probe {rank}] {count} of {len(points)} tries, {len(keys)} points', flush=True)
    anchors, aon, aoff = [], [], []
    for count, task in enumerate(references):
        if count % 400 == 0:
            print(f'[probe {rank}] {count} of {len(references)} references', flush=True)
        on_LRD, off_LRD = next(states_of(probe, task.prompt_ids, task.response_ids, [task.position]))
        anchors.append(task.key)
        aon.append(on_LRD)
        aoff.append(off_LRD)

    kernels.verify()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / f'probe_old_{rank}.npz', kernels=np.array(kernels.fingerprint()), keys=np.array(keys, dtype=object),
             ts=np.array(ts, dtype=int), on_NLRD=np.stack(on), off_NLRD=np.stack(off),
             akeys_p=np.array([p for p, _ in anchors], dtype=object), akeys_g=np.array([g for _, g in anchors], dtype=int),
             aon_ALRD=np.stack(aon), aoff_ALRD=np.stack(aoff), layers=np.array(LAYERS),
             reads=np.array([*READS, 'mean of the cue tokens', 'last text token, no cue'], dtype=object), checkpoint=np.array(str(checkpoint)))
    print(f'[probe {rank}] wrote {len(keys)} points and {len(anchors)} references', flush=True)


if __name__ == '__main__':
    main()
