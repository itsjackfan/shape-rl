"""Predict each paragraph's change in success probability with the trained cue adapters and readout head.
B: paragraph batch size.
D: hidden width.
"""
from itertools import pairwise

import torch
from torch import nn

from .delta_source import paragraph_cuts


class DeltaReader:
    """Load the adapters and head saved by delta_train onto a frozen copy of the base model."""
    def __init__(self, checkpoint, device, flop_model, batch_size):
        from transformers import AutoTokenizer

        from shape_rl.flops import _no_zero3
        from .encoder import Encoder

        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        rank = saved['config']['rank']
        with _no_zero3(), torch.random.fork_rng(devices=[device]):
            self.encoder = Encoder(r=rank, alpha=rank, dev=device, model_path=saved['model'],
                                   read_layer=saved['read_layer'])
            self.head = nn.Linear(2 * self.encoder.width, 1).to(device)
        self.encoder.load_state_dict(saved)
        self.encoder.freeze()
        self.head.load_state_dict(saved['head'])
        tokenizer = AutoTokenizer.from_pretrained(saved['model'])
        self.vocabulary = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        self.adapter_params = sum(p.numel() for p in self.encoder.params())
        self.cost, self.batch_size, self.flops = flop_model, batch_size, 0.

    def _charge(self, before, count, cue=False):
        head = self.encoder.head_params
        p = self.cost.P - head + (self.adapter_params if cue else 0)
        self.flops += 2 * (p * count + head) + 2 * self.cost.F * self.cost.A * count * (2 * before + count + 1)

    @torch.no_grad()
    def deltas(self, prompt, prefix):
        """Return (start, end, predicted delta) for every paragraph of the response prefix after the first."""
        ends = paragraph_cuts(self.vocabulary, prefix).tolist()
        spans = list(pairwise(ends))
        if not spans:
            return []
        handle = self.encoder.read(prompt, prefix, ends[-1], ends)
        for before, after in pairwise([-len(prompt), 0, *ends]):
            self._charge(len(prompt) + before, after - before)
        predictions = []
        for start in range(0, len(spans), self.batch_size):
            batch = spans[start:start + self.batch_size]
            states_BD = self.encoder.cue([(handle, position) for span in batch for position in span])
            predictions += self.head(states_BD.reshape(len(batch), -1))[:, 0].tolist()
            for position in (position for span in batch for position in span):
                self._charge(len(prompt) + position, self.encoder.cue_length, cue=True)
        return [(begin, end, delta) for (begin, end), delta in zip(spans, predictions)]
