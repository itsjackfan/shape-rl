"""Canonical frozen chunk readout. N rows, T tokens, D projected width."""
import numpy as np
import torch
from torch import nn


class Reader(nn.Module):
    def __init__(self, width, mode, early=False):
        super().__init__()
        self.mode, self.early, self.width = mode, early, width
        self.key = nn.Linear(width, 32, bias=False)
        self.query = nn.Linear(width, 32, bias=False)
        self.fixed_query = nn.Parameter(torch.randn(32) / np.sqrt(32))
        self.body = nn.Sequential(nn.Linear(width * 2, 64), nn.Tanh(), nn.Linear(64, 32), nn.Tanh())
        self.head = nn.Linear(32, 1)
        self.absorb = nn.Linear(32, 3)
        self.future = nn.Linear(32, width)

    def forward(self, tokens, group, parent, *, return_attention=False):
        count = len(parent)
        if self.mode == 'mean':
            weights = torch.ones(len(tokens), device=tokens.device)
        else:
            query = self.query(parent) if self.mode == 'parent' else self.fixed_query.expand(count, -1)
            logits = (self.key(tokens) * query[group]).sum(-1) / np.sqrt(32)
            maximum = torch.full((count,), -torch.inf, device=tokens.device)
            maximum.scatter_reduce_(0, group, logits.detach(), reduce='amax')
            weights = (logits - maximum[group]).exp()
        denominator = torch.zeros(count, device=tokens.device).index_add_(0, group, weights)
        attention = weights / denominator[group]
        summary = torch.zeros(count, self.width, device=tokens.device)
        summary.index_add_(0, group, tokens * attention[:, None])
        hidden = self.body(torch.cat((summary, parent), dim=-1))
        conditional = self.head(hidden).squeeze(-1).sigmoid()
        masses = self.absorb(hidden).softmax(-1)
        score = masses[:, 1] + masses[:, 0] * conditional if self.early else conditional
        result = dict(score=score, summary=summary, masses=masses, future=self.future(hidden))
        if return_attention:
            result['attention'] = attention
        return result
