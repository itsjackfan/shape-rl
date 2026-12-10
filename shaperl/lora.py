"""Low-rank adapters on the linear projections of a decoder."""
import math

import torch
from torch import nn

ADAPTED = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj')


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.rank, self.alpha = base, rank, alpha
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A.T.to(x.dtype)) @ self.B.T.to(x.dtype) * (self.alpha / self.rank)

    def __getattr__(self, name):
        """Attributes of the wrapped layer (weight, sizes) for model code that reads them."""
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__('base'), name)


class LoRA:
    """Adapters on every adapted projection of a decoder, saved and loaded as a plain dict."""

    def __init__(self, decoder, rank, alpha):
        self.rank, self.alpha, self.layers = rank, alpha, {}
        for path, module in list(decoder.named_modules()):
            for name, child in list(module.named_children()):
                if name in ADAPTED and isinstance(child, nn.Linear):
                    self.layers[f'{path}.{name}'] = LoRALinear(child, rank, alpha)
                    setattr(module, name, self.layers[f'{path}.{name}'])

    def parameters(self):
        return [p for layer in self.layers.values() for p in (layer.A, layer.B)]

    def state(self):
        return dict(rank=self.rank, alpha=self.alpha, weights={n: (m.A.data.cpu(), m.B.data.cpu()) for n, m in self.layers.items()})

    @classmethod
    def restore(cls, decoder, state):
        lora = cls(decoder, state['rank'], state['alpha'])
        for name, (a, b) in state['weights'].items():
            lora.layers[name].A.data.copy_(a)
            lora.layers[name].B.data.copy_(b)
        return lora


def average(states):
    """One adapter state whose update is the mean of the given updates: their ranks are stacked."""
    n, weights = len(states), {}
    for name in states[0]['weights']:
        A, B = zip(*(s['weights'][name] for s in states))
        weights[name] = (torch.cat(A), torch.cat(B, 1) / n)
    return dict(rank=n * states[0]['rank'], alpha=n * states[0]['alpha'], weights=weights)
