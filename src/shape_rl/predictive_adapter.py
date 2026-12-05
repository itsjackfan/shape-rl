"""Read fixed-policy success from the observed hidden-state sequence.

B prefixes, L padded policy-input positions, T response blocks, D policy width,
H adapter width. The reader consumes only causal block means and endpoint states.
Its future heads support offline training; scalar inference never calls them.
"""
import torch
from torch import nn
from torch.nn import functional as F


class BlockEncoder(nn.Module):
    def __init__(self, width, hidden=128, context_blocks=16, dropout=.1):
        super().__init__()
        self.input_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.project = nn.Linear(width, hidden)
        self.position = nn.Parameter(torch.randn(context_blocks + 1, hidden) * .02)
        self.attention = nn.TransformerEncoderLayer(
            hidden, 4, dim_feedforward=4 * hidden, dropout=dropout,
            activation='gelu', batch_first=True, norm_first=True)
        self.output_norm = nn.LayerNorm(hidden)

    def forward(self, context_BTD, mask_BT, endpoint_BD):
        hidden_BTH = self.project(self.input_norm(context_BTD.float()))
        query_B1H = self.project(self.input_norm(endpoint_BD.float()))[:, None]
        tokens_BTH = torch.cat((hidden_BTH, query_B1H), dim=1)
        tokens_BTH = tokens_BTH + self.position[-tokens_BTH.shape[1]:]
        padding_BT = torch.cat((~mask_BT, torch.zeros_like(mask_BT[:, :1])), dim=1)
        encoded_BTH = self.attention(tokens_BTH, src_key_padding_mask=padding_BT)
        return self.output_norm(encoded_BTH[:, -1])


class PredictiveValueAdapter(nn.Module):
    def __init__(self, width, hidden=128, context_blocks=16, windows=4, dropout=.1):
        super().__init__()
        self.encoder = BlockEncoder(width, hidden, context_blocks, dropout)
        self.value = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, 1))
        nn.init.zeros_(self.value[-1].weight)
        nn.init.zeros_(self.value[-1].bias)
        self.window = nn.Parameter(torch.randn(windows, hidden) * .02)
        self.causal_future = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden))
        self.content_future = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, width))
        nn.init.zeros_(self.causal_future[-1].weight)
        nn.init.zeros_(self.causal_future[-1].bias)

    def value_logits(self, context_BTD, mask_BT, endpoint_BD):
        encoded_BH = self.encoder(context_BTD, mask_BT, endpoint_BD)
        return self.value(encoded_BH).squeeze(-1).float()

    def forward(self, context_BTD, mask_BT, endpoint_BD):
        return self.value_logits(context_BTD, mask_BT, endpoint_BD)

    def predict(self, context_BTD, mask_BT, endpoint_BD):
        return self.value_logits(context_BTD, mask_BT, endpoint_BD).sigmoid()

    def forecast(self, encoded_GSH, kind):
        conditioned_GSKH = encoded_GSH[:, :, None] + self.window
        if kind == 'causal':
            return encoded_GSH[:, :, None] + self.causal_future(conditioned_GSKH)
        return self.content_future(conditioned_GSKH)



def prefix_features(normalized_BLD, response_starts_B, response_lengths_B,
                    context_tokens=2048, block_tokens=128):
    """Match cached response-only blocks, including the cache's float16 storage.

    response_starts indexes the first response token in the padded policy input.
    normalized_BLD contains layer-20 outputs after the policy decoder's final RMS norm.
    Endpoint t is input position response_start+t-1 (prompt-last when t=0).
    """
    count, _, width = normalized_BLD.shape
    blocks = context_tokens // block_tokens
    context = normalized_BLD.new_zeros((count, blocks, width), dtype=torch.float32)
    valid = torch.zeros((count, blocks), device=normalized_BLD.device, dtype=torch.bool)
    endpoint = normalized_BLD.new_empty((count, width))
    for i, (start, length) in enumerate(zip(response_starts_B.tolist(), response_lengths_B.tolist(), strict=True)):
        if start < 1 or length < 0 or start + length > normalized_BLD.shape[1]:
            raise ValueError('Invalid causal response position')
        endpoint[i] = normalized_BLD[i, start + length - 1]
        cumulative = F.pad(normalized_BLD[i, start:start + length].float().cumsum(0), (0, 0, 1, 0))
        ends = list(range(length, max(0, length - context_tokens), -block_tokens))[::-1]
        for slot, end in enumerate(ends, start=blocks - len(ends)):
            begin = max(0, end - block_tokens)
            context[i, slot] = (cumulative[end] - cumulative[begin]) / (end - begin)
            valid[i, slot] = True
    return context.to(torch.float16), valid, endpoint.to(torch.float16)


def load_reader(path, device='cpu'):
    """Load an exported, frozen reader and retain its feature provenance."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = PredictiveValueAdapter(**checkpoint['architecture']).to(device)
    model.load_state_dict(checkpoint['state_dict'])
    model.eval().requires_grad_(False)
    return model, checkpoint
