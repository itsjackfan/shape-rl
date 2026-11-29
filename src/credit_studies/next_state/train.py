"""Train three forecasts of the ordinary layer-16 state 512 tokens after a prefix. Each minimizes mean squared error
over windows and state coordinates. The text input is the last-token state of the intervening span read in isolation.

text and zero_text start with the same encoder f and predictor. Both read f of the standardized prefix state.
text also reads the span state, while zero_text fills those inputs with zeros. text_only reads just the span state.
Two checking yardsticks copy the current state or predict the training target mean.

Fit on rows marked train. For text and zero_text, select each encoder by its mean squared error over all remaining
rows, including val and test rows when present. losses.jsonl records batch losses, checking errors and selected passes.
model_text.pt and model_zero_text.pt keep the selected encoders. model_random.pt keeps the initial encoder.
Each exports f, the training-prefix mean mu and the coordinatewise population standard deviation plus 0.001 as sd.
Apply f((h - mu) / sd) to a prefix without future text. pca.pt holds mu and the leading 256 directions of centred,
unscaled training prefix states.

N windows, B batch rows, L layers, D state width, Z encoder width.

Usage: python -m credit_studies.next_state.train CHUNKS_DIR OUTPUT SHARD ...
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from credit_studies.next_state.chunk_states import A_ROOT, LAYER, LAYER_SLOT, PLAIN

from credit_studies.spr.cat_train import Forecast

BATCH = 256
# The hidden width bounds the rank of the centered predictions after the final linear map.
HIDDEN = 1024


def predictor(inputs, width):
    return nn.Sequential(nn.Linear(inputs, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, width))


class JointForecast(nn.Module):
    def __init__(self, initial, mu_D, sd_D):
        super().__init__()
        self.f = copy.deepcopy(initial.f)
        self.register_buffer('mu_D', mu_D)
        self.register_buffer('sd_D', sd_D)
        self.predictor = predictor(256 + len(mu_D), len(mu_D))

    def encode(self, prefix_BD):
        return self.f((prefix_BD - self.mu_D) / self.sd_D)

    def forward(self, prefix_BD, text_BD):
        return self.predictor(torch.cat((self.encode(prefix_BD), text_BD), dim=-1))

    def save_encoder(self, output, name, initial):
        # Keep a complete Forecast state dictionary so the encoder loads into the same architecture.
        state = initial.state_dict()
        state.update({f'f.{key}': value.cpu() for key, value in self.f.state_dict().items()})
        torch.save({'state': state, 'mu': self.mu_D.cpu().numpy(), 'sd': self.sd_D.cpu().numpy(),
                    'layer': LAYER, 'random': name == 'random', 'kind': 'spr'}, output / f'model_{name}.pt')


class Forecasts(nn.ModuleDict):
    def __init__(self, initial, mu_D, sd_D):
        joint = JointForecast(initial, mu_D, sd_D)
        super().__init__({'text': joint, 'zero_text': copy.deepcopy(joint), 'text_only': predictor(len(mu_D), len(mu_D))})

    def forward(self, prefix_BD, text_BD):
        return {
            'text': self['text'](prefix_BD, text_BD),
            'zero_text': self['zero_text'](prefix_BD, torch.zeros_like(text_BD)),
            'text_only': self['text_only'](text_BD),
        }


def load_rows(chunks, shards, device, plain=PLAIN):
    parts = []
    for shard in shards:
        states_NLD = np.load(plain / f'states_{shard}.npy', mmap_mode='r')
        with np.load(chunks / f'shard_{shard}.npz') as saved:
            prefix_ND = states_NLD[saved['prefix'], LAYER_SLOT]
            later_ND = states_NLD[saved['later'], LAYER_SLOT]
            parts.append((prefix_ND, saved['text'], later_ND, saved['train']))
    return tuple(torch.from_numpy(np.concatenate(column)).to(device) for column in zip(*parts))


def batch(states, rows_B):
    return (state_ND[rows_B].float() for state_ND in states)


@torch.inference_mode()
def checking_errors(models, states, checking_N, mean_D):
    totals = {}
    for rows_B in checking_N.split(BATCH):
        prefix_BD, text_BD, later_BD = batch(states, rows_B)
        predictions = models(prefix_BD, text_BD)
        predictions.update(current_state=prefix_BD, training_mean=mean_D.expand_as(later_BD))
        for name, prediction_BD in predictions.items():
            error = F.mse_loss(prediction_BD, later_BD)
            totals[name] = totals.get(name, 0) + len(rows_B) * error
    return {f'{name}_check_mse': total.item() / len(checking_N) for name, total in totals.items()}


def fit(models, initial, states, training_N, checking_N, output, log):
    optimizer = torch.optim.Adam(models.parameters(), lr=0.001)
    mean_D = states[2][training_N].mean(dim=0, dtype=torch.float32)
    best = {}
    for epoch in range(1, 11):
        order_N = training_N[torch.randperm(len(training_N), device=training_N.device)]
        for update, rows_B in enumerate(order_N.split(BATCH), start=1):
            prefix_BD, text_BD, later_BD = batch(states, rows_B)
            predictions = models(prefix_BD, text_BD)
            losses = {f'{name}_train_mse': F.mse_loss(pred_BD, later_BD) for name, pred_BD in predictions.items()}
            optimizer.zero_grad()
            sum(losses.values()).backward()
            optimizer.step()
            log({'pass': epoch, 'batch': update, 'rows': len(rows_B), **{k: v.item() for k, v in losses.items()}})

        checks = checking_errors(models, states, checking_N, mean_D)
        log({'pass': epoch, 'rows': len(checking_N), **checks})
        for name in ('text', 'zero_text'):
            error = checks[f'{name}_check_mse']
            if name not in best or error < best[name][0]:
                best[name] = error, epoch
                models[name].save_encoder(output, name, initial)
    for name, (error, epoch) in best.items():
        log({'encoder': name, 'selected_pass': epoch, 'rows': len(checking_N), 'selected_check_mse': error})


def train(arrays, output):
    prefix_ND, text_ND, later_ND, train_N = arrays
    training_N = torch.where(train_N)[0]
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'losses.jsonl').open('x', buffering=1) as file:
        def log(record):
            file.write(json.dumps(record, allow_nan=False) + '\n')

        raw_ND = prefix_ND[training_N].float()
        sd_D, mu_D = torch.std_mean(raw_ND, dim=0, correction=0)
        sd_D = sd_D + 1e-3
        centered_ND = raw_ND.sub_(mu_D)
        _, vectors_DD = torch.linalg.eigh(centered_ND.T @ centered_ND)
        basis_DZ = vectors_DD.flip([1])[:, :256].contiguous()
        torch.save({'mu': mu_D.cpu(), 'basis': basis_DZ.cpu()}, output / 'pca.pt')
        del raw_ND, centered_ND

        torch.manual_seed(0)
        initial = Forecast(D=len(mu_D))
        models = Forecasts(initial, mu_D, sd_D).to(prefix_ND.device)
        models['text'].save_encoder(output, 'random', initial)
        fit(models, initial, (prefix_ND, text_ND, later_ND), training_N, torch.where(~train_N)[0], output, log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('chunks', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('shards', type=int, nargs='+')
    args = parser.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train(load_rows(args.chunks, args.shards, device), args.output)


if __name__ == '__main__':
    main()
