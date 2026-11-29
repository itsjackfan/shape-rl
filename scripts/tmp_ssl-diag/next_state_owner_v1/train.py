"""Forecast the fixed future state. N: windows, B: batch rows, L: layers, D: state width."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from chunk_states import LAYER_SLOT, PLAIN

BATCH = 256


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.delta = nn.Sequential(nn.Linear(width, 256), nn.ReLU(), nn.Linear(256, width))

    def forward(self, prefix_BD):
        return prefix_BD + self.delta(prefix_BD)


class Forecaster(nn.Module):
    def __init__(self, width, use_text):
        super().__init__()
        self.encoder = Encoder(width)
        self.predictor = nn.Sequential(nn.Linear(2 * width, 256), nn.ReLU(), nn.Linear(256, width))
        self.use_text = use_text

    def forward(self, prefix_BD, text_BD):
        if not self.use_text:
            text_BD = torch.zeros_like(text_BD)
        return self.predictor(torch.cat((self.encoder(prefix_BD), text_BD), dim=-1))

    def save_encoder(self, path):
        torch.save(self.encoder.state_dict(), path)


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
def checking_errors(model, states, checking_N, mean_D):
    totals = mean_D.new_zeros(3)
    for rows_B in checking_N.split(BATCH):
        prefix_BD, text_BD, later_BD = batch(states, rows_B)
        predictions = (model(prefix_BD, text_BD), prefix_BD, mean_D.expand_as(later_BD))
        totals += len(rows_B) * torch.stack([F.mse_loss(pred_BD, later_BD) for pred_BD in predictions])
    return (totals / len(checking_N)).tolist()


def fit(name, states, training_N, checking_N, mean_D, output, log):
    torch.manual_seed(0)
    model = Forecaster(len(mean_D), use_text=name == 'text').to(mean_D.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best = float('inf')
    for epoch in range(1, 11):
        order_N = training_N[torch.randperm(len(training_N), device=mean_D.device)]
        for update, rows_B in enumerate(order_N.split(BATCH), start=1):
            prefix_BD, text_BD, later_BD = batch(states, rows_B)
            loss = F.mse_loss(model(prefix_BD, text_BD), later_BD)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            log({'pass': epoch, 'batch': update, 'rows': len(rows_B), f'{name}_train_mse': loss.item()})

        forecast, current, mean = checking_errors(model, states, checking_N, mean_D)
        log({'pass': epoch, 'rows': len(checking_N), f'{name}_check_mse': forecast,
             'current_state_check_mse': current, 'training_mean_check_mse': mean})
        if forecast < best:
            best, selected = forecast, epoch
            model.save_encoder(output / f'{name}_encoder.pt')
    log({'encoder': name, 'selected_pass': selected, 'rows': len(checking_N), 'selected_check_mse': best})


def train(arrays, output):
    prefix_ND, text_ND, later_ND, train_N = arrays
    states = (prefix_ND, text_ND, later_ND)
    training_N = torch.where(train_N)[0]
    checking_N = torch.where(~train_N)[0]
    mean_D = later_ND[training_N].mean(dim=0, dtype=torch.float32)
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'losses.jsonl').open('x', buffering=1) as file:
        def log(record):
            file.write(json.dumps(record, allow_nan=False) + '\n')

        for name in ('text', 'zero_text'):
            fit(name, states, training_N, checking_N, mean_D, output, log)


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
