"""Train cue adapters to regress changes in correctness probability.
B: chunk batch size.
D: hidden width.
"""
import argparse
import json
import time

import numpy as np
import torch
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F

from shape_rl import paths
from shape_rl.tracking import WandbLogger
from .delta_data import baseline_scores, metrics, split_indices
from .delta_source import load_spr


def read_trace(encoder, trace, rows):
    positions = sorted(set(rows.a) | set(rows.a + rows.w))
    return encoder.read(trace['prompt_ids'], trace['ids'], positions[-1], positions)


def predict(encoder, head, handle, rows, grad):
    items = [(handle, int(position)) for row in rows.itertuples() for position in (row.a, row.a + row.w)]
    states_BD = encoder.cue(items, grad=grad)
    with torch.set_grad_enabled(grad):
        return head(states_BD.reshape(len(rows), 2 * encoder.width))[:, 0]


@torch.no_grad()
def evaluate(encoder, head, data, indices, batch_size):
    chunks = data['chunks']
    predictions = np.empty(len(chunks), dtype=np.float32)
    for trace_id, rows in chunks.iloc[indices].groupby('trace_id', sort=False):
        handle = read_trace(encoder, data['traces'][trace_id], rows)
        for start in range(0, len(rows), batch_size):
            batch = rows.iloc[start:start + batch_size]
            predictions[batch.index] = predict(encoder, head, handle, batch, False).cpu().numpy()
    return metrics(chunks, predictions[indices], indices)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/credit/delta.yaml')
    parser.add_argument('--spr-root', required=True)
    parser.add_argument('--code')
    args = parser.parse_args()
    cfg = OmegaConf.load(args.config)
    cfg.exp = paths.exp_name()
    cfg.spr_root = args.spr_root
    cfg.code = args.code
    paths.guard(cfg)
    out = paths.run_dir(cfg)
    out.mkdir(parents=True, exist_ok=False)
    OmegaConf.save(cfg, out / 'config.yaml', resolve=True)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    data = load_spr(args.spr_root)
    chunks = data['chunks']
    fit, val, test = split_indices(chunks)
    if cfg.prompt_fraction < 1:
        prompts = chunks.prompt_id.unique()
        kept = np.random.default_rng(cfg.seed).choice(prompts, int(len(prompts) * cfg.prompt_fraction), replace=False)
        fit, val, test = (indices[np.isin(chunks.prompt_id.values[indices], kept)] for indices in (fit, val, test))
    results = baseline_scores(data, fit, test)
    np.savez(out / 'splits.npz', fit=fit, val=val, test=test)
    from .encoder import Encoder
    encoder = Encoder(r=cfg.rank, alpha=cfg.rank, model_path=data['model'], read_layer=data['read_layer'])
    head = nn.Linear(2 * encoder.width, 1).to(encoder.dev)
    optimizer = torch.optim.AdamW([*encoder.params(), *head.parameters()], lr=cfg.lr, weight_decay=cfg.weight_decay)
    logger = WandbLogger(cfg, out)
    for name, scores in results.items():
        logger.log({f'test/{name}/{key}': value for key, value in scores.items()})
    best = -float('inf')
    results['epochs'] = []
    groups = list(chunks.iloc[fit].groupby('trace_id', sort=False))
    for epoch in range(cfg.epochs):
        total, count, steps, started = 0., 0, 0, time.perf_counter()
        for group in rng.permutation(len(groups)):
            trace_id, rows = groups[group]
            rows = rows.iloc[rng.permutation(len(rows))]
            handle = read_trace(encoder, data['traces'][trace_id], rows)
            for start in range(0, len(rows), cfg.batch_size):
                batch = rows.iloc[start:start + cfg.batch_size]
                prediction_B = predict(encoder, head, handle, batch, True)
                target_B = torch.tensor(batch.A_cur.values, device=encoder.dev, dtype=torch.float32)
                loss = F.mse_loss(prediction_B, target_B)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total += loss.item() * len(batch)
                count += len(batch)
                steps += 1
                if steps % cfg.log_every == 0:
                    rate = count / (time.perf_counter() - started)
                    logger.log({'progress/chunks': epoch * len(fit) + count, 'train/running_loss': total / count,
                                'perf/chunks_per_sec': rate})
                    print(f'epoch {epoch + 1}: {count}/{len(fit)} chunks, {rate:.2f}/s, '
                          f'epoch eta {(len(fit) - count) / rate / 3600:.1f}h', flush=True)
        validation = evaluate(encoder, head, data, val, cfg.batch_size)
        record = {'epoch': epoch + 1, 'mse': total / count, 'val': validation}
        results['epochs'].append(record)
        logger.log({'progress/epoch': epoch + 1, 'train/loss': total / count,
                    **{f'test/validation/{key}': value for key, value in validation.items()}})
        print(json.dumps(record), flush=True)
        if validation['spearman'] > best:
            best = validation['spearman']
            torch.save({**encoder.state_dict(), 'head': head.state_dict(), 'model': data['model'],
                        'read_layer': data['read_layer'], 'epoch': epoch + 1,
                        'config': OmegaConf.to_container(cfg, resolve=True)}, out / 'best.pt')
            results['selected'] = record
        (out / 'metrics.json').write_text(json.dumps(results, indent=2))
    saved = torch.load(out / 'best.pt', weights_only=False, map_location='cpu')
    encoder.load_state_dict(saved)
    head.load_state_dict(saved['head'])
    results['selected']['test'] = evaluate(encoder, head, data, test, cfg.batch_size)
    logger.log({f'test/{key}': value for key, value in results['selected']['test'].items()})
    (out / 'metrics.json').write_text(json.dumps(results, indent=2))
    logger.finish()


if __name__ == '__main__':
    main()
