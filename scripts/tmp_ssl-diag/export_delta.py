"""Export the existing SPR chunks and raw states without recomputing rollout labels."""
import argparse
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import torch
from transformers import AutoConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--spr', type=Path, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--adv', default='chunkattr-causal-advantage/paragraphs-2500-n64')
    parser.add_argument('--states', default='chunkattr-adv-probe/all-2500')
    args = parser.parse_args()
    sys.path[:0] = [str(args.spr / 'src'), str(args.spr / 'scripts/tmp_spr')]
    import chunkdata
    from shape_rl.belief import load_traces

    chunkdata.ROOT = args.root
    cfg = OmegaConf.load(args.root / args.adv / 'config.yaml')
    if cfg.attr.generate.n != 64:
        raise ValueError('This ablation requires 64 sampled answers per prefix.')
    chunks, before, after, _ = chunkdata.load(args.adv, args.states)
    selected = chunks.has_next.values
    chunks = chunks[selected].reset_index(drop=True)
    traces = load_traces(OmegaConf.merge(cfg, {'shard': 0, 'num_shards': 1}), cfg.attr)
    trace_ids = set(chunks.trace_id)
    traces = {row.trace_id: {'prompt_ids': row.prompt_ids, 'ids': row.ids}
              for row in traces.itertuples() if row.trace_id in trace_ids}
    config = AutoConfig.from_pretrained(cfg.model.path).get_text_config()
    payload = {'chunks': chunks, 'states': np.stack([before, after], axis=1)[selected], 'traces': traces,
               'model': cfg.model.path, 'read_layer': config.num_hidden_layers,
               'source': {'spr': str(args.spr), 'root': str(args.root), 'adv': args.adv, 'states': args.states}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as file:
        torch.save(payload, file)


if __name__ == '__main__':
    main()
