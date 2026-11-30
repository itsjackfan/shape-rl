"""Read the original SPR delta cohort directly from its saved artifacts.
N: saved state count.
D: hidden width.
"""
import bisect
from pathlib import Path
import re

import numpy as np
import pandas as pd
from omegaconf import OmegaConf
from safetensors.numpy import load_file
from transformers import AutoConfig, AutoTokenizer


def load_spr(root, read_states=True):
    """Without states, keep every chunk: check the result against the saved split before relying on it."""
    root = Path(root)
    advantage = root / 'chunkattr-causal-advantage/paragraphs-2500-n64'
    states = root / 'chunkattr-adv-probe/all-2500'
    cfg = OmegaConf.load(advantage / 'config.yaml')
    if cfg.attr.generate.n != 64:
        raise ValueError('This ablation requires 64 sampled answers per prefix.')
    labels = pd.concat([pd.read_parquet(file) for file in sorted((advantage / 'attr').glob('s*_c*.parquet'))],
                       ignore_index=True)
    traces = load_traces(cfg, set(labels.trace_id))
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.path)
    vocabulary = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
    boundaries = {trace_id: paragraph_ends(tokenizer, vocabulary, trace['ids']) for trace_id, trace in traces.items()}
    hidden = load_states(states, boundaries) if read_states else dict.fromkeys(boundaries)
    rows, before, after = [], [], []
    for trace_id, group in labels.groupby('trace_id'):
        if trace_id not in hidden:
            continue
        ends, at_hidden = boundaries[trace_id], hidden[trace_id]
        length = int(ends[-1])
        reference = group[group.starts.map(len) == 0].iloc[0]
        probability = {length: reference.p_correct} | {int(starts[0]): value
                                                     for starts, value in zip(group.starts, group.p_correct) if len(starts)}
        # Keep SPR's original cohort, including its next-state availability requirement.
        for index in range(1, len(ends) - 1):
            start, end, next_end = map(int, ends[index - 1:index + 2])
            if read_states and any(position - 1 not in at_hidden for position in (start, end, next_end)):
                continue
            width = end - start
            delta = probability[end] - probability[start] if start in probability and end in probability else np.nan
            rows.append(dict(trace_id=trace_id, prompt_id=traces[trace_id]['prompt_id'], a=start, w=width,
                             rel0=start / length, rel1=end / length, logw=np.log(width), logT=np.log(length),
                             p_before=probability.get(start, np.nan), A_cur=delta))
            if read_states:
                before.append(at_hidden[start - 1])
                after.append(at_hidden[end - 1])
    config = AutoConfig.from_pretrained(cfg.model.path).get_text_config()
    return {'chunks': pd.DataFrame(rows), 'states': np.stack([before, after], axis=1) if read_states else None,
            'traces': traces,
            'model': cfg.model.path, 'read_layer': config.num_hidden_layers}


def load_traces(cfg, wanted):
    traces = {}
    source = Path(cfg.output_root) / cfg.attr.data / 'rollout'
    for file in sorted(source.glob('s*.prompts.parquet')):
        for row in pd.read_parquet(file).itertuples():
            for index, ids in enumerate(row.sample_ids):
                trace_id = f'{row.prompt_id}_{index}'
                if trace_id in wanted:
                    traces[trace_id] = {'prompt_id': row.prompt_id, 'prompt_ids': row.prompt_ids.tolist(), 'ids': ids.tolist()}
    return traces


def paragraph_ends(tokenizer, vocabulary, ids):
    box = tokenizer.decode(ids).rfind('\\boxed')
    cut = bisect.bisect(range(len(ids) + 1), box, key=lambda position: len(tokenizer.decode(ids[:position]))) - 1
    return paragraph_cuts(vocabulary, ids[:cut])


def paragraph_cuts(vocabulary, ids):
    """Return the exclusive end of each paragraph, a span closed by the token that completes a blank line."""
    pieces = [vocabulary[token] for token in ids]
    character_ends = np.cumsum([len(piece) for piece in pieces])
    cuts = sorted({0, len(ids)} | {int(np.searchsorted(character_ends, match.end())) + 1
                                 for match in re.finditer('\n\n', ''.join(pieces))})
    return np.asarray(cuts[1:])


def load_states(source, boundaries):
    needed = {trace_id: set(ends - 1) for trace_id, ends in boundaries.items()}
    hidden = {}
    for file in sorted((source / 'entropy').glob('s*_c*.parquet')):
        rows = pd.read_parquet(file)
        rows = rows[rows.trace_id.isin(needed)]
        if rows.empty:
            continue
        states_ND = load_file(source / 'states' / f'{file.stem}.safetensors')['h']
        for row in rows.itertuples():
            positions = row.s_pos if 's_pos' in rows else range(row.T)
            hidden[row.trace_id] = {int(position): states_ND[row.s_offset + index].astype(np.float32)
                                    for index, position in enumerate(positions) if position in needed[row.trace_id]}
    return hidden
