"""Score a delta reader on its held-out test split through the online reader, then break the predictions down.
The scores should match the test scores delta_train saved for the same checkpoint: that checks the online reader.
Tables compare predictions with labels by response correctness, response length and label size.
Writes RUN_DIR/offline_<checkpoint>.parquet with one row per test chunk.
Usage: PYTHONPATH=src python scripts/tmp_ssl-diag/delta_offline.py RUN_DIR [CHECKPOINT]"""
import json
from pathlib import Path
import sys

import numpy as np
from omegaconf import OmegaConf
import pandas as pd
from scipy.stats import spearmanr


def trace_rewards(root):
    cfg = OmegaConf.load(Path(root) / 'chunkattr-causal-advantage/paragraphs-2500-n64/config.yaml')
    files = sorted((Path(cfg.output_root) / cfg.attr.data / 'rollout').glob('s*.prompts.parquet'))
    return {f'{row.prompt_id}_{i}': int(reward) for file in files
            for row in pd.read_parquet(file, columns=['prompt_id', 'sample_rewards']).itertuples()
            for i, reward in enumerate(row.sample_rewards)}


def table(frame, by):
    rows = [dict(group=name, chunks=len(group), label_mean=group.A_cur.mean(), pred_mean=group.pred.mean(),
                 label_below_minus_005=(group.A_cur < -.05).mean(), pred_below_minus_005=(group.pred < -.05).mean(),
                 pred_below_zero=(group.pred < 0).mean(), spearman=spearmanr(group.pred, group.A_cur).statistic)
            for name, group in frame.groupby(by, observed=True)]
    return pd.DataFrame(rows).set_index('group').round(3).to_string()


def main():
    import torch

    from credit.delta_data import metrics, split_indices
    from credit.delta_reader import DeltaReader
    from credit.delta_source import load_spr
    from shape_rl.flops import FlopModel

    run, name = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else 'best.pt'
    out = run / f'offline_{Path(name).stem}.parquet'
    assert not out.exists(), out
    cfg = OmegaConf.load(run / 'config.yaml')
    data = load_spr(cfg.spr_root, read_states=False)
    chunks = data['chunks']
    test = split_indices(chunks, cfg.get('prompt_fraction', 1.), cfg.seed)[2]
    assert np.array_equal(test, np.load(run / 'splits.npz')['test']), 'test split differs from the saved one'
    reader = DeltaReader(run / name, torch.device('cuda:0'), FlopModel(data['model']), 4)
    frame = chunks.iloc[test].copy()
    predictions = {}
    groups = frame.groupby('trace_id', sort=False)
    for count, (trace_id, rows) in enumerate(groups):
        trace = data['traces'][trace_id]
        length = round(float(np.exp(rows.logT.iloc[0])))
        spans = {(begin, end): delta for begin, end, delta in reader.deltas(trace['prompt_ids'], trace['ids'][:length])}
        for row in rows.itertuples():
            predictions[row.Index] = spans[(row.a, row.a + row.w)]
        if count % 100 == 0:
            print(f'{count}/{len(groups)} traces', flush=True)
    frame['pred'] = pd.Series(predictions)
    frame['tokens'] = np.exp(frame.logT).round().astype(int)
    frame['response'] = frame.trace_id.map(trace_rewards(cfg.spr_root)).map({1: 'correct', 0: 'incorrect'})
    frame['length'] = pd.cut(frame.tokens, [0, 512, 2048, 10 ** 6], labels=['<=512', '513-2048', '>2048'])
    frame['label'] = pd.cut(frame.A_cur, [-2, -.05, .05, .25, 2],
                            labels=['below -0.05', 'within 0.05', '0.05 to 0.25', 'above 0.25'])
    frame.to_parquet(out)

    saved = json.loads((run / 'metrics.json').read_text()).get('selected', {})
    print('online reader, test split:', json.dumps(metrics(chunks, frame.pred.values, test)))
    print(f"saved by delta_train (epoch {saved.get('epoch')}, comparable only for its final best.pt):",
          json.dumps(saved.get('test')))
    print(f'all: label mean {frame.A_cur.mean():.3f}, prediction mean {frame.pred.mean():.3f}, '
          f'predictions below 0: {(frame.pred < 0).mean():.3f}, below -0.05: {(frame.pred < -.05).mean():.3f}')
    for by in ('response', 'length', 'label'):
        print(f'\nby {by}\n{table(frame, by)}')
    print(f'\nby response and length\n{table(frame, ["response", "length"])}')


if __name__ == '__main__':
    main()
