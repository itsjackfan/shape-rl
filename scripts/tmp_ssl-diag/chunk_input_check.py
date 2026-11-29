"""How much do the chunk arm's inputs differ between chunks? (CPU; the model's input embedding table only.)

Usage: PYTHONPATH=<repo>/src python chunk_input_check.py OUT_JSON

For 256-token chunks of training tries (before the first answer), the mean input embedding is encoded three ways:
centred on the vocabulary mean (the chunk arm as launched on 2026-11-26), centred on the mean of the chunks
themselves, and that with rare tokens weighted up (inverse document frequency over the chunks). Reports the mean
cosine between chunks of different tries of the same problem at the same position (the swap of the arm's control),
between consecutive chunks of one try, and between chunks of different problems. A cosine near 1 means the predictor
cannot tell the chunks apart.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

from credit.data import A_ROOT, load_tries, pool
from credit.encoder import MODEL

SPAN, PROBLEMS = 256, 60


def embedding_table():
    """The model's input embedding table, read from the local model files without loading the model."""
    folder = Path(snapshot_download(MODEL, local_files_only=True))
    for file in sorted(folder.glob('*.safetensors')):
        with safe_open(file, 'pt') as f:
            names = [name for name in f.keys() if name.endswith('embed_tokens.weight')]
            if names:
                return f.get_tensor(names[0]).float()
    raise FileNotFoundError(f'no embed_tokens.weight under {folder}')


def main():
    table_VD = embedding_table()
    data = pool(A_ROOT / 'cache_cue')
    problems = sorted(p for p, v in data.problems.items() if v.split == 'train')[:PROBLEMS]
    prompts = sorted(set(data.meta.prompt_id.values[np.isin(data.pcode_J, problems)]))
    tries = load_tries(prompts, set(data.meta.source.values))
    rows, counts = [], torch.zeros(len(table_VD))
    for p in problems:
        for i in data.problems[p].try_rows_J.tolist():
            response = tries[data.meta.prompt_id.values[i]][2][int(data.meta.g.values[i])]
            for a in range(0, int(data.first_J[i]) - SPAN, SPAN):
                ids = torch.tensor([int(v) for v in response[a:a + SPAN]])
                rows.append((p, i, a, ids))
                counts[ids.unique()] += 1
    idf_V = torch.log(len(rows) / counts.clamp(min=1))
    plain_ND = torch.stack([table_VD[ids].mean(0) for *_, ids in rows])
    weighted_ND = torch.stack([(table_VD[ids] * idf_V[ids, None]).sum(0) / idf_V[ids].sum() for *_, ids in rows])
    codes = {'centred on the vocabulary mean (as launched)': plain_ND - table_VD.mean(0),
             'centred on the mean chunk': plain_ND - plain_ND.mean(0),
             'rare tokens weighted up, centred on the mean chunk': weighted_ND - weighted_ND.mean(0)}
    p_N, i_N, a_N = (np.array(x) for x in zip(*[(p, i, a) for p, i, a, _ in rows]))
    rng = np.random.default_rng(0)
    first_N, second_N = rng.integers(len(rows), size=200000), rng.integers(len(rows), size=200000)
    kinds = {'swap: other try, same problem and position': (p_N[first_N] == p_N[second_N]) & (i_N[first_N] != i_N[second_N]) & (a_N[first_N] == a_N[second_N]),
             'other problem': p_N[first_N] != p_N[second_N]}
    out = {'chunks': len(rows), 'problems': len(problems)}
    for name, code_ND in codes.items():
        unit_ND = torch.nn.functional.normalize(code_ND, dim=-1)
        cosine_K = (unit_ND[first_N] * unit_ND[second_N]).sum(1).numpy()
        nxt = np.nonzero((i_N[:-1] == i_N[1:]) & (a_N[1:] == a_N[:-1] + SPAN))[0]
        out[name] = {'next chunk of the same try': round(float((unit_ND[nxt] * unit_ND[nxt + 1]).sum(1).mean()), 4),
                     **{kind: (round(float(cosine_K[mask].mean()), 4), int(mask.sum())) for kind, mask in kinds.items()}}
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
