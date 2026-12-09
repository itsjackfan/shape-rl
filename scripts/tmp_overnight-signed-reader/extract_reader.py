"""States of a different, larger reader model along the saved paths (the handoff leaves the reader model free; the policy stays fixed).

The policy's tokens are decoded to text and tokenized again by the reader. Boundary j of a path maps to the last reader token that
ends at or before the boundary's character offset. Z=prefixes, K=saved depths, D=reader width, C=chunks.
Per path: one plain pass (state at every boundary; the reader's log-probability and entropy sums over each chunk's tokens), and one
pass per boundary with the judge question of extract_probe.py appended (state at the last token, log-odds of Yes against No).
  extract_reader.py --dataset DS --policy POLICY_SNAPSHOT --reader READER_SNAPSHOT --output DIR --shards N
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from extract import primary_paths, save
from extract_probe import PROBE_SETS

FRACTIONS = (.4, .5, .6, .75, .9, 1.)
JUDGE = PROBE_SETS['v1']['judge']


@torch.inference_mode()
def forward(model, ids, layers):
    out = model(input_ids=torch.tensor([ids], device='cuda'), output_hidden_states=True, use_cache=False)
    return torch.stack([out.hidden_states[k][0] for k in layers]), out.logits[0]


def main(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok4 = AutoTokenizer.from_pretrained(args.policy, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(args.reader, local_files_only=True)
    paths = [p for split in ('train', 'development', 'test') for p in primary_paths(args.dataset, split)]
    paths.sort(key=lambda p: (-len(p['sol']), p['path_id']))
    mine = paths[args.shard::args.shards]
    model = AutoModelForCausalLM.from_pretrained(args.reader, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    layers = [round(f * model.config.num_hidden_layers) for f in FRACTIONS]
    judge = tok.encode(JUDGE, add_special_tokens=False)
    yes, no = tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]
    print(json.dumps(dict(paths=len(paths), mine=len(mine), layers=layers, judge_tokens=len(judge), yes=tok.decode([yes]), no=tok.decode([no]))), flush=True)
    rows, chunks, seen = [], [], set()
    for i, p in enumerate(mine):
        head = tok4.decode(p['prompt'])
        text = head + tok4.decode(p['sol'])
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids, ends = enc['input_ids'], np.array([b for _, b in enc['offset_mapping']])
        cut = [len(head) + len(tok4.decode(p['sol'][:e])) for e, _ in p['bnd']]
        at = [int(np.searchsorted(ends, c, side='right')) - 1 for c in cut]
        H_KND, logits = forward(model, ids, layers)
        lsm = torch.log_softmax(logits.float(), -1)
        lp = lsm[:-1].gather(1, torch.tensor(ids[1:], device='cuda')[:, None])[:, 0]   # lp[t] = log-probability of token t+1
        ent = -(lsm.exp() * lsm).sum(-1)[:-1]
        for (a, b), (ea, ia), (eb, ib) in zip(zip(at[:-1], at[1:]), p['bnd'][:-1], p['bnd'][1:]):
            x, e = lp[a:b], ent[a:b]
            chunks.append(dict(key=ia + '>' + ib, n=b - a, sum_logp=x.sum().item(), sum_entropy=e.sum().item(), min_logp=x.min().item() if b > a else 0.,
                               below_half=int((x < np.log(.5)).sum()), below_tenth=int((x < np.log(.1)).sum()), sum_ledger=(x + e).sum().item()))
        if i == 0:
            print(json.dumps(dict(example_head=head[-300:], example_tail=tok.decode(ids[at[1] - 20:at[1] + 1]), tokens=len(ids), policy_tokens=len(p['prompt']) + len(p['sol']))), flush=True)
        for (e, pid), a in zip(p['bnd'], at):
            if pid in seen:
                continue
            seen.add(pid)
            J_KND, jl = forward(model, ids[:a + 1] + judge, layers)
            jl = torch.log_softmax(jl[-1].float(), -1)
            rows.append(dict(prefix_id=pid, kind=p['kind'], prompt_id=p['prompt_id'], end=e, reader_tokens=a + 1,
                             plain=H_KND[:, a].to(torch.float16).cpu(), judge=J_KND[:, -1].to(torch.float16).cpu(), yes_minus_no=(jl[yes] - jl[no]).item()))
        if i % 20 == 0:
            print(json.dumps(dict(done=i + 1, of=len(mine), prefixes=len(rows), gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save(dict(rows=rows, chunks=chunks, layers=layers, reader=str(args.reader)), args.output/f'part-{args.shard:02d}.pt')
    print(json.dumps(dict(saved=len(rows), chunks=len(chunks))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--shards', type=int, default=1)
    main(parser.parse_args())
