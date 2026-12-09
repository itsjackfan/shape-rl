"""A larger reader that is told the reference answer: an upper reference for a reader that has its own estimate of the answer.

The reader runs once along each saved path with a key-value cache (text mapping of extract_reader.py). At every measured boundary
each judge question is appended, read and removed from the cache again. Z=prefixes, K=saved depths, D=reader width.
Questions: the judge question of extract_probe.py (no answer) and three that first state the reference answer.
A deployed reader does not have the reference answer; this run measures what knowing the right answer would be worth.
  extract_answer_judge.py --dataset DS --policy POLICY_SNAPSHOT --reader READER_SNAPSHOT --output DIR --shards N
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from extract import primary_paths, save
from extract_probe import PROBE_SETS, ask
from extract_reader import FRACTIONS

KNOWN = 'The correct final answer to this problem is {answer}. '
PROBES = dict(
    judge=PROBE_SETS['v1']['judge'],
    on_track=ask(KNOWN + 'Is the reasoning so far correct and on track to reach that answer? Answer with one word: Yes or No.'),
    reached=ask(KNOWN + 'Has the reasoning so far already arrived at that answer? Answer with one word: Yes or No.'),
    mistake=ask(KNOWN + 'Does the reasoning so far contain a mistake that leads away from that answer? Answer with one word: Yes or No.'))


@torch.inference_mode()
def main(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok4 = AutoTokenizer.from_pretrained(args.policy, local_files_only=True)
    tok = AutoTokenizer.from_pretrained(args.reader, local_files_only=True)
    gold = {}
    for split in ('train', 'development', 'test'):
        for line in (args.dataset/'full'/split/'questions.jsonl').read_text().splitlines():
            r = json.loads(line)
            gold[r['prompt_id']] = r['gold']
    paths = [p for split in ('train', 'development', 'test') for p in primary_paths(args.dataset, split)]
    paths.sort(key=lambda p: (-len(p['sol']), p['path_id']))
    mine = paths[args.shard::args.shards]
    model = AutoModelForCausalLM.from_pretrained(args.reader, local_files_only=True, dtype=torch.bfloat16).to('cuda').eval()
    layers = [round(f * model.config.num_hidden_layers) for f in FRACTIONS]
    yes, no = tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]
    print(json.dumps(dict(paths=len(paths), mine=len(mine), layers=layers, probes=list(PROBES))), flush=True)
    run = lambda ids, cache, **kw: model(input_ids=torch.tensor([ids], device='cuda'), past_key_values=cache, use_cache=True, **kw)
    read = lambda out: (torch.stack([out.hidden_states[k][0, -1] for k in layers]), torch.log_softmax(out.logits[0, -1].float(), -1))
    rows, seen = [], set()
    for i, p in enumerate(mine):
        head = tok4.decode(p['prompt'])
        enc = tok(head + tok4.decode(p['sol']), add_special_tokens=False, return_offsets_mapping=True)
        ids, ends = enc['input_ids'], np.array([b for _, b in enc['offset_mapping']])
        at = [int(np.searchsorted(ends, len(head) + len(tok4.decode(p['sol'][:e])), side='right')) - 1 for e, _ in p['bnd']]
        probes = {k: tok.encode(v.replace('{answer}', gold[p['prompt_id']]), add_special_tokens=False) for k, v in PROBES.items()}
        cache, done = None, 0
        for j, ((e, pid), a) in enumerate(zip(p['bnd'], at)):
            if a + 1 > done:
                cache = run(ids[done:a + 1], cache).past_key_values
                done = a + 1
            if pid in seen:
                continue
            seen.add(pid)
            row = dict(prefix_id=pid, kind=p['kind'], prompt_id=p['prompt_id'], end=e, reader_tokens=done, state={}, yes_minus_no={})
            for k, q in probes.items():
                out = run(q, cache, output_hidden_states=True)
                h, lsm = read(out)
                row['state'][k], row['yes_minus_no'][k] = h.to(torch.float16).cpu(), (lsm[yes] - lsm[no]).item()
                cache = out.past_key_values
                cache.crop(-len(q))
            rows.append(row)
            if i == 0 and j == len(at) // 2:   # the cached read against one uncached pass
                h0, l0 = read(run(ids[:done] + q, None, output_hidden_states=True))   # q, h, lsm: the last question asked
                print(json.dumps(dict(example=tok.decode((ids[:done] + q)[-70:]), tokens=done, cache_length=cache.get_seq_length(),
                                      state_relative_difference=((h - h0).float().norm() / h0.float().norm()).item(),
                                      yes_minus_no=[(lsm[yes] - lsm[no]).item(), (l0[yes] - l0[no]).item()])), flush=True)
        if i % 20 == 0:
            print(json.dumps(dict(done=i + 1, of=len(mine), prefixes=len(rows), gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save(dict(rows=rows, layers=layers, probes=PROBES, reader=str(args.reader)), args.output/f'part-{args.shard:02d}.pt')
    print(json.dumps(dict(saved=len(rows))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--reader', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--shards', type=int, default=1)
    main(parser.parse_args())
