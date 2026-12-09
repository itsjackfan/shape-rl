"""The reader's pass on the sampler's inference engine: letter forecasts of the folded reader (mcq_merge.py) at every measured
prefix, and their GPU-seconds. Z=prefixes, O=option letters.

A request is a prefix with the answer cue and its place along its rollout. Place j of every rollout is read together after
place j - 1, so each prefix finds its rollout's earlier prefix in the engine's cache and a rollout costs about one read of its
tokens. One new token per request; the log-probabilities of the option letters come from the engine's top --top tokens (a
letter outside them counts as probability zero).
--endings draws 64 endings at --dense chunk ends on the same engine, for the cost of one new token of an ending (outcomes are
not kept). The reader's cost in endings = its seconds / (seconds per new token x --ending-tokens).
  mcq_fast.py --model FOLDED --requests ROOT/reader-requests.jsonl --compare soup.pt --endings REQUESTS --output DIR
"""
import argparse
import json
import time
from pathlib import Path

import torch

from mcq_sample import CAP, STOPS

LETTERS = 'ABCDEFGHIJ'


def main(args):
    from vllm import LLM, SamplingParams
    rows = [r for r in map(json.loads, args.requests.open()) if r['side'] != 'fit']   # the folded reader trained on fitting questions: they keep their saved, cross-fitted reads
    llm = LLM(model=args.model, dtype='bfloat16', seed=0, gpu_memory_utilization=.9, enable_prefix_caching=True,
              max_num_seqs=args.max_seqs, max_model_len=CAP + 2048, max_logprobs=args.top)
    tok = llm.get_tokenizer()
    keep = [tok.encode(l, add_special_tokens=False)[0] for l in LETTERS]
    one = SamplingParams(temperature=0., max_tokens=1, logprobs=args.top, detokenize=False)
    llm.generate([dict(prompt_token_ids=r['prompt_ids'][::-1]) for r in rows[:32]], one)   # warm-up on reversed prompts: no real prefix is cached
    probs, waves, missing = {}, [], 0
    for j in sorted({r['wave'] for r in rows}):
        wave = [r for r in rows if r['wave'] == j]
        t0 = time.time()
        outs = llm.generate([dict(prompt_token_ids=r['prompt_ids']) for r in wave], one)
        waves.append(dict(place=j, prefixes=len(wave), prompt_tokens=sum(len(r['prompt_ids']) for r in wave), seconds=time.time() - t0))
        print(json.dumps(waves[-1]), flush=True)
        for r, o in zip(wave, outs):
            top = o.outputs[0].logprobs[0]
            lp = torch.tensor([top[k].logprob if k in top else -float('inf') for k in keep[:r['options']]], dtype=torch.double)
            missing += int(torch.isinf(lp).sum())
            probs[r['rid']] = torch.zeros(11)
            probs[r['rid']][:r['options']] = torch.softmax(lp, -1).float()
    inner = sum(':' in p and not p.endswith(':final') for p in probs)
    out = dict(prefixes=len(probs), chunk_ends_inside=inner, letters_outside_top=missing, seconds=sum(w['seconds'] for w in waves), waves=waves)
    out['seconds_per_chunk_end_inside'] = out['seconds'] / inner
    args.output.mkdir(parents=True, exist_ok=True)
    if args.compare:
        saved = torch.load(args.compare, weights_only=False)
        at = {p: i for i, p in enumerate(saved['pid'])}
        change = torch.stack([(probs[p] - saved['probs'][at[p]]).abs().max() for p in probs if p in at])
        out['against_saved_reads'] = dict(prefixes=len(change), largest_change=float(change.max()), mean_largest_change=float(change.mean()),
                                          share_above_hundredth=float((change > .01).float().mean()), share_above_tenth=float((change > .1).float().mean()))
        out['kept_saved_reads'] = sum(p not in probs for p in saved['pid'])
        probs.update({p: saved['probs'][i] for p, i in at.items() if p not in probs})
    pid = sorted(probs)
    torch.save(dict(arm='soup', head='forecast', pid=pid, probs=torch.stack([probs[p] for p in pid]), value=torch.zeros(len(pid))), args.output/'soup.pt')
    if args.endings:
        block = [json.loads(line) for line in args.endings.open()][:args.dense]
        params = [SamplingParams(n=64, temperature=1., top_p=1., seed=r['seed'], max_tokens=args.cap - r.get('used', 0), stop_token_ids=STOPS, detokenize=False)
                  for r in block]
        t0 = time.time()
        outs = llm.generate([dict(prompt_token_ids=r['prompt_ids']) for r in block], params)
        seconds, new = time.time() - t0, sum(len(c.token_ids) for o in outs for c in o.outputs)
        out['endings'] = dict(chunk_ends=len(block), new_tokens=new, seconds=seconds, seconds_per_new_token=seconds / new)
        out['reader_cost_in_endings_per_chunk_end_inside'] = out['seconds_per_chunk_end_inside'] / (seconds / new * args.ending_tokens)
    print(json.dumps({k: v for k, v in out.items() if k != 'waves'}), flush=True)
    (args.output/'cost.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--requests', type=Path, required=True)
    parser.add_argument('--compare', type=Path, help='saved reads of the same prefixes (soup.pt of mcq_adapt.py)')
    parser.add_argument('--endings', type=Path, help='ending requests, for the cost of an ending on this engine')
    parser.add_argument('--dense', type=int, default=32)
    parser.add_argument('--ending-tokens', type=float, default=819., help="mean new tokens of one of the policy's endings")
    parser.add_argument('--cap', type=int, default=4096)
    parser.add_argument('--top', type=int, default=64)
    parser.add_argument('--max-seqs', type=int, default=256)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
