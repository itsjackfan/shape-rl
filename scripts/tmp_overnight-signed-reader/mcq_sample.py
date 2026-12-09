"""Sample continuations of the policy with vLLM, at the settings of the math dataset's sampler (temperature 1, thinking off,
prefix caching; the response limit --cap is counted from the start of the response and defaults to the math dataset's 16,384).

Requests (JSONL): rid, prompt (text) or prompt_ids, used (response tokens already in the prompt), n, seed.
Output (JSONL, one line per request, appended block by block; a restarted shard skips finished requests):
  rid, prompt_ids, draws (n lists of new token ids), finish (n reasons).
  mcq_sample.py --model POLICY_SNAPSHOT --requests JSONL --output DIR --shards N
"""
import argparse
import json
import os
import time
from pathlib import Path

CAP, STOPS, BLOCK = 16384, [248044, 248046], 4096   # BLOCK = sequences per saved block


def main(args):
    from vllm import LLM, SamplingParams
    requests = [json.loads(line) for line in args.requests.open()][args.shard::args.shards]
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output/f'part-{args.shard:03d}.jsonl'
    done = {json.loads(line)['rid'] for line in path.open()} if path.exists() else set()
    todo = [r for r in requests if r['rid'] not in done]
    print(json.dumps(dict(requests=len(requests), finished=len(done), draws_to_go=sum(r['n'] for r in todo))), flush=True)
    if not todo:
        return
    llm = LLM(model=args.model, dtype='bfloat16', seed=0, gpu_memory_utilization=.9, enable_prefix_caching=True,
              max_num_seqs=args.max_seqs, max_model_len=CAP + 2048)
    tok = llm.get_tokenizer()
    t0, tokens = time.time(), 0
    step = max(1, BLOCK // todo[0]['n'])
    for a in range(0, len(todo), step):
        block = todo[a:a + step]
        ids = [r['prompt_ids'] if 'prompt_ids' in r else tok.encode(r['prompt'], add_special_tokens=False) for r in block]
        params = [SamplingParams(n=r['n'], temperature=1., top_p=1., seed=r['seed'], max_tokens=args.cap - r.get('used', 0), stop_token_ids=STOPS,
                                 detokenize=False) for r in block]
        outs = llm.generate([dict(prompt_token_ids=i) for i in ids], params)
        with path.open('a') as f:
            for r, i, o in zip(block, ids, outs):
                draws = [list(c.token_ids) for c in o.outputs]
                tokens += sum(map(len, draws))
                f.write(json.dumps(dict(rid=r['rid'], prompt_ids=i, draws=draws, finish=[c.finish_reason for c in o.outputs])) + '\n')
        first = [list(c.token_ids) for c in outs[0].outputs]
        print(json.dumps(dict(done=a + len(block), of=len(todo), new_tokens=tokens, tokens_per_second=round(tokens / (time.time() - t0)),
                              distinct_draws_of_first_request=len({tuple(d) for d in first}), of_n=len(first))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--requests', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-seqs', type=int, default=256)
    parser.add_argument('--cap', type=int, default=CAP, help='response limit in tokens')
    parser.add_argument('--shard', type=int, default=int(os.environ.get('SLURM_ARRAY_TASK_ID', 0)))
    parser.add_argument('--shards', type=int, default=1)
    main(parser.parse_args())
