"""GPU-seconds of sampled endings when few are drawn per chunk end, on one vLLM engine with mcq_sample.py's settings. Outcomes
are not graded or saved.

--plans N:COUNT ...   each plan draws N endings at its own COUNT chunk ends, taken in file order and disjoint from every other
                      plan, so no plan reads a prefix that another plan cached (is the sampler's pass over the prefix visible?)
--plan JSON --pilot K the cost of a placed plan (mcq_alloc.py --save; its 'plan' names the endings per chunk end): first K
                      endings at every chunk end of the plan, then the further endings where the plan buys any, then 64 endings
                      at the first --dense chunk ends as the dense rate of the same GPU
  mcq_cost.py --model POLICY --requests ROOT/ending-requests.jsonl --plans 64:64 7:585 2:700 64:64 --cap 4096 --output JSON
  mcq_cost.py --model POLICY --requests ROOT/ending-requests.jsonl --plan PLAN.json --pilot 2 --cap 4096 --output JSON
"""
import argparse
import json
import time
from pathlib import Path

from mcq_sample import CAP, STOPS


def main(args):
    from vllm import LLM, SamplingParams
    requests = [json.loads(line) for line in args.requests.open()]
    if args.plan:
        plan = json.loads(args.plan.read_text())['plan']
        mine = [r for r in requests if r['rid'] in plan]
        stages = [('pilot', [(r, args.pilot, 0) for r in mine]), ('placed', [(r, plan[r['rid']] - args.pilot, 500) for r in mine if plan[r['rid']] > args.pilot]),
                  ('dense', [(r, 64, 900) for r in mine[:args.dense]])]
    else:
        stages, a = [], 0
        for text in args.plans:
            n, count = map(int, text.split(':'))
            assert a + count <= len(requests) - 8
            stages.append((text, [(r, n, 0) for r in requests[a:a + count]]))
            a += count
    llm = LLM(model=args.model, dtype='bfloat16', seed=0, gpu_memory_utilization=.9, enable_prefix_caching=True,
              max_num_seqs=args.max_seqs, max_model_len=CAP + 2048)

    def draw(block):
        params = [SamplingParams(n=n, temperature=1., top_p=1., seed=r['seed'] + shift, max_tokens=args.cap - r.get('used', 0), stop_token_ids=STOPS,
                                 detokenize=False) for r, n, shift in block]
        t0 = time.time()
        outs = llm.generate([dict(prompt_token_ids=r['prompt_ids']) for r, _, _ in block], params)
        return time.time() - t0, sum(len(c.token_ids) for o in outs for c in o.outputs)

    draw([(r, 4, 700) for r in requests[-8:]])   # warm-up, not timed
    rows = []
    for name, block in stages:
        seconds, new = draw(block)
        rows.append(dict(stage=name, chunk_ends=len(block), endings=sum(n for _, n, _ in block), prompt_tokens=sum(len(r['prompt_ids']) for r, _, _ in block),
                         new_tokens=new, seconds=seconds, seconds_per_new_token=seconds / new))
        print(json.dumps(rows[-1]), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--requests', type=Path, required=True)
    parser.add_argument('--plans', nargs='+')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--pilot', type=int, default=2)
    parser.add_argument('--dense', type=int, default=64)
    parser.add_argument('--max-seqs', type=int, default=256)
    parser.add_argument('--cap', type=int, default=CAP)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
