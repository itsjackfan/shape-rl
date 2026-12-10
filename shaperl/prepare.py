"""Build the measured rollouts: a group of rollouts per question, and many graded continuations from every chunk end.

    python -m shaperl.prepare --model Qwen/Qwen3.5-4B --output data
"""
import argparse
import random
from collections import defaultdict

from shaperl.data import boxed_letter, chunk_ends, supergpqa, write_jsonl


def sample(llm, prompts, limits, n, seed):
    """n draws per prompt at temperature 1, each at most limits[i] tokens long."""
    from vllm import SamplingParams
    params = [SamplingParams(n=n, temperature=1., max_tokens=m, seed=seed + i, detokenize=False) for i, m in enumerate(limits)]
    outputs = llm.generate([dict(prompt_token_ids=p) for p in prompts], params)
    return [[list(c.token_ids) for c in o.outputs] for o in outputs]


def questions_by_field(tokenizer, per_field, rng):
    by_field = defaultdict(list)
    for q in supergpqa(tokenizer):
        by_field[q['field']].append(q)
    return [q for qs in by_field.values() for q in rng.sample(qs, min(len(qs), per_field))]


def main(args):
    from transformers import AutoTokenizer
    from vllm import LLM
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    letter = lambda tokens: boxed_letter(tokenizer.decode(tokens))
    questions = questions_by_field(tokenizer, args.per_field, random.Random(args.seed))
    prompts = [tokenizer.encode(q['prompt'], add_special_tokens=False) for q in questions]
    llm = LLM(model=args.model, dtype='bfloat16', seed=args.seed, enable_prefix_caching=True,
              max_model_len=max(map(len, prompts)) + args.max_tokens)

    screen = sample(llm, prompts, [args.max_tokens] * len(prompts), args.group, args.seed)
    mixed = [i for i, draws in enumerate(screen) if 0 < sum(letter(d) == questions[i]['answer'] for d in draws) < args.group]
    rollouts = sample(llm, [prompts[i] for i in mixed], [args.max_tokens] * len(mixed), args.continuations, args.seed + 1)
    write_jsonl(f'{args.output}/rollouts.jsonl', [
        dict(question=questions[i]['id'], split=questions[i]['split'], options=questions[i]['options'], prompt_ids=prompts[i], draws=draws)
        for i, draws in zip(mixed, rollouts)])

    records = []
    for i, draws in zip(mixed, rollouts):
        q, letters = questions[i], ''.join(letter(d) for d in draws)
        candidates = [(r, chunk_ends([tokenizer.decode([t]) for t in draws[r]])) for r in range(args.group)]
        for r, ends in [c for c in candidates if c[1]][:args.per_question]:
            records.append(dict(question=q['id'], field=q['field'], split=q['split'], options=q['options'], answer=q['answer'],
                                prompt_ids=prompts[i], rollout=r, tokens=draws[r], ends=ends, letter=letters[r],
                                group=letters[:args.group], question_rollouts=letters))

    prefixes = [r['prompt_ids'] + r['tokens'][:e] for r in records for e in r['ends']]
    limits = [args.max_tokens - e for r in records for e in r['ends']]
    continuations = iter(sample(llm, prefixes, limits, args.continuations, args.seed + 2))
    for r in records:
        draws = [next(continuations) for _ in r['ends']]
        r['continuations'] = [''.join(letter(d) for d in ds) for ds in draws]
        r['continuation_tokens'] = [[len(d) for d in ds] for ds in draws]
    write_jsonl(f'{args.output}/measured.jsonl', records)
    chunks = sum(len(r['ends']) for r in records)
    print(f'{len(records)} measured rollouts, {chunks} chunk ends, {len(mixed)} questions with mixed outcomes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', required=True, help='folder for rollouts.jsonl and measured.jsonl')
    parser.add_argument('--per-field', type=int, default=21)
    parser.add_argument('--per-question', type=int, default=2, help='measured rollouts per question')
    parser.add_argument('--group', type=int, default=8)
    parser.add_argument('--continuations', type=int, default=64)
    parser.add_argument('--max-tokens', type=int, default=4096, help='response length limit, continuations included')
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
