"""Frozen-Qwen states after a fixed self-check text appended to each measured prefix (a labeled secondary arm; its tokens count as cost).

B=sequences in a batch, N=padded input tokens, L=33 hidden states, D=2560, A=2 probes, Z=prefixes.
The input is the question, the reasoning up to the prefix endpoint and one fixed probe text. Nothing after the endpoint is used.
"""
import argparse
import json
from pathlib import Path

import torch

from extract import REVISION, alt_paths, primary_paths, save

def ask(question):
    """A new user turn after the unfinished reasoning, then an assistant turn opened the way the dataset prompts open it."""
    return f'<|im_end|>\n<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


PROBE_SETS = dict(
    v1=dict(judge=ask('Is the reasoning so far correct and on track to reach the correct final answer? Answer with one word: Yes or No.'),
            self_check='Quick self-check: is everything above correct so far (yes or no)? Answer:'),
    v2=dict(step_error=ask('Look at the most recent step of the reasoning above. Does that step contain a mistake? Answer with one word: Yes or No.'),
            step_progress=ask('Did the most recent step of the reasoning above bring the solution closer to the correct final answer? Answer with one word: Yes or No.'),
            confidence=ask('How likely is it that this reasoning will end with the correct final answer? Answer with one digit from 0 (certainly wrong) to 9 (certainly correct).')),
    # whole-solution verdicts in other words: the judge question reads contest credit and the last-step questions do not
    v3=dict(judge_final=ask('Will the reasoning above lead to the correct final answer? Answer with one word: Yes or No.'),
            judge_flaw=ask('Is there a flaw anywhere in the reasoning so far that will make the final answer wrong? Answer with one word: Yes or No.'),
            judge_approach=ask('Is the approach taken in the reasoning so far the right way to solve this problem? Answer with one word: Yes or No.'),
            judge_reworded=ask('Check the reasoning above. Is it correct so far and heading toward the right final answer? Answer with one word: Yes or No.'),
            judge_grader=ask('You are grading this solution attempt. Based on the reasoning so far, will the student get the problem right? Answer with one word: Yes or No.')))
TOP = 50


@torch.inference_mode()
def run_batch(lm, head, seqs, device):
    n = [len(s) for s in seqs]
    ids = torch.zeros(len(seqs), max(n), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, :n[i]] = torch.tensor(s, device=device)
    block31 = []
    handle = lm.layers[31].register_forward_hook(lambda m, a, o: block31.append(o))
    try:
        out = lm(input_ids=ids, use_cache=False, output_hidden_states=True)
    finally:
        handle.remove()
    rows, last = torch.arange(len(seqs), device=device), torch.tensor(n, device=device) - 1
    state_BLD = torch.stack([h[rows, last] for h in out.hidden_states[:32]] + [block31[0][rows, last]], 1)
    top = torch.log_softmax(head(out.last_hidden_state[rows, last]).float(), -1).topk(TOP, -1)
    return state_BLD.to(torch.float16).cpu(), top.indices.int().cpu(), top.values.cpu()


def main(args):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    if Path(args.model).name != REVISION:
        raise ValueError('Expected pinned Qwen checkpoint')
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    PROBES = {k: v for k, v in PROBE_SETS[args.set].items() if not args.only or k in args.only}
    probes = {k: tok.encode(v, add_special_tokens=False) for k, v in PROBES.items()}
    prefixes = {}
    for p in [p for split in ('train', 'development', 'test') for p in primary_paths(args.dataset, split)] + list(alt_paths(args.dataset)):
        for end, pid in p['bnd']:
            prefixes.setdefault(pid, dict(prefix_id=pid, kind=p['kind'], prompt_id=p['prompt_id'], ids=p['prompt'] + p['sol'][:end], end=end))
    mine = sorted(prefixes.values(), key=lambda z: (-len(z['ids']), z['prefix_id']))[args.shard::args.shards]
    print(json.dumps(dict(prefixes=len(prefixes), mine=len(mine), tokens=sum(len(probes) * len(z['ids']) for z in mine), probe_tokens={k: len(v) for k, v in probes.items()})), flush=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    lm, head = full.model.language_model, full.get_output_embeddings()
    state, top_id, top_logp, i = [], [], [], 0
    # small GPUs (20 GB slices) get a smaller padded batch
    budget = min(args.batch_tokens, int((torch.cuda.get_device_properties(0).total_memory / 2**30 - 12) * 3000))
    while i < len(mine):
        longest = len(mine[i]['ids']) + max(map(len, probes.values()))
        b = 1 if args.single else max(1, budget // (len(probes) * longest))
        seqs = [z['ids'] + probe for z in mine[i:i + b] for probe in probes.values()]
        try:
            if args.single:   # one sequence per forward pass: the state is then a function of that input alone
                s, ti, tl = (torch.cat(x) for x in zip(*[run_batch(lm, head, [q], 'cuda') for q in seqs]))
            else:
                s, ti, tl = run_batch(lm, head, seqs, 'cuda')
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            if b > 1:
                budget = budget // 2
                print(json.dumps(dict(out_of_memory_at=len(seqs) * longest, new_budget=budget)), flush=True)
                continue
            one = [run_batch(lm, head, [q], 'cuda') for q in seqs]   # a single prefix: its probes one at a time
            s, ti, tl = (torch.cat(x) for x in zip(*one))
        state.append(s.unflatten(0, (-1, len(probes))))
        top_id.append(ti.unflatten(0, (-1, len(probes))))
        top_logp.append(tl.unflatten(0, (-1, len(probes))))
        i += b
        if len(state) % (400 if args.single else 20) == 1:
            print(json.dumps(dict(done=i, of=len(mine), gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save(dict(prefix_id=[z['prefix_id'] for z in mine], kind=[z['kind'] for z in mine], prompt_id=[z['prompt_id'] for z in mine],
              end=[z['end'] for z in mine], state=torch.cat(state), top_id=torch.cat(top_id), top_logp=torch.cat(top_logp),
              probes=PROBES, probe_tokens={k: len(v) for k, v in probes.items()}, single=args.single), args.output/f'part-{args.shard:02d}.pt')
    print(json.dumps(dict(saved=len(mine))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--batch-tokens', type=int, default=48000)
    parser.add_argument('--set', default='v1', choices=sorted(PROBE_SETS))
    parser.add_argument('--only', nargs='*', help='probes of the set to run (default all)')
    parser.add_argument('--single', action='store_true', help='one sequence per forward pass, so no state depends on the batch')
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    main(parser.parse_args())
