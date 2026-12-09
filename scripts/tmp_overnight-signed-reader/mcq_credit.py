"""The saved GRPO-time credit estimator of the multiple-choice domain: from a rollout's tokens, its own grade, the letters and
grades of its group and graded endings at its chunk ends, to one signed credit per chunk in probability units.
J=endpoints of a rollout (the question alone, every chunk end, the whole rollout), O=option letters, G=value grid.

Per endpoint one forward pass of the policy copy that carries the adapter weight average (mcq_adapt.py soup), with the answer
cue: its letter probabilities forecast the rollout's final answer (the adapters' self-supervised target). The credit read of a
chunk is the change of a value map of that forecast: of the reference letter where a rollout of the group is right (its letter
is then the reference), else of the letter the rollout itself ends with, signed by its own grade. The read moves the value
inside the grid filter of mcq_blend.py, which also holds the group's grades, the own grade and the endings. Every map comes from
mcq_blend.py --reader revealed --size both --save (fitted on the fitting side); --maps is its file for the same k.
With a --maps file of mcq_alloc.py --save the endings are placed: every chunk end gets the pilot, then (per round) every further
ending whose expected cut of the filter's value variance exceeds the saved threshold (mcq_alloc.further). Only the first n
grades of a chunk end's list are read, n being what the plan buys there; the output names n per chunk end (endings_used).
With --pool the rollouts of one question share what their endings say about the value at the question alone (the --tree of
mcq_blend.py and mcq_alloc.py); maps fitted with --tree need it.
The reader's pass runs here (--model, --adapter), or on the sampler's engine: --reads is the soup.pt that mcq_fast.py writes
from the folded reader of mcq_merge.py (prefix ids QUESTION, QUESTION:DRAW:END, QUESTION:DRAW:final; rollout id QUESTION:DRAW).
Rollouts: one JSON line each with id, question, prompt_ids, tokens (the response), ends (chunk ends in response tokens), options
(their count), letter and grade (the rollout's own final letter and grade), group (the [letter, grade] pairs of its group, itself
included) and endings (per chunk end, the grades of its sampled endings in the order drawn: k of them, or as many as the placed
plan may ask for, at most 32). --root DIR --paths N builds these lines from the first N
held-out measured rollouts of a graded cohort folder and writes them beside the output as the example input.
  mcq_credit.py --model POLICY --adapter soup/weights.pt --maps k0.json --rollouts JSONL --output JSONL
  mcq_credit.py --reads fast/soup.pt --maps pilot3-steps32-budget7.7.json --pool --root DIR --paths N --output JSONL
"""
import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from answer_smooth import sigmoid
from hybrid2 import VC_G, beta_kernel
from mcq_alloc import CAP, further
from mcq_blend import LETTERS, credit, posterior, root_message
from mcq_extract import CUES, STOPS, run_batch
from mcq_plan import read_parts
from smoother import JUMP


def forecasts(lm, head, keep_K, seqs, batch_tokens=48000):
    """Letter log-probabilities [N, 10] of the sequences, longest first in batches of batch_tokens, and the GPU seconds per
    pass (the first batch runs once before the clock starts: it carries start-up work)."""
    order, logp, i, spent = sorted(range(len(seqs)), key=lambda k: -len(seqs[k])), torch.zeros(len(seqs), 10), 0, 0.
    run_batch(lm, head, [seqs[k] for k in order[:max(1, batch_tokens // len(seqs[order[0]]))]], keep_K)
    while i < len(order):
        pick = order[i:i + max(1, batch_tokens // len(seqs[order[i]]))]
        torch.cuda.synchronize()
        start = time.perf_counter()
        logp[pick] = run_batch(lm, head, [seqs[k] for k in pick], keep_K)[1]
        torch.cuda.synchronize()
        spent += time.perf_counter() - start
        i += len(pick)
    return logp, spent / len(seqs)


def chain(p_JO, ends, rollout, maps, kernels):
    """One rollout from its letter probabilities [J, options]: the final filter's inputs (outcome likelihoods [J, G], jump chance
    and value shift per chunk), the reader's credit read per chunk, and the endings read per chunk end."""
    m = maps['reader']
    logit = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4))) / 4
    length_J = np.log1p(np.array([len(rollout['prompt_ids']) + e for e in ends], float)) / 10
    marks = np.array(ends[:-1] + [len(rollout['tokens'])], float)   # the last chunk is measured to the rollout's last token, stop token included (mcq_data.load)
    value = lambda letter, w: sigmoid(np.stack([logit(p_JO[:, LETTERS.index(letter)]), length_J], 1), np.array(w))
    reference = [l for l, g in rollout['group'] if g]
    if reference:
        read = m['told']['scale'] * np.diff(value(reference[0], m['told']['value_map']))
    elif rollout['letter']:
        read = (m['own']['scale_right'] if rollout['grade'] else -m['own']['scale_wrong']) * np.diff(value(rollout['letter'], m['own']['value_map']))
    else:
        read = np.zeros(len(ends) - 1)
    rel = (np.diff(marks) / m['mean_tokens'] + abs(read) / m['mean_abs_read']) / 2
    count = lambda grades: VC_G**sum(grades) * (1 - VC_G)**(len(grades) - sum(grades))
    endings = rollout.get('endings') or [[]] * (len(ends) - 2)

    def inputs(n_J, params):
        a, c, _, _, mv = params
        like = np.stack([count([g for _, g in rollout['group']])] + [count(e[:n]) for e, n in zip(endings, n_J)]
                        + [VC_G**50 if rollout['grade'] else (1 - VC_G)**50])
        return like, np.minimum(1., c * (a * rel + 1 - a)), mv * read
    n_J = np.full(len(ends) - 2, maps['pilot'] if 'pilot' in maps else maps['k'])
    if 'pilot' in maps:
        (start, slope), mean, pilot = maps['ending_length']['line'], maps['ending_length']['mean_ending_tokens'], maps['pilot_params']
        weight = (mean / np.maximum(start + slope * (marks[-1] - marks[1:-1]), mean / 10))[:, None] if maps['per_token'] else 1.
        for step in maps['steps']:
            g_JG = posterior(*inputs(n_J, pilot), np.array(m['prior']), kernels.get(pilot[2]), kernels[pilot[3]])
            n_J = np.minimum(n_J + further(g_JG, step, maps['threshold'], weight), CAP)
    return inputs(n_J, maps['params']), read, n_J


def measured(root, n, k):
    questions = {q['qid']: q for q in map(json.loads, (root/'questions.jsonl').open())}
    graded = {r['pid']: r['letters'] for r in map(json.loads, (root/'graded.jsonl').open())}
    drawn = read_parts(root/'root')
    for p in [p for p in map(json.loads, (root/'paths.jsonl').open()) if questions[p['qid']]['side'] != 'fit'][:n]:
        r, q = drawn[p['qid']], questions[p['qid']]
        pair = lambda l: [None if l == '-' else l, int(l == q['gold'])]
        yield dict(id=f"{p['qid']}:{p['draw']}", question=p['qid'], prompt_ids=r['prompt_ids'], tokens=r['draws'][p['draw']], ends=p['ends'], options=q['options'],
                   letter=pair(graded[p['qid']][p['draw']])[0], grade=pair(graded[p['qid']][p['draw']])[1], group=[pair(l) for l in graded[p['qid']][:8]],
                   endings=[[int(l == q['gold']) for l in graded[f"{p['qid']}:{p['draw']}:{e}"][:k]] for e in p['ends']])


def read_here(args, seqs_of):
    """Letter probabilities [J, options] per rollout from one forward pass per endpoint of the policy copy with the adapters."""
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from train_goal_reader import add_adapters
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    full.requires_grad_(False)
    lm, head = full.model.language_model, full.get_output_embeddings()
    saved = torch.load(args.adapter, weights_only=False)
    for p, w in zip(add_adapters(lm, saved['rank'], saved['alpha']), saved['adapters']):
        p.data.copy_(w)
    cue = tok.encode(CUES[saved['cue']], add_special_tokens=False)
    keep_K = torch.tensor([tok.encode(l, add_special_tokens=False)[0] for l in LETTERS], device='cuda')
    seqs, spans = [], []
    for r, sol, ends in seqs_of:
        spans.append((len(seqs), len(ends)))
        seqs += [r['prompt_ids'] + sol[:e] + cue for e in ends]
    logp, seconds = forecasts(lm, head, keep_K, seqs)
    return [torch.softmax(logp[a:a + n, :r['options']].double(), -1).numpy() for (r, _, _), (a, n) in zip(seqs_of, spans)], seconds


def main(args):
    maps = json.loads(args.maps.read_text())['maps']
    kernels = {k: beta_kernel(k) for k in JUMP + (100.,)}
    rollouts = list(measured(args.root, args.paths, maps.get('k', CAP))) if args.root else list(map(json.loads, args.rollouts.open()))
    if args.root:
        args.output.with_suffix('.rollouts.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rollouts))
    seqs_of = []
    for r in rollouts:
        sol = [t for t in r['tokens'] if t not in STOPS]
        seqs_of.append((r, sol, [0] + r['ends'] + [len(sol)]))
    if args.reads:
        saved, seconds = torch.load(args.reads, weights_only=False), None
        at = {p: i for i, p in enumerate(saved['pid'])}
        prefixes = lambda r: [r['question']] + [f"{r['id']}:{e}" for e in r['ends']] + [f"{r['id']}:final"]
        probs = [saved['probs'][[at[p] for p in prefixes(r)], :r['options']].double().numpy() for r in rollouts]
    else:
        probs, seconds = read_here(args, seqs_of)
    parts = [chain(p_JO, ends, r, maps, kernels) for p_JO, (r, _, ends) in zip(probs, seqs_of)]
    kern, prior, flat = (kernels.get(maps['params'][2]), kernels[maps['params'][3]]), np.array(maps['reader']['prior']), np.ones((1, len(VC_G)))
    # what a rollout's endings say about the value at its question alone; its own grade stays out (the group's grades hold it)
    message = [root_message(np.vstack([like[:-1], flat]), jump, shift, *kern) for (like, jump, shift), _, _ in parts]
    same = defaultdict(list)
    for i, r in enumerate(rollouts):
        same[r['question'] if args.pool else i].append(i)
    with args.output.open('w') as f:
        for i, (r, (inputs, read, used)) in enumerate(zip(rollouts, parts)):
            others = [message[b] for b in same[r['question'] if args.pool else i] if b != i]
            credit_I = maps['shrink'] * credit(*inputs, prior * np.prod(others, 0), *kern)
            f.write(json.dumps(dict(id=r.get('id'), ends=r['ends'], credit=credit_I.tolist(), reader_credit=read.tolist(), endings_used=used.tolist(),
                                    passes=len(r['ends']) + 2, pooled_rollouts=len(others))) + '\n')
    print(json.dumps(dict(rollouts=len(rollouts), passes=sum(len(e) for _, _, e in seqs_of), gpu_seconds_per_pass=seconds, output=str(args.output))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', help='the policy (with --adapter)')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--reads', type=Path, help="letter probabilities read on the sampler's engine (soup.pt of mcq_fast.py), in place of --model and --adapter")
    parser.add_argument('--maps', type=Path, required=True)
    parser.add_argument('--pool', action='store_true', help="rollouts of one question share what their endings say about the value at the question alone")
    parser.add_argument('--rollouts', type=Path)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--paths', type=int, default=4)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
