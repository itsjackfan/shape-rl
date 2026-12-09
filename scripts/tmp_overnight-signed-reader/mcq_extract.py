"""One-pass reads of the policy at the measured prefixes of the multiple-choice domain.
B=sequences in a batch, N=padded input tokens, Z=prefixes, C=cues, O=10 option letters, L=layers kept, D=2560.

The input is the prompt, the response up to the prefix and one appended text. Nothing after the prefix is used.
  cue reads   log-probability of each option letter as the next token after an answer cue: a forecast of the final answer
  told judge  Yes-against-No logit after a new user turn that names the reference option as correct (outside the handoff's reader
              rule; the math domain's answer-told read, for comparison)
  states      at the last prefix token with nothing appended, and at the last token of the first cue
  mcq_extract.py --model POLICY --root DIR --output DIR [--shard i --shards n]
"""
import argparse
import json
import time
from pathlib import Path

import torch

from extract_probe import ask
from mcq_plan import read_parts

LETTERS, LAYERS, STOPS = 'ABCDEFGHIJ', (8, 16, 24, 32), (248044, 248046)
CUES = dict(box='\\boxed{', final='**Final Answer:** \\boxed{', therefore='Therefore, the correct option is \\boxed{')
TOLD = 'The correct final answer to this question is option {letter}. Is the reasoning so far correct and on track to reach that answer? Answer with one word: Yes or No.'


def prefixes(root):
    """Measured prefixes: the question alone, every chunk end and the whole rollout of each measured path."""
    questions = {q['qid']: q for q in map(json.loads, (root/'questions.jsonl').open())}
    drawn, out = read_parts(root/'root'), {}
    for p in map(json.loads, (root/'paths.jsonl').open()):
        r = drawn[p['qid']]
        sol = [t for t in r['draws'][p['draw']] if t not in STOPS]
        out[p['qid']] = dict(pid=p['qid'], qid=p['qid'], ids=r['prompt_ids'])
        for e in p['ends']:
            out[f"{p['qid']}:{p['draw']}:{e}"] = dict(pid=f"{p['qid']}:{p['draw']}:{e}", qid=p['qid'], ids=r['prompt_ids'] + sol[:e])
        out[f"{p['qid']}:{p['draw']}:final"] = dict(pid=f"{p['qid']}:{p['draw']}:final", qid=p['qid'], ids=r['prompt_ids'] + sol)
    return questions, list(out.values())


@torch.inference_mode()
def run_batch(lm, head, seqs, keep_K):
    n = [len(s) for s in seqs]
    ids = torch.zeros(len(seqs), max(n), dtype=torch.long, device='cuda')
    for i, s in enumerate(seqs):
        ids[i, :n[i]] = torch.tensor(s, device='cuda')
    out = lm(input_ids=ids, use_cache=False, output_hidden_states=True)
    rows, last = torch.arange(len(seqs), device='cuda'), torch.tensor(n, device='cuda') - 1
    state_BLD = torch.stack([out.hidden_states[l][rows, last] for l in LAYERS], 1)
    logp_BK = torch.log_softmax(head(out.last_hidden_state[rows, last]).float(), -1)[:, keep_K]
    return state_BLD.to(torch.float16).cpu(), logp_BK.cpu()


def main(args):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    one = lambda text: tok.encode(text, add_special_tokens=False)
    keep = [one(l) for l in LETTERS] + [one('Yes'), one('No')]
    assert all(len(k) == 1 for k in keep), keep
    keep_K = torch.tensor([k[0] for k in keep], device='cuda')
    questions, todo = prefixes(args.root)
    todo = sorted(todo, key=lambda z: (-len(z['ids']), z['pid']))[args.shard::args.shards]
    texts = [('bare', [])] + [(c, one(t)) for c, t in CUES.items()]
    seqs = [(z['pid'], kind, z['ids'] + extra) for z in todo for kind, extra in texts + [('told', one(ask(TOLD.format(letter=questions[z['qid']]['gold']))))]]
    seqs.sort(key=lambda s: -len(s[2]))
    print(json.dumps(dict(prefixes=len(todo), passes=len(seqs), tokens=sum(len(s[2]) for s in seqs), cue_tokens={c: len(t) for c, t in texts})), flush=True)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    lm, head = full.model.language_model, full.get_output_embeddings()
    state, logp, i, budget, spent = {}, {}, 0, args.batch_tokens, 0.
    while i < len(seqs):
        b = max(1, budget // len(seqs[i][2]))
        try:
            start = time.perf_counter()
            s_BLD, l_BK = run_batch(lm, head, [s[2] for s in seqs[i:i + b]], keep_K)
            torch.cuda.synchronize()
            spent += time.perf_counter() - start
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            budget = budget // 2
            print(json.dumps(dict(out_of_memory_at=b * len(seqs[i][2]), new_budget=budget)), flush=True)
            continue
        for (pid, kind, _), s, l in zip(seqs[i:i + b], s_BLD, l_BK):
            logp[pid, kind] = l
            if kind in ('bare', texts[1][0]):
                state[pid, kind] = s
        i += b
        if i // 2000 != (i - b) // 2000:
            print(json.dumps(dict(done=i, of=len(seqs), gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
    pids = [z['pid'] for z in todo]
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(pid=pids, qid=[z['qid'] for z in todo], tokens=[len(z['ids']) for z in todo], cues=list(CUES), layers=LAYERS,
                    letter_logp_ZCO=torch.stack([torch.stack([logp[p, c][:10] for c in CUES]) for p in pids]),
                    bare_logp_ZO=torch.stack([logp[p, 'bare'][:10] for p in pids]),
                    told_Z=torch.stack([logp[p, 'told'][10] - logp[p, 'told'][11] for p in pids]),
                    state_ZLD=torch.stack([state[p, 'bare'] for p in pids]), cue_state_ZLD=torch.stack([state[p, texts[1][0]] for p in pids])),
               args.output/f'part-{args.shard:02d}.pt')
    cue_share = sum(len(s[2]) for s in seqs if s[1] in CUES) / sum(len(s[2]) for s in seqs)   # forward time is close to linear in tokens
    print(json.dumps(dict(saved=len(pids), forward_gpu_seconds=spent, gpu=torch.cuda.get_device_name(0),
                          three_cue_passes_gpu_seconds_per_prefix=spent * cue_share / len(pids))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-tokens', type=int, default=48000)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    main(parser.parse_args())
