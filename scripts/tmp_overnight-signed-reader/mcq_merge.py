"""Fold the averaged adapters into a copy of the policy's weights, so that the sampler's inference engine reads the reader as a
plain model, and write the reader's requests for that engine.

Folding: W += (alpha / rank) B A for every adapted linear map, added in float32 and stored in the policy's bfloat16. The check
reads --check prefixes with the adapters beside the weights and again after folding, and prints the change of the letter
probabilities (the rounding of the folded weights).
Requests (--requests ROOT ...): ROOT/reader-requests.jsonl, one row per measured prefix: the prefix with the answer cue, and its
place along its rollout (mcq_fast.py reads place j of every rollout together, once place j - 1 is in the engine's cache).
  mcq_merge.py --model POLICY --weights soup/weights.pt --check-root DIR --output MODEL_DIR --requests DIR [DIR ...]
"""
import argparse
import json
import shutil
from pathlib import Path

import torch

from mcq_extract import CUES, LETTERS, prefixes, run_batch


def requests(root, cue):
    questions, todo = prefixes(root)
    ids, rows = {z['pid']: z['ids'] for z in todo}, {}
    for p in map(json.loads, (root/'paths.jsonl').open()):
        chain = [p['qid']] + [f"{p['qid']}:{p['draw']}:{e}" for e in p['ends']] + [f"{p['qid']}:{p['draw']}:final"]
        for j, pid in enumerate(chain):
            rows[pid] = dict(rid=pid, prompt_ids=ids[pid] + cue, wave=j, options=questions[p['qid']]['options'], side=questions[p['qid']]['side'])
    return list(rows.values())


def main(args):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from train_goal_reader import LowRank, add_adapters
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    cue = tok.encode(CUES['box'], add_special_tokens=False)
    for root in args.requests or ():
        rows = requests(root, cue)
        (root/'reader-requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
        print(json.dumps(dict(root=str(root), requests=len(rows), cue_tokens=len(cue), tokens=sum(len(r['prompt_ids']) for r in rows))), flush=True)
    if not args.output:
        return
    saved = torch.load(args.weights, weights_only=False)
    assert saved['cue'] == 'box', saved['cue']
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    full.requires_grad_(False)
    lm, head = full.model.language_model, full.get_output_embeddings()
    params = add_adapters(lm, saved['rank'], saved['alpha'])
    for p, a in zip(params, saved['adapters']):
        p.data.copy_(a)
    keep_K = torch.tensor([tok.encode(l, add_special_tokens=False)[0] for l in LETTERS], device='cuda')
    check = sorted(requests(args.check_root, cue), key=lambda r: -len(r['prompt_ids']))
    check = check[::max(1, len(check) // args.check)]

    def read():
        """Probabilities of the option letters at the cue of every check prefix [Z, 10]."""
        out, i = [], 0
        while i < len(check):
            b = max(1, args.batch_tokens // len(check[i]['prompt_ids']))
            out += list(run_batch(lm, head, [r['prompt_ids'] for r in check[i:i + b]], keep_K)[1])
            i += b
        probs = torch.zeros(len(check), 10, dtype=torch.double)
        for z, (lp, r) in enumerate(zip(out, check)):
            probs[z, :r['options']] = torch.softmax(lp[:r['options']].double(), -1)
        return probs
    before, folded = read(), 0
    for mod in list(lm.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, LowRank):
                w = child.base.weight
                w.data.copy_((w.data.float() + child.scale * child.B_OR.data.float() @ child.A_RI.data.float()).to(w.dtype))
                setattr(mod, name, child.base)
                folded += 1
    change = (read() - before).abs()
    print(json.dumps(dict(folded_maps=folded, check_prefixes=len(check), largest_change=float(change.max()), mean_change=float(change.mean()),
                          share_above_hundredth=float((change.max(1).values > .01).double().mean()))), flush=True)
    args.output.mkdir(parents=True)
    full.save_pretrained(args.output)
    for f in Path(args.model).iterdir():   # tokenizer, chat template and preprocessor files of the policy
        if f.is_file() and 'safetensors' not in f.name and not (args.output/f.name).exists():
            shutil.copy(f, args.output/f.name)
    print(json.dumps(dict(saved=str(args.output), files=sorted(f.name for f in args.output.iterdir()))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--weights', type=Path, help='soup/weights.pt of mcq_adapt.py')
    parser.add_argument('--check-root', type=Path)
    parser.add_argument('--check', type=int, default=400)
    parser.add_argument('--output', type=Path, help='folder of the folded model (must not exist)')
    parser.add_argument('--requests', type=Path, nargs='*')
    parser.add_argument('--batch-tokens', type=int, default=48000)
    main(parser.parse_args())
