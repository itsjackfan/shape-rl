"""The cue reader: LoRA adapters on the policy, trained so that the next-token distribution after an appended answer
cue forecasts the answer the policy will finally give.

    python -m shaperl.reader train --model Qwen/Qwen3.5-4B --data data --fold 0 --output readers/fold0-seed0.pt
    python -m shaperl.reader read --model Qwen/Qwen3.5-4B --data data --lora readers/*.pt --output data/forecasts.pt
"""
import argparse
import random
from collections import defaultdict
from itertools import islice

import torch

from shaperl.credit import endpoints, key
from shaperl.data import LETTERS, boxed_letter, bucket, paragraph_breaks, read_jsonl
from shaperl.lora import LoRA, average

CUE = '\\boxed{'


def fold_of(question, folds):
    return int(bucket(question) * folds)


class CueReader:
    def __init__(self, model, rank=16, alpha=32., state=None):
        import transformers
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(model)
        architecture = getattr(transformers, transformers.AutoConfig.from_pretrained(model).architectures[0])
        self.model = architecture.from_pretrained(model, dtype=torch.bfloat16).cuda().eval()
        self.model.requires_grad_(False)
        self.decoder, self.head = self.model.get_decoder(), self.model.get_output_embeddings()
        self.lora = LoRA.restore(self.decoder, state) if state else LoRA(self.decoder, rank, alpha)
        self.cue = self.tokenizer.encode(CUE, add_special_tokens=False)
        self.letters = torch.tensor([self.tokenizer.encode(c, add_special_tokens=False)[0] for c in LETTERS], device='cuda')
        self.special = set(self.tokenizer.all_special_ids)

    def letter_logits(self, prefixes):
        """Logits of the option letters after each prefix with the cue appended."""
        lengths = [len(p) + len(self.cue) for p in prefixes]
        ids = torch.zeros(len(prefixes), max(lengths), dtype=torch.long, device='cuda')
        for i, p in enumerate(prefixes):
            ids[i, :lengths[i]] = torch.tensor(p + self.cue)
        hidden = self.decoder(input_ids=ids, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(prefixes), device='cuda'), torch.tensor(lengths, device='cuda') - 1]
        return self.head(last).float()[:, self.letters]

    @torch.inference_mode()
    def forecast(self, prefixes, options, batch_tokens=48000):
        """Probabilities of each prefix's options, in batches of about batch_tokens padded tokens."""
        order = sorted(range(len(prefixes)), key=lambda i: -len(prefixes[i]))
        out, start = [None] * len(prefixes), 0
        while start < len(order):
            batch = order[start:start + max(1, batch_tokens // (len(prefixes[order[start]]) + len(self.cue)))]
            logits = self.letter_logits([prefixes[i] for i in batch]).double().cpu()
            for i, row in zip(batch, logits):
                out[i] = row[:options[i]].softmax(-1).numpy()
            start += len(batch)
        return out

    def parameters(self):
        return self.lora.parameters()

    def state(self):
        return self.lora.state()

    def endpoint_prefixes(self, record):
        response = [t for t in record['tokens'] if t not in self.special]
        return [record['prompt_ids'] + response[:e] for e in endpoints(record)]


def examples(records, rollouts, tokenizer, rng):
    """Half of the examples: a paragraph end of a measured rollout, with the answers of its continuations as a soft
    target. The other half: a random paragraph end of a random rollout, with the answer that rollout boxes."""
    measured = [(r, j) for r in records for j in range(len(r['ends']))]
    while True:
        if rng.random() < .5:
            r, j = rng.choice(measured)
            counts = torch.tensor([r['continuations'][j].count(c) for c in LETTERS[:r['options']]], dtype=torch.float)
            if counts.sum():
                yield r['prompt_ids'] + r['tokens'][:r['ends'][j]], counts / counts.sum()
            continue
        q = rng.choice(rollouts)
        tokens = rng.choice(q['draws'])
        answer = boxed_letter(tokenizer.decode(tokens))
        breaks = paragraph_breaks([tokenizer.decode([t]) for t in tokens])
        if breaks is not None and answer in LETTERS[:q['options']]:
            yield q['prompt_ids'] + tokens[:rng.choice([0] + breaks)], torch.eye(q['options'])[LETTERS.index(answer)]


def batches(stream, step_tokens, max_prefix_tokens):
    """Examples packed so that each padded batch stays within step_tokens."""
    batch = []
    for prefix, target in stream:
        if len(prefix) > max_prefix_tokens:
            continue
        if batch and max(len(p) for p, _ in batch + [(prefix, target)]) * (len(batch) + 1) > step_tokens:
            yield batch
            batch = []
        batch.append((prefix, target))


def train(args):
    keep = lambda row: row['split'] == 'train' and fold_of(row['question'], args.folds) != args.fold
    records = [r for r in read_jsonl(f'{args.data}/measured.jsonl') if keep(r)]
    rollouts = [q for q in read_jsonl(f'{args.data}/rollouts.jsonl') if keep(q)]
    torch.manual_seed(args.seed)
    reader = CueReader(args.model, args.rank, args.alpha)
    params = reader.parameters()
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.)
    stream = examples(records, rollouts, reader.tokenizer, random.Random(args.seed))
    for step, batch in enumerate(islice(batches(stream, args.step_tokens, args.max_prefix_tokens), args.steps), 1):
        logits = reader.letter_logits([p for p, _ in batch])
        losses = [-(t.cuda() * torch.log_softmax(row[:len(t)], -1)).sum() for row, (_, t) in zip(logits, batch)]
        loss = torch.stack(losses).mean()
        loss.backward()
        for group in optimizer.param_groups:
            group['lr'] = args.lr * min(1., step / args.warmup)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f'step {step}  loss {loss.item():.4f}', flush=True)
    torch.save(dict(reader.state(), fold=args.fold, folds=args.folds), args.output)


def read(args):
    """Forecasts at every chunk end. A training rollout is read by the adapters that did not train on its question;
    a test rollout by the average of all adapters."""
    records = read_jsonl(f'{args.data}/measured.jsonl')
    states = [torch.load(f) for f in args.lora]
    by_fold = defaultdict(list)
    for s in states:
        by_fold[s['fold']].append(s)
    assigned = defaultdict(list)
    for r in records:
        cross_fit = r['split'] == 'train' and len(by_fold) > 1
        assigned[fold_of(r['question'], states[0]['folds']) if cross_fit else None].append(r)
    forecasts = {}
    for fold, group in assigned.items():
        reader = CueReader(args.model, state=average(states if fold is None else by_fold[fold]))
        prefixes = [p for r in group for p in reader.endpoint_prefixes(r)]
        probs = iter(reader.forecast(prefixes, [r['options'] for r in group for _ in endpoints(r)]))
        for r in group:
            forecasts[key(r)] = [next(probs) for _ in endpoints(r)]
        del reader
        torch.cuda.empty_cache()
    torch.save(forecasts, args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('train', 'read'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--data', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--lora', nargs='+', help='read: trained adapter files')
    parser.add_argument('--fold', type=int, default=0)
    parser.add_argument('--folds', type=int, default=2)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=32.)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--step-tokens', type=int, default=4000)
    parser.add_argument('--max-prefix-tokens', type=int, default=3000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    dict(train=train, read=read)[args.stage](args)
