"""Train low-rank adapters on a copy of the policy to forecast a rollout's final answer at the answer cue (multiple-choice domain).
O=option letters, Z=read prefixes.

Self-supervised targets, no grade: half of the steps take a random chunk end (or the question alone) of a random rollout of a
training question, with that rollout's own final letter as target; the other half take a measured prefix of a training question,
with the letters of its 64 sampled endings as soft target. Input: the prefix and the first answer cue of mcq_extract.py; output:
the policy's own logits of the option letters there; loss: cross-entropy. A step packs examples up to --step-tokens padded tokens. Training runs for --minutes; with --check-every the
adapters with the lowest forecast loss on the left-out half's measured prefixes (sampled letters, no grade) are the ones kept.
--soft CUE trains the input vectors of that cue and nothing else. --td mixes the final letter with the frozen forecasts at the
rollout's later chunk ends (same mean while the frozen forecast is calibrated, less noise).
Cross-fitting: --half h leaves the fitting questions of that half (layer_map.fold_of, odd or even) out of training and then reads
their measured prefixes, every held-out prefix of --root and every prefix of --also. merge writes reader files for mcq_score.py:
each fitting prefix read by the model that did not train on its question, held-out prefixes by the mean of both.
  mcq_adapt.py train --model POLICY --root DIR --also DIR --output DIR --half 0
  mcq_adapt.py merge --root DIR --output DIR
  mcq_adapt.py soup --model POLICY --root DIR --also DIR --output DIR      (reads of the weight average, one pass)
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from layer_map import fold_of
from mcq_extract import CUES, LETTERS, STOPS, prefixes, run_batch
from mcq_plan import LIMIT, MIN_TOKENS, letter, read_parts


def train(args):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from train_goal_reader import add_adapters
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    questions, todo = prefixes(args.root)
    drawn = read_parts(args.root/'root')
    if args.more_questions:   # further training questions with their screening rollouts (no measured prefixes)
        more = {q['qid']: q for q in map(json.loads, args.more_questions.open())}
        screen = read_parts(args.more_rollouts)
        questions.update(more)
        drawn.update({q: screen[q] for q in more})
    graded = {r['pid']: r['letters'] for r in map(json.loads, (args.root/'graded.jsonl').open())}
    held = lambda q: fold_of(q) % 2 == args.half
    train_q = sorted(q for q, r in questions.items() if r['side'] == 'fit' and not held(q))
    measured = [z for z in todo if z['qid'] in set(train_q) and z['pid'] in graded and not z['pid'].endswith(':final')]
    reads = [dict(z, options=questions[z['qid']]['options']) for z in todo if questions[z['qid']]['side'] != 'fit' or held(z['qid'])]
    for root in args.also or ():
        more, extra = prefixes(root)
        reads += [dict(z, options=more[z['qid']]['options']) for z in extra]
    cue, piece, rng = tok.encode(CUES[args.soft or 'box'], add_special_tokens=False), {}, random.Random(100 * args.seed + args.half)
    print(json.dumps(dict(training_questions=len(train_q), measured_training_prefixes=len(measured), read_prefixes=len(reads))), flush=True)

    later, rollouts = {}, {}   # --td: per rollout, the positions kept by mcq_feat.py and the frozen forecast at each
    if args.td is not None:
        for f in sorted(args.feat.glob('part-*.pt')):
            part = torch.load(f)
            for q, d, u, lp in zip(part['qid'], part['draw'], part['used'], part['logp_PO']):
                later.setdefault((q, d), []).append((u, lp))
        for q, d in later:
            rollouts.setdefault(q, []).append(d)
        print(json.dumps(dict(rollouts_with_later_forecasts=sum(len(rollouts.get(q, ())) for q in train_q))), flush=True)

    def bootstrapped(q):
        """A kept position of a rollout; target: (1 - td) * sum_k td^k * frozen forecast at the k-th later chunk end + td^m * final letter."""
        if q not in rollouts:
            return None
        d = rng.choice(rollouts[q])
        sol = [t for t in drawn[q]['draws'][d] if t not in STOPS][:LIMIT]
        own, n = letter(tok.decode(sol)), questions[q]['options']
        if own is None or LETTERS.index(own) >= n:
            return None
        pos = sorted(later[q, d], key=lambda r: r[0])   # the question alone, chunk ends, the whole rollout
        i = rng.randrange(len(pos) - 1)
        target, weight = np.zeros(n), 1.
        for _, lp in pos[i + 1:-1]:
            target += weight * (1 - args.td) * torch.softmax(lp[:n].double(), -1).numpy()
            weight *= args.td
        target[LETTERS.index(own)] += weight
        return drawn[q]['prompt_ids'] + sol[:pos[i][0]], target, n

    def example():
        if rng.random() < .5:
            z = rng.choice(measured)
            n = questions[z['qid']]['options']
            count = np.array([graded[z['pid']].count(c) for c in LETTERS[:n]], float)
            return (z['ids'], count / count.sum(), n) if count.sum() else None
        q = rng.choice(train_q)
        if args.td is not None:
            return bootstrapped(q)
        sol = [t for t in rng.choice(drawn[q]['draws']) if t not in STOPS][:LIMIT]
        own, n = letter(tok.decode(sol)), questions[q]['options']
        if own is None or LETTERS.index(own) >= n:
            return None
        for t in set(sol) - set(piece):
            piece[t] = tok.decode([t])
        box = next((i for i, t in enumerate(sol) if 'boxed' in piece[t]), len(sol))
        used = rng.choice([0] + [i + 1 for i, t in enumerate(sol[:box]) if '\n\n' in piece[t] and i + 1 >= MIN_TOKENS])
        return drawn[q]['prompt_ids'] + sol[:used], np.eye(n)[LETTERS.index(own)], n

    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    full.requires_grad_(False)
    lm, head = full.model.language_model, full.get_output_embeddings()
    keep_K = torch.tensor([tok.encode(l, add_special_tokens=False)[0] for l in LETTERS], device='cuda')
    torch.manual_seed(args.seed)
    embed = lm.get_input_embeddings()
    if args.soft:   # train the cue's input vectors only; --lr is relative to their spread
        soft = torch.nn.Parameter(embed.weight[cue].detach().float().clone())
        params, step = [soft], args.lr * float(soft.std())
    else:
        soft, params, step = None, add_adapters(lm, args.rank, args.alpha), args.lr
    opt = torch.optim.AdamW(params, lr=step, weight_decay=0.)

    def letter_logits(seqs):
        """Logits of the ten option letters at the last cue position of each prefix [B, 10]."""
        n = [len(s) + len(cue) for s in seqs]
        ids = torch.zeros(len(seqs), max(n), dtype=torch.long, device='cuda')
        for i, s in enumerate(seqs):
            ids[i, :n[i]] = torch.tensor(s + cue, device='cuda')
        if soft is None:
            h_BND = lm(input_ids=ids, use_cache=False).last_hidden_state
        else:
            e_BND = embed(ids)
            for i in range(len(seqs)):
                e_BND[i, n[i] - len(cue):n[i]] = soft.to(e_BND.dtype)
            h_BND = lm(inputs_embeds=e_BND, use_cache=False).last_hidden_state
        return head(h_BND[torch.arange(len(seqs), device='cuda'), torch.tensor(n, device='cuda') - 1]).float()[:, keep_K]

    @torch.no_grad()
    def read_all(rows):
        seqs = [z['ids'] for z in rows]
        order = sorted(range(len(seqs)), key=lambda k: -len(seqs[k]))
        logp, i = torch.zeros(len(seqs), 10), 0
        while i < len(order):
            pick = order[i:i + max(1, args.batch_tokens // (len(seqs[order[i]]) + len(cue)))]
            logp[pick] = letter_logits([seqs[k] for k in pick]).cpu()
            i += len(pick)
        return logp

    def soft_loss(rows, logp):   # against the 64 sampled endings of measured prefixes
        out = []
        for z, lp in zip(rows, logp):
            count = np.array([graded[z['pid']].count(c) for c in LETTERS[:z['options']]], float)
            if count.sum():
                out.append(-float((torch.tensor(count / count.sum()) * torch.log_softmax(lp[:z['options']].double(), -1)).sum()))
        return float(np.mean(out))
    check = [z for z in reads if z['pid'] in graded and ':' in z['pid'] and not z['pid'].endswith(':final')][::8]
    best = (soft_loss(check, read_all(check)), [p.data.clone() for p in params])   # the untrained reader is the first candidate
    print(json.dumps(dict(check_prefixes=len(check), frozen_loss=best[0])), flush=True)
    if soft is not None:   # the untrained vectors must read exactly as the cue's token ids do
        kept, soft = soft, None
        print(json.dumps(dict(same_cue_through_token_ids=soft_loss(check, read_all(check)))), flush=True)
        soft = kept

    start, used_steps, updates, recent, skipped, waiting = time.time(), 0, 0, [], 0, None
    while time.time() - start < 60 * args.minutes:
        batch, waiting = ([waiting] if waiting else []), None
        while waiting is None:   # pack examples while the padded batch stays within --step-tokens
            ex = example()
            if ex is None or len(ex[0]) > args.max_tokens:
                continue
            if batch and max(len(e[0]) for e in batch + [ex]) * (len(batch) + 1) > args.step_tokens:
                waiting = ex
            else:
                batch.append(ex)
        lm.train()
        try:
            logit_BK = letter_logits([e[0] for e in batch])
            loss = sum(-(torch.tensor(e[1], device='cuda', dtype=torch.float) * torch.log_softmax(logit_BK[i, :e[2]], -1)).sum() for i, e in enumerate(batch)) / len(batch)
            loss.backward()
            recent.append(loss.item())
        except torch.OutOfMemoryError:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            continue
        used_steps, updates = used_steps + len(batch), updates + 1
        for group in opt.param_groups:
            group['lr'] = step * min(1., updates / args.warmup) * (.5 * (1 + np.cos(np.pi * min(1., (time.time() - start) / (60 * args.minutes)))) if args.decay else 1.)
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if updates % 25 == 0:
            print(json.dumps(dict(steps=used_steps, updates=updates, loss=float(np.mean(recent)), examples_per_second=used_steps / (time.time() - start), skipped=skipped,
                                  gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
            recent = []
        if updates % args.check_every == 0:   # keep the adapters with the lowest forecast loss on the left-out half's measured prefixes
            lm.eval()
            now = soft_loss(check, read_all(check))
            if now < best[0]:
                best = (now, [p.data.clone() for p in params])
            print(json.dumps(dict(steps=used_steps, check_loss=now, best=best[0])), flush=True)
    lm.eval()
    opt.zero_grad(set_to_none=True)
    for p, kept in zip(params, best[1]):
        p.data.copy_(kept)
    t0 = time.time()
    logp = read_all(reads)
    at = {z['pid']: i for i, z in enumerate(reads)}
    print(json.dumps(dict(steps=used_steps, trained_loss=soft_loss(check, logp[[at[z['pid']] for z in check]]), read_seconds=time.time() - t0)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(dict(half=args.half, pid=[z['pid'] for z in reads], options=[z['options'] for z in reads], logp_ZO=logp, steps=used_steps,
                    adapters=[p.data.cpu() for p in params], rank=args.rank, alpha=args.alpha, soft=args.soft, td=args.td, lr=args.lr), args.output/f'half-{args.half}{args.tag}.pt')


def soup(args):
    """Reads of the weight average: one copy of the policy carries the mean update of the trained adapters of --output (one pass at
    use). Cross-fitting as in merge: a fitting prefix is read by the average of the models that did not train on its question."""
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    from train_goal_reader import add_adapters
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    questions, todo = prefixes(args.root)
    side = {z['pid']: questions[z['qid']]['side'] for z in todo}
    rows = [dict(z, options=questions[z['qid']]['options']) for z in todo]
    for root in args.also or ():
        more, extra = prefixes(root)
        rows += [dict(z, options=more[z['qid']]['options']) for z in extra]
    files = [f for f in sorted(args.output.glob('half-*.pt'))]
    parts = [p for p in (torch.load(f, weights_only=False) for f in files) if p.get('soft') == args.soft]   # --soft CUE: average trained cue vectors instead
    cue = tok.encode(CUES[args.soft or 'box'], add_special_tokens=False)
    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    full.requires_grad_(False)
    lm, head = full.model.language_model, full.get_output_embeddings()
    keep_K = torch.tensor([tok.encode(l, add_special_tokens=False)[0] for l in LETTERS], device='cuda')
    embed, now = lm.get_input_embeddings(), {}
    params = [] if args.soft else add_adapters(lm, parts[0]['rank'] * len(parts), parts[0]['alpha'])   # room for every model; the scale is alpha / (rank * models)

    @torch.inference_mode()
    def cue_batch(seqs):   # the averaged vectors in place of the cue's token embeddings
        n = [len(s) for s in seqs]
        ids = torch.zeros(len(seqs), max(n), dtype=torch.long, device='cuda')
        for i, s in enumerate(seqs):
            ids[i, :n[i]] = torch.tensor(s, device='cuda')
        e_BND = embed(ids)
        for i in range(len(seqs)):
            e_BND[i, n[i] - len(cue):n[i]] = now['cue'].to(e_BND.dtype)
        h_BND = lm(inputs_embeds=e_BND, use_cache=False).last_hidden_state
        return head(h_BND[torch.arange(len(seqs), device='cuda'), torch.tensor(n, device='cuda') - 1]).float()[:, keep_K].cpu()

    def install(models):   # params alternate A [rank, in] and B [out, rank]; unused ranks stay zero
        if args.soft:
            now['cue'] = torch.stack([q['adapters'][0] for q in models]).mean(0).to('cuda')
        for k, p in enumerate(params):
            p.data.zero_()
            m = torch.cat([q['adapters'][k] for q in models], k % 2).to(p.device)
            if k % 2:
                p.data[:, :m.shape[1]] = m * len(parts) / len(models)
            else:
                p.data[:m.shape[0]] = m

    def read(zs):
        seqs = [z['ids'] + cue for z in zs]
        order = sorted(range(len(seqs)), key=lambda k: -len(seqs[k]))
        logp, i = torch.zeros(len(seqs), 10), 0
        while i < len(order):
            pick = order[i:i + max(1, args.batch_tokens // len(seqs[order[i]]))]
            logp[pick] = cue_batch([seqs[k] for k in pick]) if args.soft else run_batch(lm, head, [seqs[k] for k in pick], keep_K)[1]
            i += len(pick)
        return logp
    groups = [([p for p in parts if p['half'] == h], [z for z in rows if side.get(z['pid']) == 'fit' and fold_of(z['qid']) % 2 == h]) for h in (0, 1)]
    groups.append((parts, [z for z in rows if side.get(z['pid']) != 'fit']))
    probs = {}
    for models, zs in groups:
        install(models)
        for z, lp in zip(zs, read(zs)):
            probs[z['pid']] = torch.zeros(11)
            probs[z['pid']][:z['options']] = torch.softmax(lp[:z['options']].double(), -1).float()
        print(json.dumps(dict(models=len(models), prefixes=len(zs))), flush=True)
    first = {json.loads(l)['qid'] for l in (args.root/'questions.jsonl').open()}
    for name, keep in (('first', lambda pid: pid.split(':')[0] in first), ('all', lambda pid: True)):
        pid = sorted(p for p in probs if keep(p))
        (args.output/'soup'/name).mkdir(parents=True, exist_ok=True)
        torch.save(dict(arm='cue' if args.soft else 'soup', head='forecast', pid=pid, probs=torch.stack([probs[p] for p in pid]), value=torch.zeros(len(pid))),
                   args.output/'soup'/name/('cue.pt' if args.soft else 'soup.pt'))
    torch.save(dict(adapters=[p.data.cpu() for p in params], cue_vectors=now['cue'].cpu() if args.soft else None, rank=parts[0]['rank'] * len(parts), alpha=parts[0]['alpha'],
                    cue=args.soft or 'box', models=[f.name for f, p in zip(files, (torch.load(f, weights_only=False) for f in files)) if p.get('soft') == args.soft]),
               args.output/'soup'/'weights.pt')   # the average of every model, as installed last


def merge(args):
    first = {json.loads(l)['qid'] for l in (args.root/'questions.jsonl').open()}
    probs = {}
    for f in sorted(args.output.glob('half-*.pt')):
        part = torch.load(f, weights_only=False)
        for pid, n, lp in zip(part['pid'], part['options'], part['logp_ZO']):
            p = torch.zeros(11)
            p[:n] = torch.softmax(lp[:n].double(), -1).float()
            probs.setdefault(pid, []).append(p)
    for name, keep in (('first', lambda pid: pid.split(':')[0] in first), ('all', lambda pid: True)):
        pid = sorted(p for p in probs if keep(p))
        (args.output/name).mkdir(exist_ok=True)
        torch.save(dict(arm='adapter', head='forecast', pid=pid, probs=torch.stack([torch.stack(probs[p]).mean(0) for p in pid]), value=torch.zeros(len(pid))),
                   args.output/name/'adapter.pt')
        print(json.dumps(dict(folder=name, prefixes=len(pid), read_by_both=sum(len(probs[p]) == 2 for p in pid))), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('train', 'merge', 'soup'))
    parser.add_argument('--model')
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--also', type=Path, nargs='*')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--half', type=int, default=0)
    parser.add_argument('--minutes', type=float, default=13.)
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=32.)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--step-tokens', type=int, default=4000, help='padded tokens per training step')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--check-every', type=int, default=10**9, help='updates between checks of the left-out forecast loss (default: never)')
    parser.add_argument('--more-questions', type=Path, help='rows of further training questions')
    parser.add_argument('--more-rollouts', type=Path, help='folder of their sampled rollouts')
    parser.add_argument('--tag', default='')
    parser.add_argument('--decay', action='store_true', help='cosine decay of the learning rate over --minutes')
    parser.add_argument('--soft', choices=tuple(CUES), help='train the input vectors of this cue in place of adapters')
    parser.add_argument('--td', type=float, help='weight decay per later chunk end in the bootstrapped target (default: the final letter alone)')
    parser.add_argument('--feat', type=Path, help='mcq_feat.py --cue output with the frozen forecasts along training rollouts (for --td)')
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--max-tokens', type=int, default=3000)
    parser.add_argument('--batch-tokens', type=int, default=48000)
    args = parser.parse_args()
    dict(train=train, merge=merge, soup=soup)[args.stage](args)
