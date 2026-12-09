"""Train the policy (Qwen3.5-4B, low-rank adapters) to answer one question about a reasoning prefix: will this reasoning end
with the answer g? N=input tokens, D=2560, R=adapter rank, I/O=input/output width of an adapted linear map.

Input: question + reasoning up to a measured prefix + the judge question that names g (extract_answer_judge.PROBES['on_track']).
Output: the Yes-against-No logit at the last token times a fixed scale, plus a bias; loss = cross-entropy against the share of
the prefix's 64 sampled endings that end with g. The scale and the first bias are the logistic fit of the frozen logit
(--frozen, extract_answer_judge_policy.py) to the graded share on the training prefixes, so training starts at the frozen read
and the log shows the frozen read's loss on the same prefixes. --goals:
  reference  g = the reference answer; target = the graded share
  hindsight  g = the reference answer or, half the time, a wrong answer that endings of this prefix or of the question alone
             gave; target = the share of this prefix's endings with exactly that answer
  none       control: the judge question without an answer; target = the graded share
Fitting questions of one fold (layer_map.fold_of) stay out of training. At each step of --save-at the reader writes its logit,
told the reference answer, for every measured prefix of that fold, of development and of the spent test split.
  train_goal_reader.py --model POLICY_SNAPSHOT --output DIR --goals hindsight
"""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from answer_eval import logistic
from answer_shift import draws
from extract import REVISION, primary_paths, save
from extract_answer_judge import PROBES
from layer_map import fold_of
from osr_data import DATA

ADAPTED = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'in_proj_qkv', 'in_proj_z', 'out_proj', 'gate_proj', 'up_proj', 'down_proj')
HOLD = 0


class LowRank(nn.Module):
    """A frozen linear map plus a trained rank-R update that starts at zero."""

    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        self.A_RI = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        self.B_OR = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A_RI, a=math.sqrt(5))

    def forward(self, x):
        return self.base(x) + (x @ self.A_RI.T.to(x.dtype)) @ self.B_OR.T.to(x.dtype) * self.scale

    def __getattr__(self, name):   # the wrapped map's weight and sizes, for model code that reads them
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__('base'), name)


def add_adapters(lm, rank, alpha):
    params = []
    for layer in lm.layers:
        for mod in list(layer.modules()):
            for name, child in list(mod.named_children()):
                if name in ADAPTED and isinstance(child, nn.Linear):
                    wrapped = LowRank(child, rank, alpha)
                    setattr(mod, name, wrapped)
                    params += [wrapped.A_RI, wrapped.B_OR]
    return params


def measured(split, d):
    """Measured prefixes of a split: prefix id -> (question id, prompt tokens, reasoning tokens, root prefix id)."""
    out = {}
    for p in primary_paths(DATA, split):
        root = p['bnd'][0][1]
        if root in d:
            out.update({pid: (p['prompt_id'], p['prompt'], p['sol'][:e], root) for e, pid in p['bnd'] if pid in d})
    return out


def goal(q, pid, root, d, gold, mode, rng):
    """The answer told to the reader and the share of the prefix's endings that end with it."""
    answers, grades = d[pid]
    if mode != 'hindsight' or rng.random() < .5:
        return gold[q], float(grades.mean())
    right = {a for i in (pid, root) for a, g in zip(*d[i]) if g}   # written forms of the reference answer
    wrong = Counter(a for i in (pid, root) for a in d[i][0] if a and a not in right)
    if not wrong:
        return gold[q], float(grades.mean())
    g = rng.choices(sorted(wrong), weights=[wrong[a] for a in sorted(wrong)])[0]
    return g, float(np.mean([a == g for a in answers]))


def logit(lm, w_D, ids):
    h_D = lm(input_ids=torch.tensor([ids], device='cuda'), use_cache=False).last_hidden_state[0, -1]
    return h_D.float() @ w_D


def within(a, b, q):
    c = lambda x: np.concatenate([x[q == k] - x[q == k].mean() for k in np.unique(q)])
    return float(np.corrcoef(c(a), c(b))[0, 1])


@torch.inference_mode()
def predict(lm, w_D, rows, kind_of, d, ask, cal):
    """Logit per measured prefix, told the reference answer, and how the scaled logit follows the 64-ending value."""
    z = {pid: float(logit(lm, w_D, prompt + sol + ask(q))) for pid, (q, prompt, sol, _) in sorted(rows.items(), key=lambda kv: len(kv[1][2]))}
    report = {}
    for kind in ('train', 'development', 'test'):
        ids = [pid for pid, r in rows.items() if r[-1] != pid and kind_of[pid] == kind]   # the question alone is left out
        p = 1 / (1 + np.exp(-(cal[0] * np.array([z[i] for i in ids]) + cal[1])))
        v, q = np.array([d[i][1].mean() for i in ids]), np.array([rows[i][0] for i in ids])
        report[kind] = dict(prefixes=len(ids), corr=float(np.corrcoef(p, v)[0, 1]), within_question=within(p, v, q),
                            r2=float(1 - np.mean((p - v)**2) / v.var()))
    return z, report



def main(args):
    import transformers
    from transformers import AutoConfig, AutoTokenizer
    if Path(args.model).name != REVISION:
        raise ValueError('Expected pinned Qwen checkpoint')
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    gold = {}
    for split in ('train', 'development', 'test'):
        for line in (DATA/'full'/split/'questions.jsonl').read_text().splitlines():
            r = json.loads(line)
            gold[r['prompt_id']] = r['gold']
    d = {**draws('train'), **draws('development'), **draws('test')}
    rows = {s: measured(s, d) for s in ('train', 'development', 'test')}
    held = {pid: r for pid, r in rows['train'].items() if fold_of(r[0]) == HOLD}
    pool = defaultdict(list)
    for pid, r in rows['train'].items():
        if pid not in held and len(r[1]) + len(r[2]) <= args.max_tokens:
            pool[r[0]].append(pid)
    pool = {q: ps for q, ps in pool.items() if int(hashlib.sha256(('subset/' + q).encode()).hexdigest()[:8], 16) / 2**32 < args.subset}
    questions = sorted(pool)
    score = {**held, **rows['development'], **rows['test']}
    kind_of = {pid: s for s in ('train', 'development', 'test') for pid in rows[s]}
    lengths = np.array([len(rows['train'][pid][1]) + len(rows['train'][pid][2]) for ps in pool.values() for pid in ps])
    print(json.dumps(dict(goals=args.goals, training_questions=len(questions), training_prefixes=int(len(lengths)),
                          held_out_questions=len({r[0] for r in held.values()}), held_out_prefixes=len(held), scored_prefixes=len(score),
                          over_length=sum(pid not in held for pid in rows['train']) - int(len(lengths)),
                          tokens_quantiles=np.quantile(lengths, [.1, .5, .9, 1]).tolist())), flush=True)
    probe = PROBES['judge' if args.goals == 'none' else 'on_track']
    ask = lambda q, g=None: tok.encode(probe.replace('{answer}', gold[q] if g is None else g), add_special_tokens=False)

    config = AutoConfig.from_pretrained(args.model, local_files_only=True)
    full = getattr(transformers, config.architectures[0]).from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa').to('cuda').eval()
    full.requires_grad_(False)
    lm, head = full.model.language_model, full.get_output_embeddings()
    yes, no = tok.encode('Yes', add_special_tokens=False)[0], tok.encode('No', add_special_tokens=False)[0]
    w_D = (head.weight[yes] - head.weight[no]).float()
    params = add_adapters(lm, args.rank, args.alpha)
    full.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False))   # active in train mode only; the model has no dropout
    name = next(k for k, v in PROBES.items() if v == probe)
    frozen = {r['prefix_id']: r['yes_minus_no'][name] for f in sorted(args.frozen.glob('part-*.pt')) for r in torch.load(f)['rows']}
    fit_ids = [pid for ps in pool.values() for pid in ps]
    scale, bias0 = map(float, logistic(np.array([frozen[i] for i in fit_ids]), np.array([d[i][1].mean() for i in fit_ids])))
    bias = nn.Parameter(torch.tensor(bias0, device='cuda'))
    opt = torch.optim.AdamW([dict(params=params, lr=args.lr), dict(params=[bias], lr=1e-3)], weight_decay=0.)
    cal = lambda: [scale, bias.item()]
    bce = lambda logit, target: F.binary_cross_entropy_with_logits(logit, torch.tensor(target, device=logit.device))
    rng, done, recent = random.Random(args.seed), 0, defaultdict(list)
    args.output.mkdir(parents=True, exist_ok=True)
    state_path = args.output/'state.pt'
    if state_path.exists():
        st = torch.load(state_path, map_location='cuda', weights_only=False)
        for p, x in zip(params, st['adapters']):
            p.data.copy_(x)
        bias.data.copy_(st['bias'])
        opt.load_state_dict(st['opt'])
        rng.setstate(st['rng'])
        done = st['done']
    print(json.dumps(dict(adapted_maps=len(params) // 2, trained_parameters=sum(p.numel() for p in params), resumed_at=done)), flush=True)

    if done == 0:   # the untouched model must reproduce the frozen extraction
        with torch.inference_mode():
            some = sorted(score, key=lambda pid: len(score[pid][2]))[::max(1, len(score) // 6)][:6]
            diff = [float(logit(lm, w_D, score[pid][1] + score[pid][2] + ask(score[pid][0]))) - frozen[pid] for pid in some]
        print(json.dumps(dict(scale=scale, bias=bias0, parity_with_frozen_extraction=diff)), flush=True)

    if args.answers:   # no training: the saved reader's logits, told these guesses instead of the reference answers
        gold = json.loads(args.answers.read_text())['answers']
        score = {pid: r for pid, r in score.items() if r[0] in gold}
        z, report = predict(lm, w_D, score, kind_of, d, ask, cal())
        save(dict(z=z, end={pid: len(score[pid][2]) for pid in z}, cal=cal(), done=done, goals=args.goals, report=report), args.output/f'pred-{done}-{args.answers.stem}.pt')
        print(json.dumps(dict(saved=done, told=args.answers.stem, **report)), flush=True)
        return
    t0, skipped = time.time(), 0
    while True:
        if done in args.save_at and not (args.output/f'pred-{done}.pt').exists():
            lm.eval()
            z, report = predict(lm, w_D, score, kind_of, d, ask, cal())
            save(dict(z=z, end={pid: len(score[pid][2]) for pid in z}, cal=cal(), done=done, goals=args.goals, report=report), args.output/f'pred-{done}.pt')
            print(json.dumps(dict(saved=done, **report)), flush=True)
            t0 = time.time()
        if done >= args.steps:
            break
        lm.train()
        q = rng.choice(questions)
        pid = rng.choice(pool[q])
        _, prompt, sol, root = rows['train'][pid]
        g, target = goal(q, pid, root, d, gold, args.goals, rng)
        try:
            z = logit(lm, w_D, prompt + sol + ask(q, g))
            loss = bce(scale * z + bias, target)
            (loss / args.accumulate).backward()
            if g == gold[q]:   # the frozen read's loss on the same prefix, for the log
                recent['reference_goal'].append(loss.item())
                recent['frozen_read'].append(bce(torch.tensor(scale * frozen[pid] + bias0), target).item())
            else:
                recent['wrong_goal'].append(loss.item())
        except torch.OutOfMemoryError:
            skipped += 1
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        done += 1
        if done % args.accumulate == 0:
            for group, base in zip(opt.param_groups, (args.lr, 1e-3)):
                group['lr'] = base * min(1., done / args.accumulate / args.warmup)
            torch.nn.utils.clip_grad_norm_(params, 1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if done % 100 == 0:
            print(json.dumps(dict(done=done, loss={k: float(np.mean(v)) for k, v in recent.items()}, bias=bias.item(), seconds_per_step=(time.time() - t0) / 100,
                                  skipped=skipped, gpu_gb=round(torch.cuda.max_memory_allocated() / 2**30, 1))), flush=True)
            t0, recent = time.time(), defaultdict(list)
        if done % 500 == 0:   # a requeued job resumes here
            save(dict(done=done, adapters=[p.data for p in params], bias=bias.data, opt=opt.state_dict(), rng=rng.getstate()), state_path)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--goals', choices=('reference', 'hindsight', 'none'), required=True)
    parser.add_argument('--answers', type=Path, help='JSON of guesses (pseudo_answers.py format): only write the saved reader\'s logits told these')
    parser.add_argument('--frozen', type=Path, required=True, help='folder of the frozen extraction (extract_answer_judge_policy.py)')
    parser.add_argument('--steps', type=int, default=8000)
    parser.add_argument('--save-at', type=int, nargs='+', default=[2000, 4000, 8000])
    parser.add_argument('--rank', type=int, default=16)
    parser.add_argument('--alpha', type=float, default=32.)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--accumulate', type=int, default=8)
    parser.add_argument('--warmup', type=int, default=50)
    parser.add_argument('--max-tokens', type=int, default=16384)
    parser.add_argument('--subset', type=float, default=1., help='share of the training questions to train on (by hash), for a learning curve')
    parser.add_argument('--seed', type=int, default=0)
    main(parser.parse_args())
