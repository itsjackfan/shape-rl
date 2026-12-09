"""A value function on the policy's features for the multiple-choice domain, trained on self-supervised targets with the
self-predictive loss of SPR (Schwarzer et al., arXiv 2007.05929) as the auxiliary objective.
N=positions, R=rollouts, P=positions of one rollout, F=feature width (4 layers x 2560), D=latent, J=projection, O=11 outcomes
(10 letters, no answer), B=rollouts in a batch.

Features: the frozen policy's states at chunk ends of its own rollouts (mcq_feat.py; fitting questions only). Reader:
  encoder   z = f(x): dropout, linear, GELU, linear
  forecast  11 logits for the final answer; the target is the answer the rollout itself gave (no grade, no reference)
  value     one logit for "this rollout ends right"; the target is the rollout's own grade (training side only)
  SPR       h applied k times to z_t predicts, through projection g and linear predictor q, the projection of the
            moving-average encoder's latent of the same rollout k chunk ends later; cosine loss summed over k = 1..K.
            The paper's transition model is conditioned on the action; here the policy is fixed and the chain of chunk ends is a
            Markov reward process, so h has no action input.
Arms: head in {forecast, value} x SPR weight in {0, 2} (the paper's weight). At use the forecast arm's value is its probability
of the reference letter (GRPO has the reference); the value arm reads no reference.
With --cue the features are the states at the answer cue (mcq_feat.py --cue) and the frozen forecast (the log-probabilities of the
option letters at the cue) enters twice: as ten more inputs of the encoder, and added, times one learned scale, to the forecast
head's letter logits, so the trained forecast starts from the frozen one. The measured prefixes of the fitting side join the
training rows (each measured rollout MEASURED times): their target is the distribution of their 64 sampled final answers.
Cross-fitting: FOLDS models per arm, each trained without one fold of fitting questions; a fitting-side prefix is read by the model
that did not train on its question, a held-out prefix by the mean of the models.
  mcq_ssl.py --root DIR --feat DIR --reads DIR --output DIR [--cue]
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

LETTERS, FOLDS, K, TAU, BATCH, MEASURED = 'ABCDEFGHIJ', 4, 3, .99, 128, 4
ARMS = dict(forecast=('forecast', 0.), forecast_spr=('forecast', 2.), value=('value', 0.), value_spr=('value', 2.))


class Reader(nn.Module):
    def __init__(self, f, d=512, j=256, drop=.5):
        super().__init__()
        self.enc = nn.Sequential(nn.Dropout(drop), nn.Linear(f, 1024), nn.GELU(), nn.Linear(1024, d))
        self.forecast, self.value = nn.Linear(d, 11), nn.Linear(d, 1)
        self.trans = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.proj, self.pred = nn.Linear(d, j), nn.Linear(j, j)
        self.scale = nn.Parameter(torch.ones(()))

    def outcome(self, z, lp_O, nopt):
        """Forecast logits over a question's letters and 'no answer'; lp_O = the frozen forecast, when it is a prior."""
        out = self.forecast(z) if lp_O is None else self.forecast(z) + F.pad(self.scale * lp_O.clamp_min(-20), (0, 1))
        o = torch.arange(11, device=out.device)
        return out.masked_fill((o >= nopt.unsqueeze(-1)) & (o < 10), -1e4)


def fold_of(qid):
    return int(hashlib.sha256(('mcq-fold/' + qid).encode()).hexdigest()[:8], 16) % FOLDS


def inputs(X_NF, mu_F, sd_F, lp_NO, at):
    x = (X_NF[at].float() - mu_F) / sd_F
    return (x, None) if lp_NO is None else (torch.cat([x, lp_NO[at].clamp_min(-20) / 5], -1), lp_NO[at])


def train(X_NF, mu_F, sd_F, lp_NO, idx_RP, y_NO, nopt_N, grade_N, head, lam, seed, epochs):
    torch.manual_seed(seed)
    net = Reader(X_NF.shape[1] + (0 if lp_NO is None else 10)).cuda()
    target = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-2)
    for epoch in range(epochs):
        net.train()
        tot = dict(head=0., spr=0., n=0)
        for b in torch.randperm(len(idx_RP), device='cuda').split(BATCH):
            idx_BP = idx_RP[b]
            m_BP, at_BP = idx_BP >= 0, idx_BP.clamp_min(0)
            x, lp = inputs(X_NF, mu_F, sd_F, lp_NO, at_BP)
            z = net.enc(x)
            if head == 'forecast':
                loss = F.cross_entropy(net.outcome(z, lp, nopt_N[at_BP])[m_BP], y_NO[at_BP][m_BP])
            else:
                loss = F.binary_cross_entropy_with_logits(net.value(z).squeeze(-1)[m_BP], grade_N[at_BP][m_BP])
            spr = torch.zeros((), device='cuda')
            if lam:
                with torch.no_grad():
                    t = F.normalize(target.proj(target.enc(x)), dim=-1)
                zk = z
                for k in range(1, K + 1):
                    zk = zk + net.trans(zk)
                    p = F.normalize(net.pred(net.proj(zk[:, :-k])), dim=-1)
                    spr = spr - (p * t[:, k:]).sum(-1)[m_BP[:, k:]].mean()
            opt.zero_grad()
            (loss + lam * spr).backward()
            opt.step()
            with torch.no_grad():
                for pt, po in zip(target.parameters(), net.parameters()):
                    pt.lerp_(po, 1 - TAU)
            tot['head'] += loss.item()
            tot['spr'] += spr.item()
            tot['n'] += 1
    return net.eval(), dict(head=tot['head'] / tot['n'], spr=tot['spr'] / tot['n'])


@torch.inference_mode()
def read(net, x, lp, nopt):
    z = net.enc(x)
    return torch.softmax(net.outcome(z, lp, nopt), -1), torch.sigmoid(net.value(z).squeeze(-1))


def main(args):
    questions = {q['qid']: q for q in map(json.loads, (args.root/'questions.jsonl').open())}
    if args.more_questions:
        questions.update({q['qid']: q for q in map(json.loads, args.more_questions.open())})
    chosen = lambda q: int(hashlib.sha256(('subset/' + q).encode()).hexdigest()[:8], 16) / 2**32 < args.subset
    parts = [torch.load(f) for f in sorted(args.feat.glob('part-*.pt'))]
    X = [torch.cat([p['state_PLD'] for p in parts]).flatten(1)]
    lp = [torch.cat([p['logp_PO'] for p in parts])] if args.cue else None
    qid, draw, own = ([v for p in parts for v in p[k]] for k in ('qid', 'draw', 'own'))
    y = [F.one_hot(torch.tensor([LETTERS.index(o) if o != '-' else 10 for o in own]), 11).float()]
    grade = [torch.tensor([float(o == questions[q]['gold']) for o, q in zip(own, qid)])]
    starts = [i for i in range(len(qid)) if i == 0 or (qid[i], draw[i]) != (qid[i - 1], draw[i - 1])] + [len(qid)]
    seqs = [list(range(a, b)) for a, b in zip(starts, starts[1:])]
    seqs = [s for s in seqs if chosen(qid[s[0]]) and not (args.answered and own[s[0]] == '-')]
    seq_q = [qid[s[0]] for s in seqs]
    reads = [torch.load(f) for f in sorted(args.reads.glob('part-*.pt'))]
    pid = [p for r in reads for p in r['pid']]
    eq = [q for r in reads for q in r['qid']]
    Xe = torch.cat([r['cue_state_ZLD' if args.cue else 'state_ZLD'] for r in reads]).flatten(1)
    lpe = torch.cat([r['letter_logp_ZCO'][:, 0] for r in reads]) if args.cue else None
    if args.cue:   # measured prefixes of the fitting side: soft targets from their 64 sampled endings
        graded = {r['pid']: r['letters'] for r in map(json.loads, (args.root/'graded.jsonl').open())}
        at = {p: i for i, p in enumerate(pid)}
        rows = [i for i, (p, q) in enumerate(zip(pid, eq)) if questions[q]['side'] == 'fit' and p in graded]
        new = {i: len(qid) + k for k, i in enumerate(rows)}
        X.append(Xe[rows])
        lp.append(lpe[rows])
        y.append(torch.tensor([[graded[pid[i]].count(c) / len(graded[pid[i]]) for c in LETTERS + '-'] for i in rows]))
        grade.append(torch.tensor([graded[pid[i]].count(questions[eq[i]]['gold']) / len(graded[pid[i]]) for i in rows]))
        qid = qid + [eq[i] for i in rows]
        for p in map(json.loads, (args.root/'paths.jsonl').open()):
            ids = [p['qid']] + [f"{p['qid']}:{p['draw']}:{e}" for e in p['ends']] + [f"{p['qid']}:{p['draw']}:final"]
            if questions[p['qid']]['side'] == 'fit' and chosen(p['qid']) and all(i in at and at[i] in new for i in ids):
                seqs += [[new[at[i]] for i in ids]] * MEASURED
                seq_q += [p['qid']] * MEASURED
    X_NF, y_NO, grade_N = torch.cat(X).cuda(), torch.cat(y).cuda(), torch.cat(grade).float().cuda()
    lp_NO = torch.cat(lp).cuda() if args.cue else None
    nopt_N = torch.tensor([questions[q]['options'] for q in qid], device='cuda')
    width = max(map(len, seqs))
    idx_RP = torch.full((len(seqs), width), -1, dtype=torch.long, device='cuda')
    for r, sq in enumerate(seqs):
        idx_RP[r, :len(sq)] = torch.tensor(sq)
    fold_R = torch.tensor([fold_of(q) for q in seq_q], device='cuda')
    mu_F = torch.stack([c.float().mean(0) for c in X_NF.split(20000)]).mean(0)
    sd_F = torch.stack([((c.float() - mu_F)**2).mean(0) for c in X_NF.split(20000)]).mean(0).sqrt().clamp_min(1e-3)
    xe, lpe = inputs(Xe.cuda(), mu_F, sd_F, None if lpe is None else lpe.cuda(), torch.arange(len(Xe), device='cuda'))
    ne = torch.tensor([questions[q]['options'] for q in eq], device='cuda')
    efold = torch.tensor([fold_of(q) if questions[q]['side'] == 'fit' else -1 for q in eq], device='cuda')
    print(json.dumps(dict(positions=len(qid), sequences=len(seqs), questions=len(set(qid)), positions_per_rollout=width, features=X_NF.shape[1],
                          no_answer=float(y_NO[:, 10].mean()), right=float(grade_N.mean()), read_prefixes=len(pid), cue=args.cue)), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    for arm, (head, lam) in ARMS.items():
        if args.arms and arm not in args.arms:
            continue
        probs, value = torch.zeros(len(pid), 11, device='cuda'), torch.zeros(len(pid), device='cuda')
        states, report = [], []
        for f in range(FOLDS):
            net, last = train(X_NF, mu_F, sd_F, lp_NO, idx_RP[fold_R != f], y_NO, nopt_N, grade_N, head, lam, f, args.epochs)
            out = idx_RP[fold_R == f]
            m, at_ = out >= 0, out.clamp_min(0)
            p_o, v_o = read(net, *inputs(X_NF, mu_F, sd_F, lp_NO, at_), nopt_N[at_])
            mid = m & torch.cat([m[:, 1:], torch.zeros_like(m[:, :1])], 1)   # a later position exists: not the whole rollout
            mid[:, 0] = False
            place = lambda t: dict(question_alone=float(t[:, 0].mean()), middle=float(t[mid].mean()))
            hit = (p_o.argmax(-1) == y_NO[at_].argmax(-1)).float()
            nll = -(y_NO[at_] * p_o.clamp_min(1e-6).log()).sum(-1)
            report.append(dict(fold=f, last_epoch=last, prior_scale=float(net.scale),
                               held_out_fold=dict(forecast_names_the_answer=place(hit), forecast_loss=place(nll))))
            if lp_NO is not None and f == 0:   # the frozen forecast on the same held-out positions
                fp = torch.softmax(F.pad(lp_NO[at_], (0, 1), value=-1e4).masked_fill(torch.arange(11, device='cuda') >= nopt_N[at_].unsqueeze(-1), -1e4), -1)
                report[-1]['frozen_forecast'] = dict(names_the_answer=place((fp.argmax(-1) == y_NO[at_].argmax(-1)).float()),
                                                     loss=place(-(y_NO[at_] * fp.clamp_min(1e-6).log()).sum(-1)))
            p_e, v_e = read(net, xe, lpe, ne)
            mine, other = efold == f, efold == -1
            probs[mine], value[mine] = p_e[mine], v_e[mine]
            probs[other] += p_e[other] / FOLDS
            value[other] += v_e[other] / FOLDS
            states.append({k: v.cpu() for k, v in net.state_dict().items()})
        print(json.dumps({arm: report}), flush=True)
        torch.save(dict(arm=arm, head=head, spr_weight=lam, cue=args.cue, pid=pid, probs=probs.cpu(), value=value.cpu(), models=states, mean=mu_F.cpu(),
                        sd=sd_F.cpu(), layers=parts[0]['layers'], report=report), args.output/f'{arm}.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--feat', type=Path, required=True)
    parser.add_argument('--reads', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--cue', action='store_true', help='features are states at the answer cue; the frozen forecast is a prior')
    parser.add_argument('--more-questions', type=Path, help='rows of further training questions whose rollouts are in --feat')
    parser.add_argument('--answered', action='store_true', help='train on rollouts that end with an answer only (the measured rollouts all do)')
    parser.add_argument('--subset', type=float, default=1., help='fraction of the training questions to use')
    parser.add_argument('--arms', nargs='*', help='arms to run (default: all)')
    main(parser.parse_args())
