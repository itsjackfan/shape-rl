"""Answer geometry and losses. N: points, P: selected points, J: tries,
C: answer categories, D: hidden features, Q: readout coefficients, R: adapter rank.
"""
from dataclasses import dataclass, field
import math
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

STEP = 256
BINS = ['<=256', '257-1024', '>1024']


class Readout(nn.Module):
    """Five coefficients, or six for the position-dependent unmatched comparator."""
    def __init__(self, init=None):
        super().__init__()
        self._coefficients = nn.Parameter(torch.tensor(
            init if init is not None else [1., 0., 1., 0., -3.], dtype=torch.float32))

    def coefficients(self):
        return self._coefficients

    def load_coefficients(self, values):
        with torch.no_grad():
            self._coefficients.copy_(values)

    @staticmethod
    def numpy_logits(q_Q, scores_C, count_C, u):
        logits_C = (q_Q[0] + q_Q[1] * u) * scores_C
        logits_C = logits_C + (q_Q[2] + q_Q[3] * u) * np.log(count_C)
        special = q_Q[4] + (q_Q[5] * u if len(q_Q) > 5 else 0.0)
        return np.append(logits_C, special)

    def logits(self, score, cnt, u, fixed=False):
        q = self._coefficients.detach() if fixed else self._coefficients
        lg = (q[0] + q[1] * u)[:, None] * score
        lg = lg + (q[2] + q[3] * u)[:, None] * torch.log(cnt.clamp(min=1))
        special = q[4].expand(len(lg)) if len(q) == 5 else q[4] + q[5] * u
        return torch.cat([lg.masked_fill(cnt == 0, float('-inf')), special[:, None]], 1)


class AuxPredictor(nn.Module):
    def __init__(self, D, r, xmu, xsd):
        super().__init__()
        self.A = nn.Parameter(torch.randn(D, r) / math.sqrt(D))
        self.B = nn.Parameter(torch.zeros(r, D))
        self.register_buffer('xmu', xmu, persistent=False)
        self.register_buffer('xsd', xsd, persistent=False)

    def forward(self, H):
        return (((H.float() - self.xmu) / self.xsd) @ self.A @ self.B) * self.xsd


def _soft_cross_entropy(target_NC, logp_NC):
    """Cross-entropy against a soft target; classes with zero target add nothing, even at -inf."""
    return -(target_NC * logp_NC.masked_fill(target_NC == 0, 0.)).sum(1)


def std_refs(states_JD, mean_D, sd_D):
    refs_JD = (states_JD - mean_D) / sd_D
    others_JD = (refs_JD.sum(0, keepdim=True) - refs_JD) / max(len(refs_JD) - 1, 1)
    return refs_JD, others_JD


def group_terms(states_ND, owner_N, selected_N, position, refs, category_J, mean_D, sd_D):
    reference_JD, others_JD = refs
    points_ND = (states_ND - mean_D) / sd_D
    centered_PD = (points_ND - (points_ND.sum(0, keepdim=True) - points_ND) /
                   (len(points_ND) - 1))[selected_N]
    owner_P = owner_N[selected_N]
    normalized_PJD = F.normalize(reference_JD[None] - others_JD[owner_P][:, None], dim=-1)
    cosine_PJ = torch.einsum('pd,pjd->pj', F.normalize(centered_PD, dim=-1), normalized_PJD)

    categories = int(category_J.max()) + 1
    row_P = torch.arange(len(owner_P), device=states_ND.device)
    peer_PJ = torch.ones(len(owner_P), len(reference_JD), device=states_ND.device)
    peer_PJ[row_P, owner_P] = 0.
    category_JC = F.one_hot(category_J, categories).float()
    count_PC = peer_PJ @ category_JC
    score_PC = ((cosine_PJ * peer_PJ) @ category_JC) / count_PC.clamp(min=1)

    own_category_P = category_J[owner_P]
    target_P = torch.where(count_PC[row_P, own_category_P] > 0, own_category_P,
                           torch.full_like(own_category_P, categories))
    position_P = torch.full((len(owner_P),), math.log1p(position / STEP), device=states_ND.device)
    return score_PC, count_PC, target_P, position_P


@dataclass
class PassResult:
    records: list = field(default_factory=list)
    tokens: int = 0
    aux_sum: float = 0.
    aux_n: int = 0
    timings: dict = field(default_factory=dict)
    drift: tuple | None = None


class Pass:
    """One problem, with each position graph freed before reading the next."""
    def __init__(self, data, encoder, tries, refs_mode, xmu, xsd, amu, asd,
                 marks=None, beta=0., k=5, boundary='full', aux=None, aux_k=4,
                 aux_w=1., force_td=False, stream_prompt=True, stream_cue=False,
                 reference=False, reference_chunked=False, profile=False, drift=False,
                 stream=None, chunked=True):
        self.data, self.encoder, self.tries = data, encoder, tries
        self.refs_mode, self.stats = refs_mode, (xmu, xsd, amu, asd)
        self.marks, self.beta, self.k = marks or {}, beta, k
        self.boundary, self.aux, self.aux_k, self.aux_w = boundary, aux, aux_k, aux_w
        self.force_td, self.stream_prompt = force_td, stream_prompt
        self.cue_mode = 'both' if stream_cue else 'cue'
        self.reference, self.reference_chunked = reference, reference_chunked
        self.profile, self.drift = profile, drift
        self.stream = encoder.has_stream if stream is None else stream
        self.chunked = chunked

    def ids(self, i):
        meta = self.data.meta
        source = self.tries[meta.prompt_id.values[i]]
        prompt = [int(v) for v in source[1]]
        if i in self.marks:
            prompt += self.encoder.mark_tokens(self.marks[i])
        return prompt, [int(v) for v in source[2][int(meta.g.values[i])]]

    def _read(self, rows, groups, grad, want_on, want_off, result):
        positions = {int(i): [] for i in rows}
        for t in sorted(groups):
            for row in groups[t].rows_N:
                positions[int(self.data.tri_N[row])].append(t)
        on, off = {}, {}
        for row in rows:
            i = int(row)
            pr, rs = self.ids(i)
            end = int(self.data.meta.T1.values[i])
            kwargs = dict(stream_prompt=self.stream_prompt, positions=positions[i],
                          chunked=self.reference_chunked if self.reference else self.chunked)
            if want_on:
                on[i] = self.encoder.read(pr, rs, end, stream=self.stream, grad=grad,
                                          reference=self.reference, **kwargs)
            if want_off:
                off[i] = (on[i] if want_on and not self.stream else
                          self.encoder.read(pr, rs, end, stream=False, **kwargs))
            result.tokens += len(pr) + end
        if grad and self.stream and self.drift:
            i = int(rows[0])
            pr, rs = self.ids(i)
            plain = self.encoder.read(pr, rs, int(self.data.meta.T1.values[i]),
                                      stream=False, snapshots=False)
            hp = self.encoder.cue([(plain, None)], adapter='off')[0]
            hs = self.encoder.cue([(on[i], None)], adapter='off')[0]
            result.drift = (float((hs - hp).norm() / hp.norm()),
                            float(F.cosine_similarity(hs, hp, dim=0)))
        return on, off

    def _targets(self, own, tgt, logits, future):
        targets, weights = [], []
        with torch.no_grad():
            for row, j in enumerate(own):
                oh = F.one_hot(tgt[row], logits.shape[1]).float()
                fut = future.get(int(j), [])[:self.k]
                targets.append((oh + self.beta * torch.stack(fut).mean(0)) /
                               (1. + self.beta) if fut else oh)
                weights.append(1. + self.beta if fut or self.boundary == 'full' else 1.)
            for row, j in enumerate(own):
                future.setdefault(int(j), []).insert(0, logits[row].exp())
        return torch.stack(targets), torch.tensor(weights, device=logits.device)

    def _aux_loss(self, H, own, mask, t, refs, cats, ro, logits, future, result):
        targets, times, has = [], [], []
        with torch.no_grad():
            probs = torch.softmax(logits, -1)
            for row, j in enumerate(own):
                fut = future.get(int(j), [])
                available = bool(fut) and bool(mask[row])
                q, tq = torch.zeros_like(probs[row]), t
                if available:
                    q, tq = fut[min(self.aux_k, len(fut)) - 1]
                targets.append(q)
                times.append(math.log1p(tq / STEP))
                has.append(available)
            for row, j in enumerate(own):
                future.setdefault(int(j), []).insert(0, (probs[row], t))
        has_N = torch.tensor(has, device=H.device)
        if not bool(has_N.any()):
            return 0.
        sc, cnt, _, _ = group_terms(H + self.aux(H), own, torch.ones_like(mask),
                                     t, refs, cats, *self.stats[:2])
        later_u = torch.tensor(times, device=H.device)
        logp = F.log_softmax(ro.logits(sc, cnt, later_u, fixed=True), -1)
        target = torch.stack(targets)
        losses = _soft_cross_entropy(target, logp)[has_N]
        result.aux_sum += float(losses.detach().sum())
        result.aux_n += int(has_N.sum())
        return self.aux_w * losses.sum()

    def _loss(self, H, own, mask, t, refs, cats, ro, grad, future, result):
        td = grad and (self.beta > 0 or self.force_td)
        ax = grad and self.aux is not None
        assert not (td and ax), 'self-prediction target and separate output are separate arms'
        selected = torch.ones_like(mask) if td or ax else mask
        sc, cnt, tgt, u = group_terms(H, own, selected, t, refs, cats, *self.stats[:2])
        logits = ro.logits(sc, cnt, u)
        loss = F.cross_entropy(logits, tgt, reduction='none')
        if td:
            logp = F.log_softmax(logits, -1)
            target, weight = self._targets(own, tgt, logp.detach(), future)
            total = (weight * _soft_cross_entropy(target, logp))[mask].sum()
            return loss[mask].detach(), total
        if ax:
            total = loss[mask].sum() + self._aux_loss(H, own, mask, t, refs, cats, ro, logits, future, result)
            return loss[mask].detach(), total
        return loss, loss.sum()

    def run(self, p, ro_on, ro_off=None, grad=False, norm=1., want_on=True):
        result = PassResult()
        problem, dev = self.data.problems[p], self.encoder.dev
        rows, groups = problem.try_rows_J, problem.groups
        cats = torch.tensor(pd.factorize(self.data.meta.cat.values[rows])[0], device=dev)
        pos = {int(row): i for i, row in enumerate(rows)}
        start = self._tick()
        on, off = self._read(rows, groups, grad, want_on, ro_off is not None, result)
        ends = Aon = Aoff = None
        if self.refs_mode == 'adapted':
            if want_on:
                # The references take gradients from every position; they go back through the text once.
                ends = self.encoder.cue([(on[int(i)], None) for i in rows], adapter=self.cue_mode, grad=grad)
                Aon = ends.detach().requires_grad_(True) if grad else ends
            if ro_off is not None:
                Aoff = self.encoder.cue([(off[int(i)], None) for i in rows], adapter='off')
        else:
            assert not self.stream, 'frozen references and state-stream are separate arms'
            Aon = Aoff = torch.tensor(self.data.states_ND[problem.reference_rows_J].astype(np.float32), device=dev)
        result.timings['read the tries (and the drift monitor)'] = self._tick() - start
        start, future = self._tick(), {}
        reverse = grad and want_on and (self.beta > 0 or self.force_td or self.aux is not None)
        for t in sorted(groups, reverse=reverse):
            group = groups[t]
            own = torch.tensor([pos[int(self.data.tri_N[r])] for r in group.rows_N], device=dev)
            mask = torch.tensor(group.loss_N, device=dev)
            ids = [int(self.data.tri_N[r]) for r in group.rows_N]
            lon = loff = None
            if want_on:
                lon = self._position(on, Aon, ids, own, mask, t, cats, ro_on,
                                     grad, norm, future, result)
            if ro_off is not None:
                loff = self._position(off, Aoff, ids, own, mask, t, cats, ro_off,
                                      False, norm, {}, result, adapter='off')
            selected = group.rows_N[group.loss_N]
            gap = self.data.first_J[self.data.tri_N[selected]] - t
            bins = np.where(gap <= 256, 0, np.where(gap <= 1024, 1, 2))
            for k, row in enumerate(selected):
                loss_on = float(lon[k].detach()) if lon is not None else np.nan
                loss_off = float(loff[k]) if loff is not None else np.nan
                result.records.append((int(row), int(bins[k]), loss_on, loss_off))
        if grad and ends is not None and Aon.grad is not None:
            ends.backward(Aon.grad)
        result.timings['cue reads, losses, backward to the stored state'] = self._tick() - start
        start = self._tick()
        if grad:
            for handle in on.values():
                handle.backward()
        result.timings['sweep 2'] = self._tick() - start
        return result

    def _position(self, handles, references, ids, own, mask, t, cats, readout,
                  grad, norm, future, result, adapter=None):
        mode = self.cue_mode if adapter is None else adapter
        states_BD = self.encoder.cue([(handles[i], t) for i in ids], adapter=mode, grad=grad)
        with torch.set_grad_enabled(grad):
            H = torch.where(mask[:, None], states_BD, states_BD.detach())
            refs = std_refs(references, *self.stats[2:])
            losses, total = self._loss(H, own, mask, t, refs, cats, readout, grad, future, result)
            if grad:
                (total / norm).backward()
        return losses

    def _tick(self):
        if self.profile and str(self.encoder.dev).startswith('cuda'):
            torch.cuda.synchronize()
        return time.time()
