"""Forecast a try's answer from cue states, the hidden states at the end of an appended answer prompt.
A try is one sampled response, and its bank holds answers and states from other tries for the same problem (peers).

An answered peer supplies its cue state at T1, immediately before its detected answer box. Append the answer prompt
to that prefix to obtain the cue state. Centre each prefix on the other prefixes at that position and each reference
on the bank mean. Scale each feature by its training spread. For a represented answer c, s_c is
the mean cosine between the query and its references, and n_c counts those references. The target is the try's
answer category when represented, or the extra unmatched category otherwise.

N points, P selected views, J tries, C answer categories, D hidden features, Q readout coefficients.
K indexes peer keys, and B indexes batched states.
"""
from dataclasses import dataclass, field
import math

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

STEP = 256
BINS = ['<=256', '257-1024', '>1024']


class Readout(nn.Module):
    """At token t let u = log(1 + t / 256). The logit for a represented category c is
    (q0 + q1*u) * s_c + (q2 + q3*u) * log(n_c). Empty categories have zero probability.
    The unmatched logit is q4 plus q5*u when a sixth base coefficient is present. With an unmatched feature m,
    add (a + b*u)*m. Peer-match checkpoints append a and b to the base coefficients and use m = 1 - max_c s_c
    over represented answers.
    unseen_match subtracts separate running centres from standardized queries and references. It sets m to one minus
    the largest category mean cosine over represented answers. Each update moves each centre one percent of the
    way toward its current mean. Softmax over the named and unmatched logits gives the forecast."""
    def __init__(self, init=None, width=None, unseen_match=False, peer_match=False):
        super().__init__()
        values = torch.tensor(init if init is not None else [1., 0., 1., 0., -3.], dtype=torch.float32)
        self.peer_match = peer_match
        self._coefficients = nn.Parameter(torch.cat((values, values.new_zeros(2))) if peer_match else values)
        self.register_buffer('centres', torch.zeros(2, width) if unseen_match else None)
        self.unseen = nn.Parameter(torch.zeros(2)) if unseen_match else None

    def handle(self):
        """Return checkpoint data for the unmatched-answer feature, or None if it has no separate parameters."""
        if self.centres is not None:
            point_D, reference_D = self.centres.cpu()
            return dict(kind='match', unseen=self.unseen.detach().cpu(),
                        point_centre=point_D, reference_centre=reference_D)
        return None

    def load_handle(self, saved):
        with torch.no_grad():
            self.centres.copy_(torch.stack([saved['point_centre'], saved['reference_centre']]))
            self.unseen.copy_(saved['unseen'])

    def handle_log(self):
        if self.unseen is None:
            return ''
        label = f" | unseen handle {self.unseen.detach().tolist()}"
        point, reference = self.centres.norm(dim=1).tolist()
        label += f" | point centre norm {point:.4g} | reference centre norm {reference:.4g}"
        return label

    def terms(self, *args, peers=None):
        return group_terms(*args, centres=self.centres, peers=peers, peer_match=self.peer_match)

    def mismatch_totals(self):
        if self.peer_match or self.centres is not None:
            return self._coefficients.new_zeros(5, dtype=torch.float64)
        return None

    def centre_totals(self, references_JD, mean_D, sd_D):
        if self.centres is None:
            return None
        reference = _state_total(references_JD, mean_D, sd_D)
        return torch.stack([torch.zeros_like(reference), reference])

    def update_centres(self, totals):
        self.centres.lerp_(totals[:, :-1] / totals[:, -1:], 1 - 0.99)

    def coefficients(self):
        return self._coefficients

    def load_coefficients(self, values):
        with torch.no_grad():
            self._coefficients.copy_(values)

    @classmethod
    def from_peer_checkpoint(cls, coefficients):
        readout = cls(coefficients[:-2].tolist(), peer_match=True)
        readout.load_coefficients(torch.as_tensor(coefficients))
        return readout

    @staticmethod
    def numpy_logits(q_Q, scores_C, count_C, u, unseen=None):
        """Return category and unmatched logits. Supply only represented categories with positive counts.
        The optional last two coefficients weight mismatch.
        """
        if len(q_Q) in (7, 8):
            unseen = (q_Q[-2:], 1 - np.max(scores_C[count_C > 0]))
            q_Q = q_Q[:-2]
        logits_C = (q_Q[0] + q_Q[1] * u) * scores_C
        logits_C = logits_C + (q_Q[2] + q_Q[3] * u) * np.log(count_C)
        special = q_Q[4] + (q_Q[5] * u if len(q_Q) > 5 else 0.0)
        if unseen is not None:
            (a, b), feature = unseen
            special = special + (a + b * u) * feature
        return np.append(logits_C, special)

    def logits(self, score, cnt, u, unseen_cos=None):
        q = self._coefficients
        ab = None
        if self.peer_match:
            q, ab = q[:-2], q[-2:]
        elif self.unseen is not None:
            ab = self.unseen
        lg = (q[0] + q[1] * u)[:, None] * score
        lg = lg + (q[2] + q[3] * u)[:, None] * torch.log(cnt.clamp(min=1))
        special = q[4].expand(len(lg)) if len(q) == 5 else q[4] + q[5] * u
        if ab is not None:
            special = special + (ab[0] + ab[1] * u) * unseen_cos
        return torch.cat([lg.masked_fill(cnt == 0, float('-inf')), special[:, None]], 1)


def centred_points(states_ND, mean_D, sd_D):
    """Subtract the mean of the other standardized states at the same position from each row."""
    points_ND = (states_ND - mean_D) / sd_D
    return points_ND - (points_ND.sum(0, keepdim=True) - points_ND) / (len(points_ND) - 1)


def _soft_cross_entropy(target_NC, logp_NC):
    """Ignore zero target probabilities even when the corresponding log probability is negative infinity."""
    return -(target_NC * logp_NC.masked_fill(target_NC == 0, 0.)).sum(1)


def std_refs(states_JD, mean_D, sd_D):
    """Return standardized end states, their leave-one-out means, the raw end states and their feature scales."""
    refs_JD = (states_JD - mean_D) / sd_D
    others_JD = (refs_JD.sum(0, keepdim=True) - refs_JD) / max(len(refs_JD) - 1, 1)
    return refs_JD, others_JD, states_JD, sd_D


class _PairedBanks:
    """Exclude the query. If a matching peer exists, choose a different category uniformly among those present.
    The common bank excludes the query and both chosen categories. Let k be the smaller of the two peer counts.
    Add k random matching peers to one copy and k peers of the chosen alternative to the other, without replacement.
    Keep the pair fixed across positions and average its losses per prefix. Use the full peer bank when no pair exists
    or when singleton skipping is enabled, k is one and the common bank is empty."""
    def __init__(self, categories_J, rng, device, skip_singleton_pairs=False):
        size = len(categories_J)
        present_JJ = ~np.eye(size, dtype=bool)
        absent_JJ = present_JJ.copy()
        paired_J = np.zeros(size, dtype=bool)
        for j, answer in enumerate(categories_J):
            same = np.flatnonzero((categories_J == answer) & present_JJ[j])
            foils = np.unique(categories_J[categories_J != answer])
            if not len(same) or not len(foils):
                continue
            foil = rng.choice(foils)
            other = np.flatnonzero(categories_J == foil)
            k = min(len(same), len(other))
            common = present_JJ[j] & (categories_J != answer) & (categories_J != foil)
            # Drawing even for a skipped pair keeps samples for subsequent tries independent of the skip setting.
            kept_same = rng.choice(same, k, replace=False)
            kept_other = rng.choice(other, k, replace=False)
            if skip_singleton_pairs and k == 1 and not common.any():
                continue
            present_JJ[j] = absent_JJ[j] = common
            present_JJ[j, kept_same] = True
            absent_JJ[j, kept_other] = True
            paired_J[j] = True

        self._peers = torch.tensor(np.concatenate([present_JJ, absent_JJ]), dtype=torch.float32, device=device)
        self._paired = torch.tensor(paired_J, device=device)

    def views(self, own_N):
        """Return point rows, keys for tracking each bank's forecasts, peer masks, and point rows with two banks."""
        extra = torch.where(self._paired[own_N])[0]
        rows = torch.cat([torch.arange(len(own_N), device=own_N.device), extra])
        keys = torch.cat([own_N, own_N[extra] + len(self._paired)])
        return rows, keys, self._peers[keys], extra

    @staticmethod
    def mean_per_prefix(values, extra):
        n = len(values) - len(extra)
        means = values[:n].clone()
        means[extra] = (values[extra] + values[n:]) * 0.5
        return means


def peer_cosines(centered_D, centered_JD):
    return F.normalize(centered_JD, dim=-1) @ F.normalize(centered_D, dim=-1)


def _bank_cosines(points_PD, centered_PJD):
    normalized_PJD = F.normalize(centered_PJD, dim=-1)
    return torch.einsum('pd,pjd->pj', F.normalize(points_PD, dim=-1), normalized_PJD)


def future_log_weights(points_ND, keys_ND):
    """Return N by (N-1) log probabilities. For each query, centre the point on its peer points and the keys
    on the peer keys. Apply log-softmax to their cosines divided by 0.2. Columns follow input order with the
    query itself removed, so points and keys must have the same try order."""
    n = len(points_ND)
    others = ~torch.eye(n, dtype=torch.bool, device=points_ND.device)
    peer_keys_NKD = keys_ND.expand(n, -1, -1)[others].reshape(n, n - 1, -1)
    query_ND = centred_points(points_ND, 0., 1.)
    cosine_NK = _bank_cosines(query_ND, peer_keys_NKD - peer_keys_NKD.mean(1, keepdim=True))
    return (cosine_NK / 0.2).log_softmax(-1)


def peer_scores(point_D, peers_ND, refs_JD, spreads, membership_CJ):
    """Return mean cosine per answer category, peer counts, and one minus the highest represented category score."""
    def centred(states, bank, spread):
        origin_D = bank[0]
        relative = bank - origin_D
        # Subtract the sum before dividing so rounding the reciprocal cannot give a peer mean a spurious direction.
        total_D = sum(relative.unbind()[1:], relative[0])
        delta = len(bank) * (states - origin_D) - total_D
        return (delta / len(bank)) / spread

    cosine_J = peer_cosines(centred(point_D, peers_ND, spreads[0]), centred(refs_JD, refs_JD, spreads[1]))
    count_C = membership_CJ.sum(-1).float()
    score_C = (membership_CJ * cosine_J).sum(-1) / count_C.clamp(min=1)
    mismatch = 1 - score_C.masked_fill(count_C == 0, -torch.inf).max(dim=0).values
    return score_C, count_C, mismatch


def _peer_group_terms(states_ND, owner_N, selected_N, position, refs, category_J, sd_D, peers):
    _, _, raw_JD, ref_sd_D, *order = refs
    device = states_ND.device
    try_J = order[0] if order else torch.arange(len(raw_JD), device=device)
    points_N = try_J[owner_N].argsort()
    bank_J = try_J.argsort()
    category_C = torch.arange(int(category_J.max()) + 1, device=device)
    membership_CJ = category_C[:, None] == category_J
    selected_P = torch.arange(len(states_ND), device=device)[selected_N]
    if not len(selected_P):
        empty_PC = states_ND.new_empty((0, len(category_C)))
        return empty_PC, empty_PC, selected_P, empty_PC[:, 0], empty_PC[:, 0]
    rows = []
    for p, n in enumerate(selected_P.unbind()):
        same_N = points_N[owner_N[points_N] != owner_N[n]]
        keep_J = bank_J != owner_N[n] if peers is None else peers[p, bank_J].bool()
        kept_J = bank_J[keep_J]
        rows.append(peer_scores(states_ND[n], states_ND[same_N], raw_JD[kept_J],
                                (sd_D, ref_sd_D), membership_CJ[:, kept_J]))

    score_PC, count_PC, mismatch_P = map(torch.stack, zip(*rows))
    own_P = category_J[owner_N[selected_P]]
    present_P = count_PC.gather(1, own_P[:, None]).squeeze(1) > 0
    target_P = torch.where(present_P, own_P, len(category_C))
    position_P = torch.full_like(mismatch_P, math.log1p(position / STEP))
    return score_PC, count_PC, target_P, position_P, mismatch_P


def group_terms(states_ND, owner_N, selected_N, position, refs, category_J, mean_D, sd_D,
                centres=None, peers=None, peer_match=False):
    """Return category scores, counts, target indices, log positions and an optional unmatched-answer feature.
    Select points with a mask or with row indices and a peer mask for each selection."""
    if peer_match:
        return _peer_group_terms(states_ND, owner_N, selected_N, position, refs, category_J, sd_D, peers)
    reference_JD, others_JD, raw_JD, reference_sd_D = refs
    centered_PD = centred_points(states_ND, mean_D, sd_D)[selected_N]
    owner_P = owner_N[selected_N]
    row_P = torch.arange(len(owner_P), device=states_ND.device)
    if peers is None:
        peer_PJ = torch.ones(len(owner_P), len(reference_JD), device=states_ND.device)
        peer_PJ[row_P, owner_P] = 0.
    else:
        peer_PJ = peers
    if peers is None:
        centered_PJD = reference_JD[None] - others_JD[owner_P][:, None]
    else:
        size_P1 = peer_PJ.sum(1, keepdim=True)
        centre_PD = (peer_PJ @ reference_JD) / size_P1
        # A single reference equals its centre, so its centred cosine and its gradient are zero.
        centered_PJD = (reference_JD[None] - centre_PD[:, None]).masked_fill((size_P1 == 1)[:, :, None], 0.)
    cosine_PJ = _bank_cosines(centered_PD, centered_PJD)

    categories = int(category_J.max()) + 1
    category_JC = F.one_hot(category_J, categories).float()
    count_PC = peer_PJ @ category_JC
    score_PC = ((cosine_PJ * peer_PJ) @ category_JC) / count_PC.clamp(min=1)

    own_category_P = category_J[owner_P]
    target_P = torch.where(count_PC[row_P, own_category_P] > 0, own_category_P,
                           torch.full_like(own_category_P, categories))
    position_P = torch.full((len(owner_P),), math.log1p(position / STEP), device=states_ND.device)
    unseen_P = None
    if centres is not None:
        points_PD = (states_ND[selected_N] - mean_D) / sd_D
        unit_PD = F.normalize(points_PD - centres[0], dim=-1)
        unit_JD = F.normalize(reference_JD - centres[1], dim=-1)
        match_PC = (((unit_PD @ unit_JD.T) * peer_PJ) @ category_JC) / count_PC.clamp(min=1)
        unseen_P = 1 - match_PC.masked_fill(count_PC == 0, -torch.inf).max(dim=1).values
    return score_PC, count_PC, target_P, position_P, unseen_P


@dataclass
class PassResult:
    """Each record gives the cache row, distance bin, adapted loss and adapter-off loss (NaN for an omitted read).
    Losses here are hard answer-category cross-entropies. The distance bin counts tokens from the position to the
    try's first written answer, or to the retained prefix endpoint T1 when that position is missing. tokens is a
    different count: the prompt and retained response tokens read for the problem."""
    records: list = field(default_factory=list)
    tokens: int = 0
    sums: dict = field(default_factory=dict)
    centre_totals: torch.Tensor | None = None  # Rows for points and references end in their sample counts.
    mismatch_totals: torch.Tensor | None = None

    def add_mismatch(self, mismatch_P, unseen_P):
        miss = mismatch_P.detach().double()
        unseen_sum = (miss * unseen_P).sum()
        self.mismatch_totals += torch.stack((unseen_sum, miss.sum() - unseen_sum, miss.square().sum(),
                                             unseen_P.sum(), (~unseen_P).sum()))

    def add(self, **sums):
        for key, value in sums.items():
            self.sums[key] = self.sums.get(key, 0.) + float(value)


def _state_total(states_ND, mean_D, sd_D):
    total_D = ((states_ND.detach() - mean_D) / sd_D).sum(0)
    return F.pad(total_D, (0, 1), value=len(states_ND))


class Pass:
    """Compute losses for one problem at a time and release each position's graph before reading the next."""
    def __init__(self, data, encoder, tries, refs_mode, xmu, xsd, amu, asd,
                 marks=None, beta=0., k=5, boundary='full', future_keys='answer'):
        self.data, self.encoder, self.tries = data, encoder, tries
        self.refs_mode, self.stats = refs_mode, (xmu, xsd, amu, asd)
        self.marks, self.beta, self.k = marks or {}, beta, k
        self.boundary = boundary
        self.future_keys = future_keys

    def ids(self, i):
        meta = self.data.meta
        source = self.tries[meta.prompt_id.values[i]]
        prompt = [int(v) for v in source[1]]
        if i in self.marks:
            prompt += self.encoder.mark_tokens(self.marks[i])
        return prompt, [int(v) for v in source[2][int(meta.g.values[i])]]

    def _read(self, rows, groups, result):
        positions = {int(i): [] for i in rows}
        for t in sorted(groups):
            for row in groups[t].rows_N:
                positions[int(self.data.tri_N[row])].append(t)
        handles = {}
        for row in rows:
            i = int(row)
            pr, rs = self.ids(i)
            end = int(self.data.meta.T1.values[i])
            handles[i] = self.encoder.read(pr, rs, end, positions=positions[i])
            result.tokens += len(pr) + end
        return handles

    def _targets(self, own, tgt, logits, future):
        """Visit positions from last to first. Each try and bank keeps its own later forecasts, nearest first.
        With a later forecast, return (one_hot(answer) + beta * mean(later)) / (1 + beta) and weight 1 + beta.
        Average up to k available forecasts. All target forecasts are detached.
        Without a later forecast, return the hard target with weight 1 for boundary 'one' or 1 + beta for 'full'."""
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

    def _loss(self, H, own, mask, t, refs, cats, ro, grad, future, result, banks=None):
        td = grad and self.beta > 0
        selected = torch.ones_like(mask) if td else mask
        keys, peers = own, None
        if banks is not None:
            selected, keys, peers, extra = banks.views(own)
        sc, cnt, tgt, u, feature = ro.terms(H, own, selected, t, refs, cats, *self.stats[:2], peers=peers)
        if result.mismatch_totals is not None and (ro.peer_match or ro.centres is not None):
            loss_points = mask[selected]
            result.add_mismatch(feature[loss_points], tgt[loss_points] == cnt.shape[1])
        logits = ro.logits(sc, cnt, u, unseen_cos=feature)
        loss = F.cross_entropy(logits, tgt, reduction='none')
        if td:
            logp = F.log_softmax(logits, -1)
            target, weight = self._targets(keys, tgt, logp.detach(), future)
            weighted = weight * _soft_cross_entropy(target, logp)
            if banks is not None:
                weighted = banks.mean_per_prefix(weighted, extra)
                loss = banks.mean_per_prefix(loss, extra)
            total = weighted[mask].sum()
            return loss[mask], total
        return loss, loss.sum()

    def run(self, p, ro_on, ro_off=None, grad=False, norm=1., bank_rng=None,
            skip_singleton_pairs=False):
        result = PassResult()
        ordinary = getattr(self.data, 'future', None)
        if ordinary is not None:
            result.add(future_n=0)
            if grad and self.future_keys == 'none':
                result.add(future_on=0.)
        result.mismatch_totals = ro_on.mismatch_totals()
        problem, dev = self.data.problems[p], self.encoder.dev
        rows, groups = problem.try_rows_J, problem.groups
        categories_J = pd.factorize(self.data.meta.cat.values[rows])[0]
        cats = torch.tensor(categories_J, device=dev)
        banks = None
        if grad and bank_rng is not None:
            banks = _PairedBanks(categories_J, bank_rng, dev, skip_singleton_pairs)
        pos = {int(row): i for i, row in enumerate(rows)}
        handles = self._read(rows, groups, result)
        ends = Aon = Aoff = None
        if self.refs_mode == 'adapted':
            # Accumulate reference gradients across positions before differentiating the end cue once.
            ends = self.encoder.cue([(handles[int(i)], None) for i in rows], adapter='cue', grad=grad)
            Aon = ends.detach().requires_grad_(True) if grad else ends
            if ro_off is not None:
                Aoff = self.encoder.cue([(handles[int(i)], None) for i in rows], adapter='off')
        else:
            Aon = Aoff = torch.tensor(self.data.states_ND[problem.reference_rows_J].astype(np.float32), device=dev)
        if grad:
            result.centre_totals = ro_on.centre_totals(Aon, *self.stats[2:])

        future = {}
        self._try_ids = [int(i) for i in rows]
        reverse = grad and self.beta > 0
        for t in sorted(groups, reverse=reverse):
            group = groups[t]
            own = torch.tensor([pos[int(self.data.tri_N[r])] for r in group.rows_N], device=dev)
            mask = torch.tensor(group.loss_N, device=dev)
            ids = [int(self.data.tri_N[r]) for r in group.rows_N]
            bank = ordinary.bank(group.rows_N[group.loss_N]) if ordinary is not None else None
            lon = self._position(handles, Aon, ids, own, mask, t, cats, ro_on,
                                 grad, norm, future, result, banks=banks, future_bank=bank)
            loff = None
            if ro_off is not None:
                loff = self._position(handles, Aoff, ids, own, mask, t, cats, ro_off,
                                      False, norm, {}, result, adapter='off')
            selected = group.rows_N[group.loss_N]
            gap = self.data.first_J[self.data.tri_N[selected]] - t
            bins = np.where(gap <= 256, 0, np.where(gap <= 1024, 1, 2))
            for k, row in enumerate(selected):
                loss_on = float(lon[k].detach())
                loss_off = float(loff[k]) if loff is not None else np.nan
                result.records.append((int(row), int(bins[k]), loss_on, loss_off))
        if grad and ends is not None and Aon.grad is not None:
            ends.backward(Aon.grad)
        return result

    def _future_term(self, bank, points, owners, refs, handles, t, result, grad):
        """Use the later ordinary states (read without a cue) as both queries and keys for the target distribution
        over peers. Forecast it from current cue states using answer references or later ordinary states as keys.
        On eligible rows the cross-entropy replaces the hard answer loss. With keys 'none', drop the hard loss
        and only measure the forecast against ordinary keys. Uniform and target entropy use the same bank."""
        rows, plain = bank
        ordinary = torch.as_tensor(plain, device=points.device, dtype=torch.float32)
        log_label = future_log_weights(ordinary, ordinary)
        label = log_label.exp()
        keys = refs[0][owners[rows]] if self.future_keys == 'answer' else ordinary
        if self.future_keys == 'none':
            points = points.detach()

        def forecast(cues):
            logp = future_log_weights((cues - self.stats[0]) / self.stats[1], keys)
            return _soft_cross_entropy(label, logp)

        ce = forecast(points[rows])
        result.add(future_n=len(rows))
        if grad and self.future_keys == 'none':
            result.add(future_on=ce.sum())
            return 0.  # These rows contribute no replacement loss.
        if not grad:
            queries = [(handles[self._try_ids[j]], t) for j in owners[rows].tolist()]
            off = self.encoder.cue(queries, adapter='off')
            result.add(future_on=ce.sum(), future_off=forecast(off).sum(),
                       future_uniform=len(rows) * math.log(len(rows) - 1),
                       future_entropy=_soft_cross_entropy(label, log_label).sum())
        return ce

    def _position(
        self, handles, references, ids, own, mask, t, cats, readout, grad, norm, future, result,
        adapter='cue', banks=None, future_bank=None
    ):
        states_BD = self.encoder.cue([(handles[i], t) for i in ids], adapter=adapter, grad=grad)
        if grad and result.centre_totals is not None:
            result.centre_totals[0] += _state_total(states_BD, *self.stats[:2])
        with torch.set_grad_enabled(grad):
            H = torch.where(mask[:, None], states_BD, states_BD.detach())
            refs = std_refs(references, *self.stats[2:])
            if readout.peer_match:
                try_J = self.data.meta.g.values[self._try_ids]
                refs += (torch.as_tensor(try_J, device=H.device),)
            losses, total = self._loss(H, own, mask, t, refs, cats, readout, grad, future, result, banks)
            if future_bank is not None:
                ce = self._future_term(future_bank, H[mask], own[mask], refs, handles, t, result, grad)
                if grad:
                    total = total + (ce - losses[future_bank[0]]).sum()
            if grad:
                (total / norm).backward()
        return losses.detach()
