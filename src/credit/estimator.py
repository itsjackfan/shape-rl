"""Forecast a try's answer from cue states, the hidden states at the end of an appended answer prompt.
A try is one sampled response, and its bank holds answers and states from other tries for the same problem (peers).

An answered peer supplies its cue state at T1, immediately before its detected answer box. Append the answer prompt
to that prefix to obtain the cue state. Centre each prefix on the other prefixes at that position and each reference
on the bank mean. Scale each feature by its training spread. For a represented answer c, s_c is
the mean cosine between the query and its references, and n_c counts those references. The target is the try's
answer category when represented, or the extra unmatched category otherwise.

N points, P selected views or pairs, J tries, C answer categories, D hidden features, Q readout coefficients, R rank.
K indexes peer keys or projected features, B indexes chunks in a batch, and E indexes eligible rows.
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
    """At token t let u = log(1 + t / 256). The logit for a represented category c is
    (q0 + q1*u) * s_c + (q2 + q3*u) * log(n_c). Empty categories have zero probability.
    The unmatched logit is q4 plus q5*u when a sixth base coefficient is present. With an unmatched feature m,
    add (a + b*u)*m. Peer-match checkpoints append a and b to the base coefficients and use m = 1 - max_c s_c
    over represented answers. Direction mode uses the cosine between the centred query and a learned direction.
    unseen_match subtracts separate running centres from standardized queries and references. It sets m to one minus
    the largest category mean cosine over represented answers. Each centre moves 1 - momentum of the way toward its
    current mean at each update. Softmax over the named and unmatched logits gives the forecast."""
    def __init__(self, init=None, width=None, unseen_match=False, peer_match=False):
        super().__init__()
        values = torch.tensor(init if init is not None else [1., 0., 1., 0., -3.], dtype=torch.float32)
        self.peer_match = peer_match
        self._coefficients = nn.Parameter(torch.cat((values, values.new_zeros(2))) if peer_match else values)
        self.direction = self.unseen = None
        self.register_buffer('centres', torch.zeros(2, width) if unseen_match else None)
        if width and not unseen_match and not peer_match:
            generator = torch.Generator().manual_seed(0)
            self.direction = nn.Parameter(torch.randn(width, generator=generator) / math.sqrt(width))
        if width and not peer_match:
            self.unseen = nn.Parameter(torch.zeros(2))

    def handle(self):
        """Return checkpoint data for the unmatched-answer feature, or None if it has no separate parameters."""
        if self.centres is not None:
            point_D, reference_D = self.centres.cpu()
            return dict(kind='match', unseen=self.unseen.detach().cpu(),
                        point_centre=point_D, reference_centre=reference_D)
        if self.direction is None:
            return None
        return {'direction': self.direction.detach().cpu(), 'unseen': self.unseen.detach().cpu()}

    def load_handle(self, saved):
        with torch.no_grad():
            if saved.get('kind') == 'match':
                self.centres.copy_(torch.stack([saved['point_centre'], saved['reference_centre']]))
            else:
                self.direction.copy_(saved['direction'])
            self.unseen.copy_(saved['unseen'])

    def handle_log(self):
        if self.unseen is None:
            return ''
        label = f" | unseen handle {self.unseen.detach().tolist()}"
        if self.centres is not None:
            point, reference = self.centres.norm(dim=1).tolist()
            label += f" | point centre norm {point:.4g} | reference centre norm {reference:.4g}"
        return label

    def terms(self, *args, fixed=False, peers=None):
        direction = self.direction
        if fixed and direction is not None:
            direction = direction.detach()
        return group_terms(*args, direction=direction, centres=self.centres, peers=peers, peer_match=self.peer_match)

    def mismatch_totals(self):
        if self.peer_match or self.centres is not None:
            return self._coefficients.new_zeros(5, dtype=torch.float64)
        return None

    def centre_totals(self, references_JD, mean_D, sd_D):
        if self.centres is None:
            return None
        reference = _state_total(references_JD, mean_D, sd_D)
        return torch.stack([torch.zeros_like(reference), reference])

    def update_centres(self, totals, momentum=0.99):
        self.centres.lerp_(totals[:, :-1] / totals[:, -1:], 1 - momentum)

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

    def logits(self, score, cnt, u, fixed=False, unseen_cos=None):
        q = self._coefficients.detach() if fixed else self._coefficients
        ab = None
        if self.peer_match:
            q, ab = q[:-2], q[-2:]
        elif self.unseen is not None:
            ab = self.unseen.detach() if fixed else self.unseen
        lg = (q[0] + q[1] * u)[:, None] * score
        lg = lg + (q[2] + q[3] * u)[:, None] * torch.log(cnt.clamp(min=1))
        special = q[4].expand(len(lg)) if len(q) == 5 else q[4] + q[5] * u
        if ab is not None:
            special = special + (ab[0] + ab[1] * u) * unseen_cos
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


class LatentPredictor(nn.Module):
    """For a centred cue state x, let z = normalize(x @ R). The fixed D by width matrix R has orthonormal columns
    and uses the same seed for each initialization. Predict a later projection as normalize(z + z @ A).
    The trainable width by width matrix A starts at zero, so the first prediction copies z."""
    def __init__(self, D, width=64):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.register_buffer('R', torch.linalg.qr(torch.randn(D, width, generator=generator))[0])
        self.A = nn.Parameter(torch.zeros(width, width))

    def project(self, centred_PD):
        return F.normalize(centred_PD @ self.R, dim=-1)

    def predict(self, z_PK):
        return F.normalize(z_PK + z_PK @ self.A, dim=-1)


class ChunkPredictor(nn.Module):
    """Predict from the centred unit cue state z and the intervening tokens. Read those tokens alone with the
    adapter off. Standardize their cue state with training chunk statistics and scale it to norm sqrt(D) to give e.
    A linear map E compresses e to width features. Let h = T([sqrt(D)*z, E(e)]), where T has a hidden GELU layer
    and D outputs. The prediction is normalize(stop_gradient(z) + h / sqrt(D)). T's last layer starts at zero,
    so the first prediction copies z. Only the transition passes gradients back to z."""
    def __init__(self, mean_D, sd_D, hidden=128, width=64):
        super().__init__()
        D = len(mean_D)
        self.register_buffer('mean', torch.as_tensor(mean_D, dtype=torch.float32))
        self.register_buffer('sd', torch.as_tensor(sd_D, dtype=torch.float32))
        self.scale = math.sqrt(D)
        self.chunk = nn.Linear(D, width)
        self.transition = nn.Sequential(nn.Linear(D + width, hidden), nn.GELU(), nn.Linear(hidden, D))
        for layer in (self.chunk, self.transition[0]):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.transition[2].weight)
        nn.init.zeros_(self.transition[2].bias)

    def encode(self, alone_BD):
        """Standardize the isolated chunks' cue states and scale each nonzero vector to norm sqrt(D)."""
        return F.normalize((alone_BD.float() - self.mean) / (self.sd + 1e-3), dim=-1) * self.scale

    def forward(self, z_PD, chunk_PD):
        update_PD = self.transition(torch.cat([self.scale * z_PD, self.chunk(chunk_PD)], 1))
        return F.normalize(z_PD.detach() + update_PD / self.scale, dim=-1)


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
                direction=None, centres=None, peers=None, peer_match=False):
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
    if direction is not None:
        unseen_P = F.normalize(centered_PD, dim=-1) @ F.normalize(direction, dim=0)
    elif centres is not None:
        points_PD = (states_ND[selected_N] - mean_D) / sd_D
        unit_PD = F.normalize(points_PD - centres[0], dim=-1)
        unit_JD = F.normalize(reference_JD - centres[1], dim=-1)
        match_PC = (((unit_PD @ unit_JD.T) * peer_PJ) @ category_JC) / count_PC.clamp(min=1)
        unseen_P = 1 - match_PC.masked_fill(count_PC == 0, -torch.inf).max(dim=1).values
    return score_PC, count_PC, target_P, position_P, unseen_P


def pair_margins(states_ND, owner_N, eligible_N, reference_JD, category_J, mean_D, sd_D):
    """For tries i and j with answers A and B, return (i, j) and s_i(A) - s_i(B) + s_j(B) - s_j(A).
    Each s is a mean centred cosine. The two eligible tries must have different answers. Both leave the prefix
    centre and the reference bank, so a third prefix and references for both answers must remain. Return each pair
    with the smaller try index first. A positive margin favours the correct assignment, and zero is a tie."""
    rows_E = torch.nonzero(eligible_N).flatten()
    empty = torch.zeros(0, 2, dtype=torch.long, device=states_ND.device), states_ND.new_zeros(0)
    if len(states_ND) < 3 or len(rows_E) < 2:
        return empty
    first_P, second_P = torch.combinations(rows_E, 2).unbind(1)
    i_P, j_P = owner_N[first_P], owner_N[second_P]
    a_P, b_P = category_J[i_P], category_J[j_P]
    row_P = torch.arange(len(i_P), device=states_ND.device)
    bank_PJ = torch.ones(len(i_P), len(reference_JD), device=states_ND.device, dtype=states_ND.dtype)
    bank_PJ[row_P, i_P] = 0.
    bank_PJ[row_P, j_P] = 0.
    category_JC = F.one_hot(category_J, int(category_J.max()) + 1).to(states_ND.dtype)
    count_PC = bank_PJ @ category_JC
    keep_P = (a_P != b_P) & (count_PC[row_P, a_P] > 0) & (count_PC[row_P, b_P] > 0)
    if not bool(keep_P.any()):
        return empty
    first_P, second_P, i_P, j_P, a_P, b_P = (x[keep_P] for x in (first_P, second_P, i_P, j_P, a_P, b_P))
    bank_PJ, count_PC, row_P = bank_PJ[keep_P], count_PC[keep_P], row_P[:int(keep_P.sum())]
    points_ND = (states_ND - mean_D) / sd_D
    centre_PD = (points_ND.sum(0) - points_ND[first_P] - points_ND[second_P]) / (len(points_ND) - 2)
    bank_mean_PD = (bank_PJ @ reference_JD) / bank_PJ.sum(1, keepdim=True)
    unit_PJD = F.normalize(reference_JD[None] - bank_mean_PD[:, None], dim=-1)

    def scores(point_P):
        unit_PD = F.normalize(points_ND[point_P] - centre_PD, dim=-1)
        cosine_PJ = torch.einsum('pd,pjd->pj', unit_PD, unit_PJD)
        return ((cosine_PJ * bank_PJ) @ category_JC) / count_PC.clamp(min=1)

    first_PC, second_PC = scores(first_P), scores(second_P)
    margin_P = first_PC[row_P, a_P] - first_PC[row_P, b_P] + second_PC[row_P, b_P] - second_PC[row_P, a_P]
    pairs_P2 = torch.stack([torch.minimum(i_P, j_P), torch.maximum(i_P, j_P)], 1)
    return pairs_P2, margin_P


@dataclass
class PassResult:
    """Each record gives the cache row, distance bin, adapted loss and adapter-off loss (NaN for an omitted read).
    Losses here are hard answer-category cross-entropies. Count tokens to the recorded first written answer, or to
    the retained prefix endpoint T1 when that position is missing.
    Auxiliary losses and comparison counts are separate totals so they can be pooled across problems."""
    records: list = field(default_factory=list)
    tokens: int = 0
    aux_sum: float = 0.
    aux_n: int = 0
    copy_sum: float = 0.
    sums: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    drift: tuple | None = None
    centre_totals: torch.Tensor | None = None  # Rows for points and references end in their sample counts.
    mismatch_totals: torch.Tensor | None = None
    shift_totals: torch.Tensor | None = None  # Each row holds a penalty, a count and a summed shift.

    def add_shift(self, row, penalty, mean_D, count):
        totals = self.shift_totals[row]
        totals[0] += penalty.detach()
        totals[1] += count
        totals[2:] += mean_D.detach().double() * count

    def add_mismatch(self, mismatch_P, unseen_P):
        miss = mismatch_P.detach().double()
        unseen_sum = (miss * unseen_P).sum()
        self.mismatch_totals += torch.stack((unseen_sum, miss.sum() - unseen_sum, miss.square().sum(),
                                             unseen_P.sum(), (~unseen_P).sum()))

    def add(self, **sums):
        for key, value in sums.items():
            self.sums[key] = self.sums.get(key, 0.) + float(value)


def _pair_reads(weight_P, earlier_P, later_P, suffix=''):
    """Sum pair weights, weighted margin changes and weighted correct assignments at each endpoint. Ties count half."""
    right = lambda d_P: (d_P > 0).to(d_P.dtype) + 0.5 * (d_P == 0).to(d_P.dtype)
    reads = dict(pair_n=weight_P.sum(), pair_move=((later_P - earlier_P) * weight_P).sum(),
                 pair_right_a=(right(earlier_P) * weight_P).sum(), pair_right_b=(right(later_P) * weight_P).sum())
    return {key + suffix: value for key, value in reads.items()}


def _state_total(states_ND, mean_D, sd_D):
    total_D = ((states_ND.detach() - mean_D) / sd_D).sum(0)
    return F.pad(total_D, (0, 1), value=len(states_ND))


def _mean_shift(states_ND, frozen_ND, sd_D):
    """Return the mean change from adapter-off states per feature, in units of frozen standard deviation."""
    off_ND = torch.as_tensor(frozen_ND, device=states_ND.device, dtype=torch.float32)
    return (states_ND - off_ND).mean(0) / sd_D


class Pass:
    """Compute losses for one problem at a time and release each position's graph before reading the next."""
    def __init__(self, data, encoder, tries, refs_mode, xmu, xsd, amu, asd,
                 marks=None, beta=0., k=5, boundary='full', aux=None, aux_k=4,
                 aux_w=1., force_td=False, stream_prompt=True, stream_cue=False,
                 reference=False, reference_chunked=False, profile=False, drift=False,
                 stream=None, chunked=True, latent=None, latent_w=0., reach=(),
                 chunk=None, chunk_w=0., chunk_span=STEP, pair_w=0., pair_span=8 * STEP, pair_k=2.,
                 shift_penalty=0., future_keys='answer'):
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
        self.latent, self.latent_w = latent, latent_w
        self.reach = tuple(reach)
        self._latent_future = {}
        self.chunk, self.chunk_w, self.chunk_span = chunk, chunk_w, chunk_span
        self.pair_w, self.pair_span, self.pair_k = pair_w, pair_span, pair_k
        self.shift_penalty = shift_penalty
        self.future_keys = future_keys
        self._responses, self._frozen, self._grades, self._alone = {}, None, None, {}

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
        self._responses = {}
        for row in rows:
            i = int(row)
            pr, rs = self.ids(i)
            end = int(self.data.meta.T1.values[i])
            if self.chunk is not None:
                self._responses[i] = rs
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

    def _targets(self, own, tgt, logits, future, t, mask):
        """Visit positions from last to first. Each try and bank keeps its own later forecasts, nearest first.
        With a later forecast, return (one_hot(answer) + beta * mean(later)) / (1 + beta) and weight 1 + beta.
        Average up to k available forecasts. Substitute reach offsets only when every requested offset and every
        one of the next k grid positions is cached before the first answer. All target forecasts are detached.
        Without a later forecast, return the hard target with weight 1 for boundary 'one' or 1 + beta for 'full'."""
        targets, weights = [], []
        with torch.no_grad():
            for row, j in enumerate(own):
                oh = F.one_hot(tgt[row], logits.shape[1]).float()
                cached = future.get(int(j), [])
                fut = [probs for _, probs, _ in cached[:self.k]]
                if self.reach:
                    before = {position: probs for position, probs, early in cached if early}
                    wanted = [t + o * STEP for o in self.reach]
                    if all(t + o * STEP in before for o in range(1, self.k + 1)) and all(w in before for w in wanted):
                        fut = [before[w] for w in wanted]
                targets.append((oh + self.beta * torch.stack(fut).mean(0)) /
                               (1. + self.beta) if fut else oh)
                weights.append(1. + self.beta if fut or self.boundary == 'full' else 1.)
            for row, j in enumerate(own):
                future.setdefault(int(j), []).insert(0, (t, logits[row].exp(), bool(mask[row])))
        return torch.stack(targets), torch.tensor(weights, device=logits.device)

    def _aux_loss(self, H, own, mask, t, refs, cats, ro, logits, future, result):
        """Predict a residual dH = (((H - xmu) / xsd) @ A @ B) * xsd. Use H + dH with the current references
        and fixed readout parameters. Evaluate the logits at the target's later token position.
        For each eligible row, target the detached aux_k-th available later forecast for its try, or the farthest
        available if fewer exist. Return aux_w times the summed cross-entropy over rows with a target.
        """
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
        sc, cnt, _, _, feature = ro.terms(H + self.aux(H), own, torch.ones_like(mask),
                                         t, refs, cats, *self.stats[:2], fixed=True)
        later_u = torch.tensor(times, device=H.device)
        logp = F.log_softmax(ro.logits(sc, cnt, later_u, fixed=True, unseen_cos=feature), -1)
        target = torch.stack(targets)
        losses = _soft_cross_entropy(target, logp)[has_N]
        result.aux_sum += float(losses.detach().sum())
        result.aux_n += int(has_N.sum())
        return self.aux_w * losses.sum()

    def _latent_loss(self, H, own, mask, t, result):
        """Sum latent_w times each point's mean cosine distance to detached projections up to k grid steps later.
        Use only points before the try's first answer. aux_sum sums the unweighted mean distances per eligible
        point. copy_sum uses the current projection as the prediction on exactly those points."""
        z_PK = self.latent.project(centred_points(H, *self.stats[:2]))
        predicted_PK = self.latent.predict(z_PK)
        total = 0.
        rows = torch.nonzero(mask).flatten().tolist()
        for row in rows:
            later = [z for position, z in self._latent_future.get(int(own[row]), []) if position - t <= self.k * STEP]
            if later:
                later_HK = torch.stack(later)
                miss = (1 - later_HK @ predicted_PK[row]).mean()
                total = total + self.latent_w * miss
                result.aux_sum += float(miss.detach())
                result.copy_sum += float((1 - later_HK @ z_PK[row].detach()).mean())
                result.aux_n += 1
        for row in rows:
            self._latent_future.setdefault(int(own[row]), []).insert(0, (t, z_PK[row].detach()))
        return total

    def _frozen_targets(self, problem, groups, pos, dev):
        """Return frozen reference directions for each try and the cosine of each eligible point with each direction."""
        xmu, xsd, amu, asd = self.stats
        frozen_JD = torch.tensor(self.data.states_ND[problem.reference_rows_J].astype(np.float32), device=dev)
        reference_JD, others_JD = std_refs(frozen_JD, amu, asd)[:2]
        unit_JJD = F.normalize(reference_JD[None] - others_JD[:, None], dim=-1)
        scores = {}
        for t, group in groups.items():
            if len(group.rows_N) < 2:
                continue
            owner_N = torch.tensor([pos[int(self.data.tri_N[r])] for r in group.rows_N], device=dev)
            states_ND = torch.tensor(self.data.states_ND[group.rows_N].astype(np.float32), device=dev)
            unit_ND = F.normalize(centred_points(states_ND, xmu, xsd), dim=-1)
            cosine_NJ = torch.einsum('nd,njd->nj', unit_ND, unit_JJD[owner_N])
            scores[t] = {int(o): cosine_NJ[n] for n, o in enumerate(owner_N) if group.loss_N[n]}
        return unit_JJD, scores

    def _chunks_alone(self, scores):
        """Map (try, start) to the isolated chunk's cue state when both endpoints have a loss."""
        keys = [(owner, t) for t in scores for owner in scores[t] if owner in scores.get(t + self.chunk_span, {})]
        chunks = [self._responses[self._try_ids[owner]][t:t + self.chunk_span] for owner, t in keys]
        return dict(zip(keys, self.encoder.read_alone(chunks))) if keys else {}

    def _chunk_loss(self, H, own, mask, t, result):
        """Use tries with loss points at t and t + chunk_span. Compare the predicted unit state and the later
        frozen cue state against the same frozen peer reference directions. Divide each cosine difference by 0.1,
        square it and average over peers. Sum over points and scale by chunk_w. Gradients enter the predictor
        and the current adapted states. The targets and chunk inputs stay frozen.

        At positions with two or more eligible rows, score four predictions on the same rows. real uses the try's
        chunk, copy keeps its current state, swap takes the chunk from the preceding row (wrapping at the start),
        and only uses the real chunk with a zero state. Evaluation records these errors without applying a loss."""
        unit_JJD, scores = self._frozen
        later = scores.get(t + self.chunk_span, {})
        rows = [row for row in torch.nonzero(mask).flatten().tolist() if int(own[row]) in later]
        if not rows:
            return 0.
        owner_P = own[rows]
        z_PD = F.normalize(centred_points(H, *self.stats[:2]), dim=-1)[rows]
        target_PJ = torch.stack([later[int(o)] for o in owner_P])
        peer_PJ = torch.ones_like(target_PJ)
        peer_PJ[torch.arange(len(rows), device=H.device), owner_P] = 0.
        chunk_PD = self.chunk.encode(torch.stack([self._alone[int(o), t] for o in owner_P]))

        def miss(predicted_PD):
            error_PJ = (torch.einsum('pd,pjd->pj', predicted_PD, unit_JJD[owner_P]) - target_PJ) / 0.1
            return (error_PJ ** 2 * peer_PJ).sum(1) / peer_PJ.sum(1)

        loss_P = miss(self.chunk(z_PD, chunk_PD))
        result.add(chunk_points=len(rows))
        if len(rows) > 1:
            with torch.no_grad():
                swapped_P = miss(self.chunk(z_PD, chunk_PD.roll(1, 0)))
                only_P = miss(self.chunk(torch.zeros_like(z_PD), chunk_PD))
                result.add(chunk_n=len(rows), chunk_real=loss_P.sum(), chunk_copy=miss(z_PD).sum(),
                           chunk_swap=swapped_P.sum(), chunk_only=only_P.sum())
        return self.chunk_w * loss_P.sum()

    def _earlier_margins(self, handles, references, groups, pos, position, cats):
        """Return earlier assignment margins keyed by try pair, detached from the gradient graph."""
        if position not in groups:
            return {}
        group = groups[position]
        ids = [int(self.data.tri_N[r]) for r in group.rows_N]
        own = torch.tensor([pos[i] for i in ids], device=self.encoder.dev)
        mask = torch.tensor(group.loss_N, device=self.encoder.dev)
        with torch.no_grad():
            states_ND = self.encoder.cue([(handles[i], position) for i in ids], adapter=self.cue_mode)
            reference_JD = std_refs(references.detach(), *self.stats[2:])[0]
            pairs_P2, margin_P = pair_margins(states_ND, own, mask, reference_JD, cats, *self.stats[:2])
        return {tuple(pair): float(margin) for pair, margin in zip(pairs_P2.tolist(), margin_P)}

    def _pair_loss(self, H, own, mask, refs, cats, earlier, result):
        """Average softplus(-((1-k) * earlier + k * later)) over pairs with both margins, where k is pair_k.
        Scale by pair_w times the number of distinct tries. Only the later margin carries gradients, through
        prefix and reference states. Report the mean change and shares of correct assignments at both endpoints
        for all pairs and for pairs with different grades. Each tie contributes half a correct assignment."""
        pairs_P2, later_P = pair_margins(H, own, mask, refs[0], cats, *self.stats[:2])
        keep = [n for n, pair in enumerate(pairs_P2.tolist()) if tuple(pair) in earlier]
        if not keep:
            return 0.
        pairs_P2, later_P = pairs_P2[keep], later_P[keep]
        earlier_P = torch.tensor(
            [earlier[tuple(pair)] for pair in pairs_P2.tolist()], device=H.device, dtype=later_P.dtype
        )
        loss = F.softplus(-((1 - self.pair_k) * earlier_P + self.pair_k * later_P)).mean()
        with torch.no_grad():
            different_P = (self._grades[pairs_P2[:, 0]] != self._grades[pairs_P2[:, 1]]).to(later_P.dtype)
            result.add(**_pair_reads(torch.ones_like(later_P), earlier_P, later_P))
            result.add(**_pair_reads(different_P, earlier_P, later_P, suffix='_diff'))
        return self.pair_w * len(set(pairs_P2.flatten().tolist())) * loss

    def _loss(self, H, own, mask, t, refs, cats, ro, grad, future, result, earlier=None, banks=None):
        td = grad and (self.beta > 0 or self.force_td)
        ax = grad and self.aux is not None
        assert not (td and ax), 'self-prediction target and separate output are separate arms'
        selected = torch.ones_like(mask) if td or ax else mask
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
            target, weight = self._targets(keys, tgt, logp.detach(), future, t, mask[selected])
            weighted = weight * _soft_cross_entropy(target, logp)
            if banks is not None:
                weighted = banks.mean_per_prefix(weighted, extra)
                loss = banks.mean_per_prefix(loss, extra)
            total = weighted[mask].sum()
            if self.latent is not None:
                total = total + self._latent_loss(H, own, mask, t, result)
            if self.chunk is not None:
                total = total + self._chunk_loss(H, own, mask, t, result)
            if earlier:
                total = total + self._pair_loss(H, own, mask, refs, cats, earlier, result)
            return loss[mask], total
        if ax:
            total = loss[mask].sum() + self._aux_loss(H, own, mask, t, refs, cats, ro, logits, future, result)
            return loss[mask].detach(), total
        return loss, loss.sum()

    def run(self, p, ro_on, ro_off=None, grad=False, norm=1., want_on=True, bank_rng=None,
            skip_singleton_pairs=False):
        result = PassResult()
        ordinary = getattr(self.data, 'future', None)
        if ordinary is not None:
            result.add(future_n=0)
            if grad and self.future_keys == 'none':
                result.add(future_on=0.)
        if want_on:
            result.mismatch_totals = ro_on.mismatch_totals()
        problem, dev = self.data.problems[p], self.encoder.dev
        if grad and want_on and self.shift_penalty:
            result.shift_totals = torch.zeros(2, 2 + len(self.stats[1]), device=dev, dtype=torch.float64)
        rows, groups = problem.try_rows_J, problem.groups
        categories_J = pd.factorize(self.data.meta.cat.values[rows])[0]
        cats = torch.tensor(categories_J, device=dev)
        banks = None
        if grad and bank_rng is not None:
            banks = _PairedBanks(categories_J, bank_rng, dev, skip_singleton_pairs)
        pos = {int(row): i for i, row in enumerate(rows)}
        start = self._tick()
        on, off = self._read(rows, groups, grad, want_on, ro_off is not None, result)
        ends = Aon = Aoff = None
        if self.refs_mode == 'adapted':
            if want_on:
                # Accumulate reference gradients across positions before backpropagating through the text once.
                ends = self.encoder.cue([(on[int(i)], None) for i in rows], adapter=self.cue_mode, grad=grad)
                Aon = ends.detach().requires_grad_(True) if grad else ends
            if ro_off is not None:
                Aoff = self.encoder.cue([(off[int(i)], None) for i in rows], adapter='off')
        else:
            assert not self.stream, 'frozen references and state-stream are separate arms'
            Aon = Aoff = torch.tensor(self.data.states_ND[problem.reference_rows_J].astype(np.float32), device=dev)
        if grad and want_on:
            result.centre_totals = ro_on.centre_totals(Aon, *self.stats[2:])
            if self.shift_penalty:
                frozen_JD = self.data.states_ND[problem.reference_rows_J]
                shift_D = _mean_shift(Aon, frozen_JD, self.stats[3])
                penalty = 0.5 * self.shift_penalty * problem.loss_points / norm * shift_D.square().mean()
                result.add_shift(1, penalty, shift_D, len(Aon))
                penalty.backward()

        result.timings['read the tries (and the drift monitor)'] = self._tick() - start
        start, future = self._tick(), {}
        self._latent_future = {}
        self._try_ids = [int(i) for i in rows]
        if want_on and self.chunk is not None:
            self._frozen = self._frozen_targets(problem, groups, pos, dev)
            self._alone = self._chunks_alone(self._frozen[1])
        if grad and self.pair_w > 0:
            self._grades = torch.tensor(self.data.meta.y1.values[rows].astype(float), device=dev)
        reverse = grad and want_on and (self.beta > 0 or self.force_td or self.aux is not None)
        for t in sorted(groups, reverse=reverse):
            group = groups[t]
            own = torch.tensor([pos[int(self.data.tri_N[r])] for r in group.rows_N], device=dev)
            mask = torch.tensor(group.loss_N, device=dev)
            ids = [int(self.data.tri_N[r]) for r in group.rows_N]
            lon = loff = None
            if want_on:
                earlier = None
                if grad and self.pair_w > 0:
                    earlier = self._earlier_margins(on, Aon, groups, pos, t - self.pair_span, cats)
                point_rows = group.rows_N[group.loss_N] if result.shift_totals is not None else None
                bank = ordinary.bank(group.rows_N[group.loss_N]) if ordinary is not None else None
                lon = self._position(on, Aon, ids, own, mask, t, cats, ro_on,
                                     grad, norm, future, result, earlier=earlier, banks=banks, point_rows=point_rows,
                                     future_bank=bank)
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
        for suffix in ('', '_diff'):
            if result.sums.get('pair_n' + suffix, 0.) > 0:
                result.add(**{'pair_problems' + suffix: 1})
        if grad and ends is not None and Aon.grad is not None:
            ends.backward(Aon.grad)
        result.timings['cue reads, losses, backward to the stored state'] = self._tick() - start
        start = self._tick()
        if grad:
            for handle in on.values():
                handle.backward()
        result.timings['sweep 2'] = self._tick() - start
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
        adapter=None, earlier=None, banks=None, point_rows=None, future_bank=None
    ):
        mode = self.cue_mode if adapter is None else adapter
        states_BD = self.encoder.cue([(handles[i], t) for i in ids], adapter=mode, grad=grad)
        if grad and result.centre_totals is not None:
            result.centre_totals[0] += _state_total(states_BD, *self.stats[:2])
        with torch.set_grad_enabled(grad):
            H = torch.where(mask[:, None], states_BD, states_BD.detach())
            refs = std_refs(references, *self.stats[2:])
            if readout.peer_match:
                try_J = self.data.meta.g.values[self._try_ids]
                refs += (torch.as_tensor(try_J, device=H.device),)
            losses, total = self._loss(H, own, mask, t, refs, cats, readout, grad, future, result, earlier, banks)
            if future_bank is not None:
                ce = self._future_term(future_bank, H[mask], own[mask], refs, handles, t, result, grad)
                if grad:
                    total = total + (ce - losses[future_bank[0]]).sum()
            if grad:
                if point_rows is not None and len(point_rows):
                    frozen = self.data.states_ND[point_rows]
                    shift_D = _mean_shift(H[mask], frozen, self.stats[1])
                    penalty = 0.5 * self.shift_penalty * len(point_rows) * shift_D.square().mean()
                    result.add_shift(0, penalty / norm, shift_D, len(point_rows))
                    total = total + penalty
                (total / norm).backward()
            elif adapter is None and self.chunk is not None:
                self._chunk_loss(H, own, mask, t, result)
        return losses.detach()

    def _tick(self):
        if self.profile and str(self.encoder.dev).startswith('cuda'):
            torch.cuda.synchronize()
        return time.time()
