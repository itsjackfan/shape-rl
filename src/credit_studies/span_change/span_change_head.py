"""Fit changes in answer logits from cue states, the hidden states after appending a short answer prompt.
Rank the resulting changes in success probability against changes measured from sampled continuations.

For a span from a to b, the low-rank head adds <W(x_b - x_a), U r_c> / sqrt(R) to the frozen start logit for
category c. The x vectors are standardized cue states. The bank holds answer-end states from other tries (sampled
responses to the same problem). r_c is their standardized mean for answer c, or zero for an unseen answer.
The frozen readout centers the query on nearby peers and the references on the bank mean before computing cosines.
The endpoint-residual form also adds the frozen logit change across the supplied span.

The geometry-difference form adds g(b) - g(a) to the frozen start logits. Both endpoints share a learned diagonal
scale on the centered query and reference coordinates. The readout g starts with zero coefficients. The position-only
control uses just log answer count and position log(1 + t/256), where t counts response tokens.

Each training span joins loss points 256 or 1,024 tokens apart and has an equal-width donor in the same try with
no shared endpoint or token. The two fits use the actual change or the donor change to predict the same target.
Cross-entropy weights spans equally. The target is the try's answer category or, for --target endpoint, the frozen
distribution at its actual end. Only loss on held-out training problems selects weights. Training loss and peak
gradient norm summarize updates since the preceding check, including partial epochs with --first-epoch-checks 4.

On the old set (development problems), the yardstick ranks changes in expected grade at measured positions.
A donor is the closest-width disjoint span between eligible pre-answer states. Use spans with both frozen donor
forecasts to compare forms: a low-rank update only needs donor states, but a residual also needs donor logits.
OUT/heads.pt holds selected weights for both fits. OUT/report.json records coverage, stopping losses, held-out
cross-entropies and credit ranks. Rescore compares actual end geometry with start geometry at the end position.

Usage: python -m credit_studies.span_change.span_change_head OUT [OPTIONS]
       python -m credit_studies.span_change.span_change_head rescore --answer A B C D E --control FIT_DIR
       python -m credit_studies.span_change.span_change_head table --full JSON ... --position-only JSON ...

N points, S spans, J sampled responses, A peer references, C answer slots, D features, R projection rank.
"""
import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from credit_studies.peer_readout.coverage_credit import centred_points, open_read
from credit import evaluate
from credit.data import A_ROOT, pool, score_points
from credit.estimator import Readout
from credit_studies.yardstick import LEVELS, cell_report, per_problem, saved_values, summary


ADAPTER = A_ROOT / "adapter"
CACHE = A_ROOT / "cache_cue"
READOUT = ADAPTER / "v2/readout0.pt"
OLD = ADAPTER / "eval_night/night_spr1_s1"
SAVED = {
    "counts and position": ADAPTER / "diag/explore_2026-11-26/position_baseline_old.npz",
    "extension": ADAPTER / "eval_iter/ext_spr_s1/score_old.values.npz",
    "original reader": ADAPTER / "eval/spr1_s1_u900/score_old.values.npz",
}
WIDTHS = (256, 1024)
GEOMETRY = "geometry-difference"
FIXED = "fixed-base exchange"
POSITION = "position-only"
POSITION_HEAD = "position-only head"
FULL = "full head"
FULL_EXCHANGE = "full head exchange"
FULL_FIXED = "full head fixed-base exchange"


DECISIONS = {
    "positive control": "Compare held-out endpoint probability changes and pooled development within-try credit "
                        "with the measured teacher. Poor recovery calls for diagnosing the form and fit first.",
    "answer target": "Read within-try rank on common development spans ending more than 1,024 tokens before "
                     "the first answer. Repeated real-over-exchange gains across seeds, with teacher recovery "
                     "and improvement over frozen, motivate testing adapted states.",
    "controls": "A gain lost with the fixed-base donor supports time-specific learned corrections. A gain "
                "retained with that donor calls for checking calibration. A gain confined to saved peers "
                "calls for examining exposed peer content.",
    "other outcomes": "If only answer loss improves, stop tuning this head for credit. Differing seed signs, "
                      "thin common coverage or weak continuation-half agreement leave far placement unresolved.",
}


def uses_donor(name):
    exchanged = ("exchanged span", FIXED, FULL_EXCHANGE, FULL_FIXED)
    return name in exchanged or name.startswith("exchanged head at stopping check:")


@dataclass(frozen=True)
class Recipe:
    seed: int = 17
    rank: int = 16
    batch: int = 512
    lr: float = 3e-4
    weight_decay: float = 0.01
    epochs: int = 8
    patience: int = 2
    stopping_fraction: float = 0.1
    target: str = "answer"
    form: str = "low-rank"
    first_epoch_checks: int = 1
    geometry: str = "full"


class ChangeHead(nn.Module):
    """Add the dot product of projected state change and category mean to each logit, scaled by 1/sqrt(rank)."""
    def __init__(self, width, rank, form="low-rank"):
        super().__init__()
        self.form = form
        self.change = nn.Linear(width, rank, bias=False)
        self.answer = nn.Linear(width, rank, bias=False)
        nn.init.zeros_(self.change.weight)

    def forward(self, delta_SD, bank_SCD):
        return torch.einsum("sr,scr->sc", self.change(delta_SD), self.answer(bank_SCD)) / self.change.out_features**0.5


class Bank:
    """Group states from other responses by answer category. A zero vector represents an unseen answer."""
    def __init__(self, peers_AD, categories_A):
        self.names_C, index_A, self.count_C = np.unique(categories_A, return_inverse=True, return_counts=True)
        self.mean_AC = (index_A[:, None] == np.arange(len(self.names_C))) / self.count_C
        self.centered_AD = peers_AD - peers_AD.mean(0)
        self.norm_A = np.linalg.norm(self.centered_AD, axis=1)
        named_CD = self.mean_AC.T @ peers_AD
        self.references_CD = np.pad(named_CD.astype(np.float32), ((0, 1), (0, 0)))

    def scores(self, centered_ND):
        return np.stack([self.reader_scores(x_D) for x_D in centered_ND])

    def reader_scores(self, x_D):
        """Average cosine similarities within each answer category for one query."""
        cosine_A = (self.centered_AD @ x_D) / (self.norm_A * np.linalg.norm(x_D) + 1e-9)
        return np.array([cosine_A[members].mean() for members in self.mean_AC.T != 0])

    def forecast(self, centered_ND, t_N, q_Q):
        scores_NC = self.scores(centered_ND)
        return np.stack([Readout.numpy_logits(q_Q, scores_C, self.count_C, np.log1p(t / 256))
                         for scores_C, t in zip(scores_NC, t_N)])

    def target(self, own):
        match_C = np.flatnonzero(self.names_C == own)
        return int(match_C[0]) if len(match_C) else len(self.names_C)


class FitBank(Bank):
    """Use batched cosines and float64 category weights for fits and ranks.
    The frozen reader identity check reduces one point at a time.
    """
    def scores(self, centered_ND):
        dot_NA = centered_ND @ self.centered_AD.T
        norms_NA = np.linalg.norm(centered_ND, axis=1)[:, None] * self.norm_A
        return (dot_NA / (norms_NA + 1e-9)) @ self.mean_AC


class GeometryHead(nn.Module):
    form = GEOMETRY

    def __init__(self, width, coefficients):
        super().__init__()
        self.scale_D = nn.Parameter(torch.ones(width))
        self.q_Q = nn.Parameter(torch.zeros(coefficients, dtype=torch.float64))

    @staticmethod
    def cosines(x_SD, refs_SAD):
        dot_SA = (x_SD[:, None] * refs_SAD).sum(-1)
        norms_SA = x_SD.norm(dim=-1, keepdim=True) * refs_SAD.norm(dim=-1)
        return dot_SA / (norms_SA + 1e-9)

    def forward(self, x_SD, refs_SAD, mean_SAC, identity_SC, log_count_SC, unseen_S, u_S):
        scaled_SA = self.cosines(x_SD * self.scale_D, refs_SAD * self.scale_D)
        # The supplied NumPy reduction fixes identity scores and their exact ties.
        shift_SA = scaled_SA - self.cosines(x_SD, refs_SAD)
        scores_SC = identity_SC + (shift_SA.double()[:, :, None] * mean_SAC).sum(1)
        q = self.q_Q
        u = u_S[:, None]
        named_SC = (q[0] + q[1] * u) * scores_SC + (q[2] + q[3] * u) * log_count_SC
        unseen_S1 = q[4].expand_as(u) if len(q) == 5 else q[4] + q[5] * u
        return named_SC.scatter(1, unseen_S[:, None], unseen_S1)


class PositionHead(GeometryHead):
    def __init__(self, width, coefficients):
        super().__init__(width, coefficients)
        self.scale_D.requires_grad_(False)

    def forward(self, x_SD, refs_SAD, mean_SAC, identity_SC, log_count_SC, unseen_S, u_S):
        q, u = self.q_Q, u_S[:, None]
        named_SC = (q[2] + q[3] * u) * log_count_SC
        unseen_S1 = q[4].expand_as(u) if len(q) == 5 else q[4] + q[5] * u
        return named_SC.scatter(1, unseen_S[:, None], unseen_S1)


class GeometryPoints:
    """Store centered states and a padded set of peer references for each sampled response."""
    def __init__(self, groups, n_rows, device):
        rows, xs, times, banks, scores = zip(*groups)
        bank_N = np.repeat(np.arange(len(groups)), [len(r) for r in rows])
        slots = max(len(b.count_C) for b in banks) + 1

        def pad_slots(array):
            return np.pad(array, ((0, 0), (0, slots - array.shape[1])))

        def tensor(array):
            return torch.as_tensor(array, device=device)

        def pad_banks(arrays):
            return nn.utils.rnn.pad_sequence([torch.from_numpy(a) for a in arrays], batch_first=True).to(device)

        self.rows = np.concatenate(rows)
        lookup_N = np.full(n_rows, -1)
        lookup_N[self.rows] = np.arange(len(self.rows))
        self.lookup_N, self.bank_N = tensor(lookup_N), tensor(bank_N)
        self.x_ND = tensor(np.concatenate(xs))
        self.u_N = tensor(np.log1p(np.concatenate(times) / 256))
        self.identity_NC = tensor(np.concatenate([pad_slots(s) for s in scores]))
        self.refs_JAD = pad_banks([b.centered_AD for b in banks])
        self.mean_JAC = pad_banks([pad_slots(b.mean_AC) for b in banks])
        self.log_count_JC = tensor(np.vstack([pad_slots(np.log(b.count_C)[None]) for b in banks]))
        self.unseen_J = tensor([len(b.count_C) for b in banks])

    def logits(self, head, rows, position_rows=None):
        i = self.lookup_N[rows]
        j = self.bank_N[i]
        position = i if position_rows is None else self.lookup_N[position_rows]
        return head(self.x_ND[i], self.refs_JAD[j], self.mean_JAC[j], self.identity_NC[i],
                    self.log_count_JC[j], self.unseen_J[j], self.u_N[position])


@torch.no_grad()
def reader_identity(groups, q_Q):
    """Measure the maximum logit difference between the geometry head at unit scale and the frozen forecast."""
    endpoints, max_error = 0, 0.
    q_Q = np.asarray(q_Q, dtype=float)
    for _, x_ND, t_N, bank, _ in groups:
        rows = np.arange(len(t_N))
        scores = np.stack([bank.reader_scores(x) for x in x_ND])
        reference = np.stack([Readout.numpy_logits(q_Q, s, bank.count_C, np.log1p(t / 256))
                              for s, t in zip(scores, t_N)])
        geometry = GeometryPoints([(rows, x_ND, t_N, bank, scores)], len(rows), "cpu")
        teacher = GeometryHead(x_ND.shape[1], len(q_Q))
        teacher.q_Q.copy_(torch.from_numpy(q_Q))
        for ix in torch.from_numpy(rows).split(128):
            logits = geometry.logits(teacher, ix)
            error = logits - torch.from_numpy(reference[ix.numpy()])
            max_error = np.maximum(max_error, error.abs().max().item())
        endpoints += len(rows)
    return dict(endpoints=endpoints, max_absolute_logit_error=float(max_error) if endpoints else None)


def grid_pairs(t_N):
    row = {t: i for i, t in enumerate(t_N)}
    return np.asarray([(i, row[t + w]) for i, t in enumerate(t_N) for w in WIDTHS if t + w in row],
                      dtype=int).reshape(-1, 2)


def donors(t_N, pairs_S2, candidates, rng, exact):
    """Choose a disjoint donor span and break nearest-length ties with the seeded generator."""
    other_a, other_b = candidates.T
    start, end = t_N[other_a], t_N[other_b]
    out_S2 = np.full_like(pairs_S2, -1)
    for s, (a, b) in enumerate(pairs_S2):
        disjoint = (end < t_N[a]) | (start > t_N[b])
        gap = np.abs((end - start) - (t_N[b] - t_N[a]))
        valid = np.flatnonzero(disjoint & ((gap == 0) if exact else True))
        if len(valid):
            closest = valid[gap[valid] == gap[valid].min()]
            out_S2[s] = candidates[rng.choice(closest)]
    return out_S2


def training_tries(data, problem, q_Q, geometry_groups=None, bank_type=Bank):
    """Use positions with a training target as endpoints and all same-position peer states for centering."""
    rows, centered = [], []
    for group in problem.groups.values():
        states_ND = (data.states_ND[group.rows_N].astype(np.float32) - data.xmu_D) / data.xsd_D
        others_ND = (states_ND.sum(0) - states_ND) / (len(states_ND) - 1)
        rows.append(group.rows_N[group.loss_N])
        centered.append((states_ND - others_ND)[group.loss_N])
    row_N, centered_ND = np.concatenate(rows), np.concatenate(centered)
    ref_JD = (data.states_ND[problem.reference_rows_J].astype(np.float32) - data.amu_D) / data.asd_D
    cat_J = data.meta.cat.values[problem.try_rows_J]
    for j, owner in enumerate(problem.try_rows_J):
        mask_N = data.tri_N[row_N] == owner
        t_N = data.tt_N[row_N[mask_N]]
        pairs_S2 = grid_pairs(t_N)
        if not len(pairs_S2):
            continue
        peer_J = problem.try_rows_J != owner
        bank = bank_type(ref_JD[peer_J], cat_J[peer_J])
        logits_NC = bank.forecast(centered_ND[mask_N], t_N, q_Q)
        if geometry_groups is not None:
            x_ND = centered_ND[mask_N]
            geometry_groups.append((row_N[mask_N], x_ND, t_N, bank, bank.scores(x_ND)))
        yield t_N, row_N[mask_N], pairs_S2, bank.references_CD, logits_NC, bank.target(cat_J[j])


def problem_splits(data, recipe):
    train = sorted(k for k, p in data.problems.items() if p.split == "train")
    order = np.random.default_rng(recipe.seed).permutation(train)
    stop = set(order[:max(1, round(len(order) * recipe.stopping_fraction))])
    return {k: ("stop" if k in stop else p.split) for k, p in data.problems.items() if p.split in ("train", "val")}


@dataclass
class Examples:
    states_ND: torch.Tensor | None
    scale_D: torch.Tensor
    bank_JCD: torch.Tensor | None
    frozen_NC: torch.Tensor
    target: torch.Tensor  # S answer indices or S x C frozen endpoint probabilities
    rows_S5: torch.Tensor  # bank, actual endpoints, exchange endpoints
    geometry: GeometryPoints | None = None
    coefficients: int = 0

    def logits(self, head, index_S, exchange):
        rows_S5 = self.rows_S5[index_S]
        base_SC = self.frozen_NC[rows_S5[:, 1]]
        if head is None:
            return base_SC
        a_S, b_S = (rows_S5[:, 3:5] if exchange else rows_S5[:, 1:3]).T
        if head.form == GEOMETRY:
            start_SC = self.geometry.logits(head, a_S)
            end_SC = self.geometry.logits(head, b_S)
            if exchange == FIXED:
                return fixed_base_logits(self.frozen_NC[rows_S5[:, 2]], start_SC, end_SC,
                                         self.frozen_NC[a_S], self.frozen_NC[b_S])
            return geometry_forecast(base_SC, start_SC, end_SC)
        if head.form == "endpoint-residual":
            base_SC = endpoint_base(base_SC, self.frozen_NC[a_S], self.frozen_NC[b_S], exchange)
        delta_SD = (self.states_ND[b_S].float() - self.states_ND[a_S].float()) / self.scale_D
        return base_SC + head(delta_SD, self.bank_JCD[rows_S5[:, 0]])

    def loss(self, head, index_S, exchange, reduction="mean"):
        logits_SC = self.logits(head, index_S, exchange)
        target = self.target[index_S]
        if target.ndim == 1:
            return F.cross_entropy(logits_SC, target, reduction=reduction)
        # Padded slots have log probability -inf and zero teacher mass.
        logp_SC = logits_SC.log_softmax(1).masked_fill(logits_SC.isneginf(), 0.)
        loss_S = -(target * logp_SC).sum(1)
        return loss_S.sum() if reduction == "sum" else loss_S.mean()


def endpoint_base(earlier_SC, start_SC, end_SC, exchange):
    if not exchange:
        return end_SC
    # Add only the donor change to the real anchor. Preserve its -inf padding.
    change_SC = (end_SC - start_SC).masked_fill(earlier_SC.isneginf(), 0.)
    return earlier_SC + change_SC


def fixed_base_logits(real_end, start, end, frozen_start, frozen_end):
    """Add the donor span’s learned change minus its frozen change to the actual frozen end logits."""
    donor_change = (frozen_end - frozen_start).masked_fill(frozen_start.isneginf(), 0.)
    return real_end.detach() + ((end - start) - donor_change)


def geometry_forecast(earlier, start, end):
    """Preserve both zero-change and exact-teacher ties without changing either endpoint gradient."""
    anchor = earlier.detach()
    return torch.where(anchor == start, (anchor - start) + end, anchor + (end - start))


def make_examples(data, q_Q, recipe, device, bank_type=Bank):
    rng = np.random.default_rng(recipe.seed)
    banks, logits, targets, rows, split, problems, widths = [], [], [], [], [], [], []
    groups = [] if recipe.form == GEOMETRY else None
    for code, subset in problem_splits(data, recipe).items():
        tries = training_tries(data, data.problems[code], q_Q, groups, bank_type)
        for t_N, row_N, pairs, refs_CD, base_NC, target in tries:
            swap = donors(t_N, pairs, pairs, rng, exact=True)
            swap_rows = np.where(swap >= 0, row_N[swap], -1)
            rows.append(np.column_stack((np.full(len(pairs), len(banks)), row_N[pairs], swap_rows)))
            banks.append(torch.from_numpy(refs_CD))
            logits.append((row_N, base_NC))
            targets.append(np.full(len(pairs), target))
            split.extend([subset] * len(pairs))
            problems.extend([code] * len(pairs))
            widths.extend(np.diff(t_N[pairs], axis=1).ravel())

    slots = max(len(bank_CD) for bank_CD in banks)
    dtype = np.float64 if groups is not None else np.float32
    frozen_NC = np.full((len(data.states_ND), slots), -np.inf, dtype)
    for row_N, base_NC in logits:
        frozen_NC[row_N, :base_NC.shape[1]] = base_NC
    frozen_NC = torch.as_tensor(frozen_NC, device=device)
    rows_S5 = np.concatenate(rows)
    rows_device = torch.as_tensor(rows_S5, device=device)
    target = torch.as_tensor(np.concatenate(targets), device=device)
    if recipe.target == "endpoint":
        target = frozen_NC[rows_device[:, 2]].softmax(1)
    geometry = GeometryPoints(groups, len(frozen_NC), device) if groups is not None else None
    states = torch.as_tensor(data.states_ND, device=device) if geometry is None else None
    bank = nn.utils.rnn.pad_sequence(banks, batch_first=True).to(device) if geometry is None else None
    examples = Examples(states, torch.as_tensor(data.xsd_D, device=device), bank, frozen_NC, target,
                        rows_device, geometry, len(q_Q))
    subsets, coverage = {}, {}
    split_S, problem_S, width_S = np.asarray(split), np.asarray(problems), np.asarray(widths)
    for name in ("train", "stop", "val"):
        mask_S = split_S == name
        eligible_S = mask_S & (rows_S5[:, 3] >= 0)
        masks = {name + " all": mask_S, name: eligible_S}
        if name == "val":
            after_S = data.tt_N[rows_S5[:, 3]] > data.tt_N[rows_S5[:, 2]]
            masks["val donor before"] = eligible_S & ~after_S
            masks["val donor after"] = eligible_S & after_S
        for label, mask in masks.items():
            subsets[label] = torch.as_tensor(np.flatnonzero(mask), device=device)
            coverage[label] = dict(problems=len(np.unique(problem_S[mask])), spans=int(mask.sum()),
                                   widths={w: int(np.sum(mask & (width_S == w))) for w in WIDTHS})
    return examples, subsets, coverage


@torch.no_grad()
def forecast_loss(examples, head, index_S, exchange, batch):
    if not len(index_S):
        return None
    total = 0.
    for ix_S in index_S.split(batch):
        total += examples.loss(head, ix_S, exchange, reduction="sum").item()
    return total / len(index_S)


def train_epoch(examples, head, optimizer, order_S, exchange, batch):
    total, max_norm = 0., 0.
    for ix_S in order_S.split(batch):
        loss = examples.loss(head, ix_S, exchange)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(head.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
        total += loss.item() * len(ix_S)
        max_norm = max(max_norm, norm.item())
    return total / len(order_S), max_norm


def stopping_grid(train_S, recipe):
    """Place stopping checks at minibatch boundaries using one permutation per epoch."""
    batches = (len(train_S) + recipe.batch - 1) // recipe.batch
    for epoch in range(recipe.epochs):
        order_S = train_S[torch.randperm(len(train_S), device=train_S.device)]
        checks = min(recipe.first_epoch_checks, batches) if epoch == 0 else 1
        start = 0
        for i in range(1, checks + 1):
            end = (i * batches + checks - 1) // checks
            progress = epoch + 1 if end == batches else epoch + end / batches
            yield progress, epoch * batches + end, order_S[start * recipe.batch:end * recipe.batch]
            start = end


def fit(examples, subsets, recipe, exchange, real_checkpoints=None):
    torch.manual_seed(recipe.seed)
    device = examples.frozen_NC.device
    width = len(examples.scale_D)
    geometry_head = PositionHead if recipe.geometry == POSITION else GeometryHead
    head = (geometry_head(width, examples.coefficients) if recipe.form == GEOMETRY
            else ChangeHead(width, recipe.rank, recipe.form)).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=recipe.lr, weight_decay=recipe.weight_decay)

    def record_check(epoch, updates):
        if real_checkpoints is not None and (not exchange or recipe.form == GEOMETRY):
            arm = "exchanged" if exchange else "real"
            label = f"{arm} head at stopping check: epoch {epoch:g}, updates {updates}"
            real_checkpoints[label] = copy.deepcopy(head).cpu()

    train_S, stop_S = subsets["train"], subsets["stop"]
    best = forecast_loss(examples, head, stop_S, exchange, recipe.batch)
    history = [dict(epoch=0, updates=0, stop_loss=best)]
    record_check(0, 0)
    weights, best_epoch = copy.deepcopy(head.state_dict()), 0
    for epoch, updates, order_S in stopping_grid(train_S, recipe):
        loss, norm = train_epoch(examples, head, optimizer, order_S, exchange, recipe.batch)
        score = forecast_loss(examples, head, stop_S, exchange, recipe.batch)
        if not np.isfinite([loss, score]).all():
            raise ValueError(f"nonfinite loss at epoch {epoch}")
        history.append(dict(epoch=epoch, updates=updates, train_loss=loss, stop_loss=score, max_grad_norm=norm))
        record_check(epoch, updates)
        print("exchange" if exchange else "real", history[-1], flush=True)
        if score < best:
            best, weights, best_epoch = score, copy.deepcopy(head.state_dict()), epoch
        if epoch - best_epoch >= recipe.patience:
            break
    head.load_state_dict(weights)
    return head, dict(selected_epoch=best_epoch, epochs=history)


@torch.no_grad()
def endpoint_recovery(examples, head, index_S, batch):
    """Squared error in the change of the answer probability vector, summed over slots per span."""
    zero_error, fit_error = 0., 0.
    for ix in index_S.split(batch):
        teacher = examples.target[ix]
        earlier = examples.logits(None, ix, False).softmax(1)
        fitted = examples.logits(head, ix, False).softmax(1)
        zero_error += F.mse_loss(earlier, teacher, reduction="sum").item()
        fit_error += F.mse_loss(fitted, teacher, reduction="sum").item()
    return dict(spans=len(index_S), teacher_change_mean_squared_l2=zero_error / len(index_S),
                fit_error_mean_squared_l2=fit_error / len(index_S),
                fraction_squared_error_removed=1 - fit_error / zero_error if zero_error else None)


def train_heads(data, q_Q, recipe, device, real_checkpoints=None):
    examples, subsets, coverage = make_examples(data, q_Q, recipe, device, FitBank)
    heads, history = {}, {}
    losses = {}
    samples = {"all": "val all", "with exchange": "val",
               "donor before": "val donor before", "donor after": "val donor after"}
    for label, subset in samples.items():
        losses[label] = {"earlier only": forecast_loss(examples, None, subsets[subset], False, recipe.batch)}
    for name, exchange in (("span change", False), ("exchanged span", True)):
        head, history[name] = fit(examples, subsets, recipe, exchange, real_checkpoints)
        for label, subset in samples.items():
            if label != "all" or not exchange:
                losses[label][name] = forecast_loss(examples, head, subsets[subset], exchange, recipe.batch)
        if recipe.form == GEOMETRY and not exchange:
            for label, subset in samples.items():
                if label != "all":
                    losses[label][FIXED] = forecast_loss(examples, head, subsets[subset], FIXED, recipe.batch)
            if recipe.target == "endpoint":
                recovery = {label: endpoint_recovery(examples, head, subsets[subset], recipe.batch)
                            for label, subset in samples.items() if len(subsets[subset])}
        heads[name] = head.cpu()
    report = dict(coverage=coverage, fits=history, val_cross_entropy=losses)
    if recipe.form == GEOMETRY and recipe.target == "endpoint":
        report["held-out endpoint change recovery"] = recovery
    return heads, report


def old_forecasts(points, meta, states, readout, geometry_groups=None, peer_ok_N=None, bank_type=Bank):
    """Use the nearest eligible point within 128 tokens from each other answered response."""
    t_N = points.t.values
    tries_N = points.trace_id.values
    q_Q = np.asarray(readout["params"], float)
    banks, grades, logits = {}, {}, {}
    by_try = {}
    frozen_N = np.full(len(points), np.nan)
    stream = centred_points(points, meta, states, "off", readout, peer_ok_N=peer_ok_N)
    for row, x_D, _, cats_A, grades_A, _, (_, refs_AD) in stream:
        key = tries_N[row]
        if key not in banks:
            banks[key] = bank_type(refs_AD, cats_A)
            grade_C = grades_A @ banks[key].mean_AC
            grades[key] = torch.as_tensor(np.append(grade_C, readout["unm_grade"]))

        lg_C = banks[key].forecast(x_D[None], [t_N[row]], q_Q)[0]
        logits[row] = torch.from_numpy(lg_C)
        frozen_N[row] = (logits[row].softmax(0) @ grades[key]).item()
        if geometry_groups is not None:
            by_try.setdefault(key, []).append((row, x_D, banks[key].scores(x_D[None])[0]))
    for key, group in by_try.items():
        rows, xs, scores = zip(*group)
        geometry_groups.append((np.array(rows), np.stack(xs), t_N[list(rows)], banks[key], np.stack(scores)))
    return banks, grades, logits, frozen_N


@torch.no_grad()
def value_change(head, delta_SD, bank, logits_SC, grade_C, base_SC=None):
    references_CD = torch.from_numpy(bank.references_CD)
    update_SC = head(torch.from_numpy(delta_SD), references_CD.expand(len(delta_SD), -1, -1))
    base_SC = logits_SC if base_SC is None else base_SC
    difference_SC = (base_SC + update_SC).softmax(1) - logits_SC.softmax(1)
    return (difference_SC @ (grade_C - grade_C[-1])).numpy()


def old_donors(t_N, first_N, end_N, pairs, rng):
    cutoff_N = np.where(np.isfinite(first_N) & (first_N >= 0), np.minimum(first_N, end_N), end_N)
    eligible_N = (t_N > 0) & (t_N < cutoff_N)
    ordered_NN = (t_N[:, None] < t_N[None, :]) & eligible_N[:, None] & eligible_N[None, :]
    return donors(t_N, pairs, np.argwhere(ordered_NN), rng, exact=False)


def score_spans(head, delta_SD, anchor_S, endpoints_S2, forecasts, key, exchange):
    banks, grades, logits, saved_N = forecasts
    if head.form == "endpoint-residual" and not exchange:
        b_S = endpoints_S2[:, 1]
        later_SC = torch.stack([logits[r] for r in b_S])
        change_S = saved_N[b_S] - saved_N[anchor_S]
        change_S += value_change(head, delta_SD, banks[key], later_SC, grades[key])
    else:
        earlier_SC = torch.stack([logits[r] for r in anchor_S])
        base_SC = earlier_SC
        if head.form == "endpoint-residual":
            start_SC, end_SC = [torch.stack([logits[r] for r in rows]) for rows in endpoints_S2.T]
            base_SC = endpoint_base(earlier_SC, start_SC, end_SC, exchange)
        change_S = value_change(head, delta_SD, banks[key], earlier_SC, grades[key], base_SC)
    assert np.isfinite(change_S).all(), f"non-finite predicted change in {key}"
    return change_S


def donor_groups(points, states, a_S, b_S, valid_S, rng):
    state_row = {(str(k), int(t)): i for i, (k, t) in enumerate(zip(states["keys"], states["ts"]))}
    t_N, key_N = points.t.values, points.trace_id.values
    row_N = np.array([state_row.get((str(k), int(t)), -1) for k, t in zip(key_N, t_N)])
    for key, group in points.groupby("trace_id", sort=False):
        spans_S = np.flatnonzero(valid_S & (key_N[a_S] == key))
        if not len(spans_S):
            continue
        idx_N = group.index.values
        idx_N = idx_N[(row_N[idx_N] >= 0) & (t_N[idx_N] <= group.T1.values)]
        idx_N = idx_N[np.argsort(t_N[idx_N])]
        pos = {r: i for i, r in enumerate(idx_N)}
        pairs = np.array([(pos[a_S[s]], pos[b_S[s]]) for s in spans_S])
        local_t = t_N[idx_N]
        swap = old_donors(local_t, points["first"].values[idx_N], points.T1.values[idx_N], pairs, rng)
        yield key, spans_S, idx_N, row_N[idx_N], pairs, swap


def old_changes(points, states, readout, forecasts, heads, a_S, b_S, rng):
    frozen_N = forecasts[-1]
    scale_D = np.asarray(readout["xsd"], np.float32)
    out = {name: np.full(len(a_S), np.nan) for name in heads}
    donor_width_S, donor_after_S = np.full(len(a_S), np.nan), np.full(len(a_S), np.nan)
    donor_forecast_S = np.zeros(len(a_S), bool)
    valid_S = np.isfinite(frozen_N[a_S]) & np.isfinite(frozen_N[b_S])
    out["earlier only"] = np.where(valid_S, 0., np.nan)
    for key, spans_S, idx_N, raw_rows, pairs, swap in donor_groups(points, states, a_S, b_S, valid_S, rng):
        local_t = points.t.values[idx_N]
        ok = swap[:, 0] >= 0
        donor_width_S[spans_S[ok]] = np.diff(local_t[swap[ok]], axis=1).ravel()
        # Some raw donors lack the nearby peer needed for endpoint forecasts.
        donor_forecast_S[spans_S[ok]] = np.isfinite(frozen_N[idx_N[swap[ok]]]).all(1)
        donor_after_S[spans_S[ok]] = local_t[swap[ok, 0]] > local_t[pairs[ok, 1]]

        raw_ND = states["off"][raw_rows].astype(np.float32)
        if heads["exchanged span"].form == "endpoint-residual":
            ok = donor_forecast_S[spans_S]
        for name, head in heads.items():
            exchange = name == "exchanged span"
            ends, keep = (swap, ok) if exchange else (pairs, np.ones(len(pairs), bool))
            if not keep.any():
                continue
            selected = spans_S[keep]
            u, v = ends[keep].T
            delta_SD = (raw_ND[v] - raw_ND[u]) / scale_D
            out[name][selected] = score_spans(head, delta_SD, a_S[selected], idx_N[ends[keep]], forecasts, key, exchange)
    return out, donor_width_S, donor_after_S, donor_forecast_S


def add_real_minus_control(report, baseline):
    for block in report.values():
        for control in ("frozen reader", "exchanged span", FIXED, POSITION_HEAD, FULL_EXCHANGE, FULL_FIXED):
            gap = block.get(f"{control} minus {baseline}")
            if gap:
                lower, upper = gap["ci95"]
                block[f"{baseline} minus {control}"] = dict(gap, mean=-gap["mean"], ci95=[-upper, -lower])


def credit_cells(points, a_S, b_S, bins, changes, donors, residual, positive_gaps=False, endpoint=False):
    """Rank changes in distance bins with at least ten shared spans and across pooled pre-answer spans."""
    donor_width_S, donor_after_S, donor_forecast_S = donors
    prob_S, key_S = points.prompt_id.values[a_S], points.trace_id.values[a_S]
    dy_S = points.v.values[b_S] - points.v.values[a_S]
    width_S = points.t.values[b_S] - points.t.values[a_S]
    problems_P = np.unique(points.prompt_id.values)
    draws_RP = evaluate._bootstrap(problems_P)
    right_NC = np.stack(points.v_out.values) == 1
    half = right_NC.shape[1] // 2
    first_N, second_N = right_NC[:, :half].mean(1), right_NC[:, half:].mean(1)
    halves = (first_N[b_S] - first_N[a_S], second_N[b_S] - second_N[a_S])
    members = dict(bins)
    members["before the answer, all distances"] = np.any([m for c, m in bins if c.startswith("before")], axis=0)
    samples = {"full": True, "with exchange": True,
               "donor before": donor_after_S == 0, "donor after": donor_after_S == 1}
    # Residual exchange already requires both donor forecasts. Low rank can score more rows.
    if not residual and np.any(np.isfinite(donor_after_S) & ~donor_forecast_S):
        for label in ("with exchange", "donor before", "donor after"):
            samples[label + ", frozen endpoints available"] = samples[label] & donor_forecast_S
    cells = {}
    for cell, member_S in members.items():
        for sample, direction in samples.items():
            paired = sample != "full"
            names = [k for k in changes if paired or not uses_donor(k)]
            keep = member_S & direction & np.logical_and.reduce([np.isfinite(changes[k]) for k in names])
            reads = {k: (changes[k][keep], dy_S[keep]) for k in names}
            reads["reference: continuation halves"] = (halves[0][keep], halves[1][keep])
            baseline = "span change"
            if FULL in reads:
                reads[POSITION_HEAD] = reads.pop(baseline)
                baseline = FULL
            report = cell_report(reads, [baseline], prob_S[keep], key_S[keep], problems_P, draws_RP)
            if positive_gaps:
                add_real_minus_control(report, baseline)
            if endpoint:
                report["positive-control within-try recovery"] = _geometry_recovery(reads, prob_S[keep], key_S[keep])
            report.update(problems=len(np.unique(prob_S[keep])), spans=int(keep.sum()))

            label = f"{cell} | {sample}"
            cells[label] = report
            if residual and paired:
                eligible = member_S & direction & np.isfinite(donor_after_S) & np.isfinite(changes["earlier only"])
                common = label + ", frozen endpoints available"
                report.update(original_eligible_spans=int(eligible.sum()), cross_form_cell=common)
                cells[common] = report

            if not keep.any():
                continue
            report["length_min_median_max"] = np.percentile(width_S[keep], [0, 50, 100]).tolist()
            if paired:
                gap_S = np.abs(donor_width_S[keep] - width_S[keep])
                report["donor_length_absolute_error_median_max"] = [np.median(gap_S), gap_S.max()]
                report["share_of_donors_after_the_span"] = float(np.mean(donor_after_S[keep]))
    return cells


@dataclass
class GeometryForecasts:
    frozen_NC: torch.Tensor
    grade_NC: torch.Tensor
    values_N: np.ndarray
    learned: dict
    teacher: GeometryHead | None

    @classmethod
    def prepare(cls, points, meta, states, readout, peer_ok_N, saved_N, identity, bank_type):
        groups = []
        _, grades, logits, values_N = old_forecasts(points, meta, states, readout, groups, peer_ok_N, bank_type)
        if identity is not None:
            identity.update(reader_identity(groups, readout["params"]))
        if saved_N is not None:
            np.testing.assert_allclose(values_N, saved_N, rtol=1e-5, atol=1e-6)
            values_N = saved_N
        slots = max((len(row) for row in logits.values()), default=1)
        frozen_NC = torch.full((len(points), slots), -torch.inf, dtype=torch.float64)
        grade_NC = torch.zeros_like(frozen_NC)
        geometry = GeometryPoints(groups, len(points), "cpu") if groups else None
        teacher = None
        if geometry is not None:
            teacher = GeometryHead(geometry.x_ND.shape[1], len(readout["params"]))
            with torch.no_grad():
                teacher.q_Q.copy_(torch.as_tensor(readout["params"]))
        for row, lg in logits.items():
            frozen_NC[row, :len(lg)] = lg
            grade_NC[row, :len(lg)] = grades[points.trace_id.values[row]]
        return cls(frozen_NC, grade_NC, values_N, {}, teacher), geometry

    @classmethod
    @torch.no_grad()
    def build(cls, points, meta, states, readout, heads, peer_ok_N, saved_N=None, identity=None, bank_type=Bank):
        forecasts, geometry = cls.prepare(points, meta, states, readout, peer_ok_N, saved_N, identity, bank_type)
        forecasts.learned = {name: torch.zeros_like(forecasts.frozen_NC) for name in heads}
        if geometry is not None:
            for rows in torch.from_numpy(geometry.rows).split(128):
                for name, head in heads.items():
                    forecasts.learned[name][rows] = geometry.logits(head, rows)
        return forecasts

    def changes(self, a, b, u, v, mode, learned):
        if mode == FIXED:
            forecast = fixed_base_logits(self.frozen_NC[b], learned[u], learned[v], self.frozen_NC[u], self.frozen_NC[v])
        else:
            forecast = geometry_forecast(self.frozen_NC[a], learned[u], learned[v])
        return self.credit(a, b, forecast)

    def credit(self, a, b, forecast, endpoint=None):
        earlier = self.frozen_NC[a]
        later, values = (self.frozen_NC[b], self.values_N[b]) if endpoint is None else endpoint
        delta = ((forecast.softmax(1) - earlier.softmax(1)) * self.grade_NC[a]).sum(1).numpy()
        # Ranking the stored values preserves ties introduced by rounding.
        matches = (forecast == later).all(1) & (forecast != earlier).any(1)
        return np.where(matches.numpy(), values - self.values_N[a], delta)

    def score(self, a_S, b_S, swap_S2, t_N):
        u_S, v_S = swap_S2.T
        valid = np.isfinite(self.values_N[a_S]) & np.isfinite(self.values_N[b_S])
        donor = u_S >= 0
        available = donor & np.isfinite(self.values_N[swap_S2]).all(1)
        width = np.where(donor, t_N[v_S] - t_N[u_S], np.nan)
        after = np.where(donor, t_N[u_S] > t_N[b_S], np.nan)
        out = {"earlier only": np.where(valid, 0., np.nan)}
        heads = {**self.learned, FIXED: self.learned["span change"]}
        if FULL in heads:
            heads[FULL_FIXED] = heads[FULL]
        for name, learned in heads.items():
            exchange = uses_donor(name)
            keep = valid & available if exchange else valid
            u, v = (u_S, v_S) if exchange else (a_S, b_S)
            out[name] = np.full(len(a_S), np.nan)
            mode = FIXED if name == FULL_FIXED else name
            changes = self.changes(a_S[keep], b_S[keep], u[keep], v[keep], mode, learned)
            if not np.isfinite(changes).all():
                raise ValueError(f"nonfinite geometry credit for {name}")
            out[name][keep] = changes
        return out, (width, after, available), self.values_N


def geometry_yardstick(points, meta, states, readout, heads, seed, values, peer_reports, endpoint, identity=None):
    saved_N = values["frozen reader"]
    strict_N = points.t.values < points["first"].values
    forecasts = {}
    for rule, mask, values_N in (("saved", None, saved_N), ("strict", strict_N, None)):
        check = identity.setdefault(rule, {}) if identity is not None else None
        forecasts[rule] = GeometryForecasts.build(points, meta, states, readout, heads, mask, values_N,
                                                  identity=check, bank_type=FitBank)
    finite_N = np.logical_and.reduce([np.isfinite(v) for v in values.values()])
    out = {}
    for _, label, a_S, b_S, bins in evaluate._span_groups(points, finite_N, "old"):
        valid = np.isfinite(saved_N[a_S]) & np.isfinite(saved_N[b_S])
        swap_S2 = np.full((len(a_S), 2), -1)
        groups = donor_groups(points, states, a_S, b_S, valid, np.random.default_rng(seed))
        for _, spans, idx, _, _, swap in groups:
            ok = swap[:, 0] >= 0
            swap_S2[spans[ok]] = idx[swap[ok]]
        rules = {rule: forecast.score(a_S, b_S, swap_S2, points.t.values) for rule, forecast in forecasts.items()}
        tables = geometry_credit_tables(points, values, rules, a_S, b_S, bins, endpoint)
        out[label] = tables.pop("saved")
        if peer_reports is not None:
            peer_reports[label] = tables
    return out


def old_inputs(readout):
    points, meta = score_points("old")
    states, _, _, _ = open_read(f"{OLD},off", readout)
    keys_N, t_N = points.trace_id.values.astype(str), points.t.values
    values = {name: saved_values(str(path), keys_N, t_N) for name, path in SAVED.items()}
    values["frozen reader"] = saved_values(f"{OLD}/score_old.values.npz:off", keys_N, t_N)
    return points, meta, states, values


def score_old(heads, readout, seed, peer_reports=None, endpoint=False, identity=None):
    points, meta, states, values = old_inputs(readout)
    if heads["span change"].form == GEOMETRY:
        return geometry_yardstick(points, meta, states, readout, heads, seed, values, peer_reports, endpoint, identity)
    forecasts = old_forecasts(points, meta, states, readout, bank_type=FitBank)
    np.testing.assert_allclose(forecasts[-1], values["frozen reader"], rtol=1e-5, atol=1e-6)
    real = heads["span change"]
    residual = real.form == "endpoint-residual"
    if residual:
        forecasts = (*forecasts[:3], values["frozen reader"])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            initial = ChangeHead(real.change.in_features, real.change.out_features, real.form)
        heads = {"span change (epoch 0)": initial, **heads}
    finite_N = np.logical_and.reduce([np.isfinite(v_N) for v_N in values.values()])
    out = {}
    for _, label, a_S, b_S, bins in evaluate._span_groups(points, finite_N, "old"):
        changes, *donors = old_changes(points, states, readout, forecasts, heads, a_S, b_S, np.random.default_rng(seed))
        changes.update({name: v_N[b_S] - v_N[a_S] for name, v_N in values.items()})
        out[label] = credit_cells(points, a_S, b_S, bins, changes, donors, residual)
    return out


def _geometry_recovery(reads, prob_S, key_S):
    """Compute recovery from unrounded ranks within responses, weighted by eligible span counts."""
    def rank(name):
        per = per_problem(*reads[name], prob_S, key_S)
        if per:
            ranks, counts = zip(*per.values())
            return float(np.average(ranks, weights=counts))

    frozen, earlier = rank("frozen reader"), rank("earlier only")
    denominator = frozen - earlier if frozen is not None else None
    recovery = {}
    for name in reads:
        if name.startswith(("span change", POSITION_HEAD, "real head at stopping check")):
            numerator = rank(name) - earlier if earlier is not None else None
            fraction = numerator / denominator if denominator is not None and denominator > 0 else None
            recovery[name] = dict(fraction=fraction, gain_over_earlier_only=numerator)
    return dict(frozen_rank=frozen, earlier_only_rank=earlier, frozen_gain=denominator,
                definition="(head rank - earlier-only rank) / (actual frozen rank - earlier-only rank)",
                nonpositive_frozen_gain="undefined", heads=recovery)


def geometry_credit_tables(points, values, by_rule, a_S, b_S, bins, endpoint):
    """Recompute the frozen and fitted changes under each peer rule. Other readers keep their saved peers.
    Common full cells require both actual endpoints under both rules. Paired cells also require donor support."""
    changes_by_rule = {}
    for rule, (changes, _, frozen_N) in by_rule.items():
        reads = {}
        for name, value_N in values.items():
            if name == "frozen reader":
                continue
            label = name if rule == "saved" else name + " (saved peers)"
            reads[label] = value_N[b_S] - value_N[a_S]
        reads.update(changes)
        reads["frozen reader"] = frozen_N[b_S] - frozen_N[a_S]
        changes_by_rule[rule] = reads

    full_S = np.ones(len(a_S), dtype=bool)
    paired_S = np.ones(len(a_S), dtype=bool)
    for reads in changes_by_rule.values():
        for name, change_S in reads.items():
            paired_S &= np.isfinite(change_S)
            if not uses_donor(name):
                full_S &= np.isfinite(change_S)
    common_forecast_S = np.logical_and.reduce([donors[2] for _, donors, _ in by_rule.values()])

    out = {}
    for rule, reads in changes_by_rule.items():
        donors = by_rule[rule][1]
        own_cells = credit_cells(points, a_S, b_S, bins, reads, donors, True, positive_gaps=True, endpoint=endpoint)
        out[rule] = own_cells

        common_donors = (*donors[:2], common_forecast_S)
        common_reads = {name: np.where(paired_S if uses_donor(name) else full_S, change, np.nan)
                        for name, change in reads.items()}
        common_cells = credit_cells(points, a_S, b_S, bins, common_reads, common_donors, True,
                                    positive_gaps=True, endpoint=endpoint)
        out[rule + " common spans"] = common_cells
    return out


def geometry_summary(head):
    distance = (head.scale_D.detach().double() - 1).abs()
    names = ("cosine", "position × cosine", "log count", "position × log count", "unseen", "position × unseen")
    return dict(coefficients=dict(zip(names, head.q_Q.tolist())), coordinates=distance.numel(),
                coordinates_different_from_one=int(distance.count_nonzero()),
                mean_absolute_distance_from_one=distance.mean().item(),
                max_absolute_distance_from_one=distance.max().item())


def load_geometry_head(state):
    head = GeometryHead(len(state["scale_D"]), len(state["q_Q"]))
    head.load_state_dict(state)
    return head


def matched_heads(path, recipe):
    report = json.loads(path.read_text())
    expected = dict(asdict(recipe), geometry="full")
    if asdict(Recipe(**report["recipe"])) != expected or "old_credit" not in report:
        raise ValueError(f"Expected a complete full-head report with matching recipe at {path}")
    weights = torch.load(path.with_name("heads.pt"), map_location="cpu", weights_only=True)
    heads = {}
    for name, archived in ((FULL, "span change"), (FULL_EXCHANGE, "exchanged span")):
        heads[name] = load_geometry_head(weights[archived])
    return heads


@torch.no_grad()
def rescore_pair(head, geometry, forecasts, a_S, b_S):
    """Hold the starting forecast and peer references fixed when substituting end states."""
    real_S, carried_S = np.empty(len(a_S)), np.empty(len(a_S))
    for offset in range(0, len(a_S), 128):
        batch = slice(offset, offset + 128)
        a, b = a_S[batch], b_S[batch]
        earlier = forecasts.frozen_NC[a]
        start = geometry.logits(head, a)
        end = geometry.logits(head, b)
        carried = geometry.logits(head, a, position_rows=b)
        frozen_carried = geometry.logits(forecasts.teacher, a, position_rows=b)
        frozen_carried = frozen_carried.masked_fill(earlier.isneginf(), -torch.inf)
        carried_values = (frozen_carried.softmax(1) * forecasts.grade_NC[a]).sum(1).numpy()
        real_S[batch] = forecasts.credit(a, b, geometry_forecast(earlier, start, end))
        carried_S[batch] = forecasts.credit(a, b, geometry_forecast(earlier, start, carried),
                                            endpoint=(frozen_carried, carried_values))
    if not (np.isfinite(real_S).all() and np.isfinite(carried_S).all()):
        raise ValueError("Nonfinite credit on spans with two available endpoints")
    return real_S, carried_S


def mean_seed_ranks(per_seed):
    """Average the ranks of the fits within each problem, retaining its single span weight."""
    first = per_seed[0]
    return {p: (np.mean([per[p][0] for per in per_seed]), count) for p, (_, count) in first.items()}


def rescore_ranks(pairs, controls, dy_S, prob_S, try_S):
    """Each yielded row maps problems to (rank or paired rank difference, eligible span count)."""
    for name, (predicted, measured) in controls.items():
        yield "shared", name, per_problem(predicted, measured, prob_S, try_S)

    ranked = {fit: tuple(per_problem(dp, dy_S, prob_S, try_S) for dp in pair) for fit, pair in pairs.items()}
    answers = [pair for (target, _), pair in ranked.items() if target == "answer"]
    ranked["answer", "mean"] = tuple(mean_seed_ranks(side) for side in zip(*answers))
    for (target, seed), (real, carried) in ranked.items():
        family = "positive control" if target == "endpoint" else target
        fit = f"{family} mean" if seed == "mean" else f"{family} seed {seed}"
        yield fit, "real", real
        yield fit, "carried", carried
        yield fit, "real minus carried", {p: (r - carried[p][0], n) for p, (r, n) in real.items()}


def rescore_cells(points, forecasts, geometry, heads, values):
    finite_N = np.logical_and.reduce([np.isfinite(v) for v in values.values()])
    prob_N = points.prompt_id.values
    probs_P = np.unique(prob_N)
    draws_RP = evaluate._bootstrap(probs_P)
    grades_NC = np.stack(points.v_out.values) == 1
    half = grades_NC.shape[1] // 2
    first_N, second_N = grades_NC[:, :half].mean(1), grades_NC[:, half:].mean(1)

    for _, group, a_S, b_S, bins in evaluate._span_groups(points, finite_N, "old"):
        keep = np.isfinite(forecasts.values_N[a_S]) & np.isfinite(forecasts.values_N[b_S])
        a, b = a_S[keep], b_S[keep]
        pairs = {fit: rescore_pair(head, geometry, forecasts, a, b) for fit, head in heads.items()}
        before = np.zeros(len(a_S), dtype=bool)
        for name, member in bins:
            if name.startswith("before"):
                before |= member
        for cell, mask in [*bins, ("before the answer, all distances", before)]:
            member = mask[keep]
            start, end = a[member], b[member]
            measured = points.v.values[end] - points.v.values[start]
            counts = values["counts and position"]
            controls = {
                "frozen reader": (forecasts.values_N[end] - forecasts.values_N[start], measured),
                "counts and position (saved peers)": (counts[end] - counts[start], measured),
                "continuation halves": (first_N[end] - first_N[start], second_N[end] - second_N[start]),
            }
            cell_pairs = {fit: (real[member], carried[member]) for fit, (real, carried) in pairs.items()}
            for level, tries in zip(LEVELS, (None, points.trace_id.values[start])):
                rows = rescore_ranks(cell_pairs, controls, measured, prob_N[start], tries)
                for fit, entry, per in rows:
                    yield group, cell, level, fit, entry, summary(per, probs_P, draws_RP)


def rescore_command(argv):
    parser = argparse.ArgumentParser(description="Rescore selected heads on full cached development cells (CPU).")
    parser.add_argument("--answer", type=Path, nargs=5, required=True, metavar="FIT_DIR")
    parser.add_argument("--control", type=Path, required=True, metavar="FIT_DIR")
    args = parser.parse_args(argv)
    heads = {}
    for target, paths in (("answer", args.answer), ("endpoint", [args.control])):
        for path in paths:
            report = json.loads((path / "report.json").read_text())
            recipe = Recipe(**report["recipe"])
            if (recipe.form, recipe.geometry, recipe.target) != (GEOMETRY, "full", target):
                parser.error(f"Expected a full {target} geometry fit at {path}")
            state = torch.load(path / "heads.pt", map_location="cpu", weights_only=True)
            heads[target, recipe.seed] = load_geometry_head(state["span change"])
            epoch = report["forecast"]["fits"]["span change"]["selected_epoch"]
            print(f"{target} seed {recipe.seed}, selected epoch {epoch}, {path}", file=sys.stderr)
    expected = {("answer", seed) for seed in range(17, 22)}
    if set(heads) != expected | {("endpoint", 17)}:
        parser.error("Expected answer seeds 17 through 21 and positive-control seed 17")

    readout = torch.load(READOUT, map_location="cpu", weights_only=False)
    points, meta, states, values = old_inputs(readout)
    strict_N = points.t.values < points["first"].values
    print("peers", "span group", "full cell", "level", "fit", "entry", "rank or difference",
          "95% low", "95% high", "eligible problems", "eligible spans", sep="\t")
    for rule, mask, saved in (("saved", None, values["frozen reader"]), ("strict", strict_N, None)):
        forecasts, geometry = GeometryForecasts.prepare(points, meta, states, readout, mask, saved, None, FitBank)
        for group, cell, level, fit, entry, row in rescore_cells(points, forecasts, geometry, heads, values):
            bounds = row["ci95"] or ["NA", "NA"]
            rank = row["rank"] if row["rank"] is not None else "NA"
            print(rule, group, cell, level, fit, entry, rank, *bounds, row["problems"], row["spans"], sep="\t")
        del geometry


def distance_cells(report, rule):
    for group, saved in report["old_credit"].items():
        cells = saved if rule == "saved" else report["old_credit_peer_rules"][group][rule]
        for label, cell in cells.items():
            distance, _, sample = label.partition(" | ")
            if sample == "with exchange":
                yield (group, distance), cell


def comparison_rows(full_cell, position_cell, level, rule):
    full, position = full_cell[level], position_cell[level]
    counts = "counts and position" if rule.startswith("saved") else "counts and position (saved peers)"
    controls = ("frozen reader", counts, "earlier only")
    matched = {FULL: "span change", FULL_EXCHANGE: "exchanged span", FULL_FIXED: FIXED}
    matched.update({name: name for name in controls})
    for new, old in matched.items():
        if position[new] != full[old]:
            raise ValueError(f"Archived and jointly scored {old} ranks or coverage differ")
    rows = {"eligible problems": full["span change"]["problems"], "eligible spans": full["span change"]["spans"]}
    rows.update({k: position[k]["rank"] for k in controls})
    rows.update({"exchange": position[FULL_EXCHANGE]["rank"], FIXED: position[FULL_FIXED]["rank"],
                 POSITION_HEAD: position[POSITION_HEAD]["rank"], FULL: position[FULL]["rank"]})
    for label, control in (("position-only", POSITION_HEAD), ("frozen", "frozen reader"), ("exchange", FULL_EXCHANGE)):
        rows["full minus " + label] = position.get(f"{FULL} minus {control}", {}).get("mean")
    return rows


def print_tables(full_paths, position_paths, rule, level):
    full_paths = {p.resolve() for p in full_paths}
    cells, summaries, used = {}, {}, set()
    for path in position_paths:
        position = json.loads(path.read_text())
        recipe = Recipe(**position["recipe"])
        partner = Path(position["full_report"]).resolve()
        if partner not in full_paths or partner in used or recipe.seed in summaries:
            raise ValueError(f"Missing or duplicate full-report partner for {path}")
        full = json.loads(partner.read_text())
        full_cells = dict(distance_cells(full, rule))
        position_cells = dict(distance_cells(position, rule))
        if full_cells.keys() != position_cells.keys():
            raise ValueError(f"Distance cells differ for seed {recipe.seed}")
        for cell, full_cell in full_cells.items():
            cells.setdefault(cell, {})[recipe.seed] = comparison_rows(full_cell, position_cells[cell], level, rule)
        summaries[recipe.seed] = position["geometry parameters"][FULL]
        used.add(partner)
    if used != full_paths or len(used) != len(position_paths):
        raise ValueError("Expected one position-only report per full report")

    seeds = sorted(summaries)
    for (group, cell), by_seed in cells.items():
        print(f"\n{group} | {cell} | {rule} peers | with exchange | {level}")
        print("| row | " + " | ".join(map(str, seeds)) + " | mean |")
        print("|---" * (len(seeds) + 2) + "|")
        for row in by_seed[seeds[0]]:
            values = [by_seed[s][row] for s in seeds]
            mean = None if None in values else np.mean(values)
            numbers = ["—" if v is None else f"{v:.4f}" for v in [*values, mean]]
            print("| " + " | ".join([row, *numbers]) + " |")
    for seed in seeds:
        print(f"\nSeed {seed} full head: {json.dumps(summaries[seed])}")


def table_command(argv):
    parser = argparse.ArgumentParser(description="Within-cell ranks and differences paired by problem.")
    parser.add_argument("--full", type=Path, nargs="+", required=True)
    parser.add_argument("--position-only", type=Path, nargs="+", required=True)
    parser.add_argument("--peer-rule", choices=("saved", "strict", "saved common spans", "strict common spans"),
                        default="saved")
    parser.add_argument("--level", choices=("within-try rank", "problem rank"), default="within-try rank")
    args = parser.parse_args(argv)
    print_tables(args.full, args.position_only, args.peer_rule, args.level)


def main():
    if sys.argv[1:2] == ["rescore"]:
        return rescore_command(sys.argv[2:])
    if sys.argv[1:2] == ["table"]:
        return table_command(sys.argv[2:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="new directory for the fitted heads and report")
    parser.add_argument("--seed", type=int, default=17,
                        help="seed for stopping split, donors, head initialization and minibatch order")
    parser.add_argument("--target", choices=("answer", "endpoint"), default="answer",
                        help="answer identity or the frozen distribution at the real endpoint for both fits")
    parser.add_argument("--form", choices=("low-rank", "endpoint-residual", GEOMETRY), default="low-rank")
    parser.add_argument("--geometry", choices=("full", POSITION), default="full")
    parser.add_argument("--full-report", type=Path,
                        help="Score this seed's archived full heads alongside the position-only fit")
    parser.add_argument("--first-epoch-checks", type=int, choices=(1, 4), default=1,
                        help="select on the stopping split after whole batches, with optional quarter-epoch checks")
    args = parser.parse_args()
    if args.geometry == POSITION and args.form != GEOMETRY:
        parser.error("--geometry position-only requires --form geometry-difference")
    if args.full_report and args.geometry != POSITION:
        parser.error("--full-report is for the position-only comparison")
    recipe = Recipe(seed=args.seed, target=args.target, form=args.form, first_epoch_checks=args.first_epoch_checks,
                    geometry=args.geometry)
    matched = matched_heads(args.full_report, recipe) if args.full_report else {}
    args.out.mkdir(parents=True, exist_ok=False)
    path = args.out / "report.json"
    protocol = {}
    if recipe.form == GEOMETRY:
        protocol = dict(decisions=DECISIONS, peer_rules={
            "training": "Other answered tries at the same token position.",
            "saved": "Nearest available point within 128 tokens per other answered try.",
            "strict": "Same nearest-peer rule after excluding points at or after each peer's own first answer.",
        }, fixed_base="Real selected weights and real frozen later logits plus the donor's learned minus frozen change.")
        protocol["reductions"] = dict(fit_and_rank="Snapshot 64127658 batched cosines and float64 category weights.",
                                      literal_teacher="Frozen reader pointwise cosines and in-dtype category means.")
        path.write_text(json.dumps(dict(**protocol, recipe=asdict(recipe)), indent=2))
    readout = torch.load(READOUT, weights_only=False, map_location="cpu")
    data = pool(CACHE)
    for name, vector_D in (("xmu", data.xmu_D), ("xsd", data.xsd_D), ("amu", data.amu_D), ("asd", data.asd_D)):
        np.testing.assert_allclose(vector_D, np.asarray(readout[name], np.float32), rtol=1e-5, atol=1e-6, err_msg=name)
    real_checkpoints = {}
    heads, forecast = train_heads(data, np.asarray(readout["params"]), recipe, "cuda", real_checkpoints)
    report = dict(**protocol, recipe=asdict(recipe), source=__file__, device=torch.cuda.get_device_name(),
                  cache=str(CACHE), readout=str(READOUT),
                  old_states=str(OLD), saved_values={k: str(v) for k, v in SAVED.items()}, forecast=forecast)
    torch.save({k: v.state_dict() for k, v in heads.items()}, args.out / "heads.pt")
    if recipe.form == GEOMETRY:
        report["geometry parameters"] = {k: geometry_summary(v) for k, v in {**heads, **matched}.items()}
    if args.full_report:
        report["full_report"] = str(args.full_report.resolve())
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    peer_reports = {} if recipe.form == GEOMETRY else None
    identity = {} if recipe.form == GEOMETRY and recipe.target == "endpoint" else None
    report["old_credit"] = score_old({**heads, **real_checkpoints, **matched}, readout, recipe.seed,
                                     peer_reports, endpoint=recipe.target == "endpoint", identity=identity)
    if identity is not None:
        report["literal frozen reader identity"] = identity
    if peer_reports is not None:
        report["old_credit_peer_rules"] = peer_reports
    path.write_text(json.dumps(report, indent=2, allow_nan=False))
    print("Held-out forecast cross-entropy", forecast["val_cross_entropy"], flush=True)
    print(path)


if __name__ == "__main__":
    main()
