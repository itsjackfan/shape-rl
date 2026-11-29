"""Estimate per-response and per-token advantages from rewards and prefix values. A prefix is a sampled response
cut at a token position. The fitted head estimates the mean of the weighted reward after clipping to [0, 1].
For a binary correctness reward, this is the predicted probability of a correct answer.

N global tries, n local tries, b scoring rows, G tries per prompt, T completion tokens, D hidden features,
K sampled states per try, S retained step starts, Z projection features, C clusters. Rows g*G through (g+1)*G-1
belong to prompt g. The local slice selects this process's rows from the global weighted rewards.
With W padded prompt tokens, completion token t occupies column W+t. Its prefix state comes from column W+t-1.
P in r_PG counts prompt groups. A NaN reward marks an unscorable try."""
from itertools import pairwise

import torch
import torch.nn.functional as F
from torch import nn
from trl.trainer.utils import nanstd


def group_relative(rewards_N, G: int, scale: str = "group"):
    """Subtract the prompt group's mean reward. Group scaling also divides by its sample standard deviation plus
    1e-4."""
    r_PG = rewards_N.view(-1, G)
    a_PG = r_PG - r_PG.nanmean(1, keepdim=True)
    if scale == "group":
        a_PG = a_PG / (nanstd(r_PG, dim=1).unsqueeze(1) + 1e-4)
    return a_PG.flatten()


def gae(r_n, V_nT, mask_nT, lam: float):
    """Return A_t = sum_k lam^k delta_(t+k) on right-padded rows, with zero advantage on padding.
    Use successive value differences for delta and r - V_last for the final token. At lam = 1 this gives r - V_t."""
    m = mask_nT.float()
    rows, last = torch.arange(len(r_n)), (m.sum(1) - 1).clamp(min=0).long()
    delta = (torch.cat([V_nT[:, 1:], V_nT[:, -1:]], 1) - V_nT) * m
    delta[rows, last] = r_n - V_nT[rows, last]
    if lam == 1.0:
        return torch.flip(torch.cumsum(torch.flip(delta, [1]), 1), [1]) * m
    A, run = torch.zeros_like(delta), torch.zeros_like(r_n)
    for t in range(delta.shape[1] - 1, -1, -1):
        run = delta[:, t] + lam * run
        A[:, t] = run
    return A * m


def leader_labels(sim, tau: float):
    """Assign each item to the first leader with similarity at least tau. Each unassigned item becomes a leader in
    turn."""
    lab = torch.full((len(sim),), -1, dtype=torch.long, device=sim.device)
    for i in range(len(sim)):
        if lab[i] < 0:
            lab[(lab < 0) & (sim[i] >= tau)] = i
            lab[i] = i
    return lab


def step_advantage(z_GSD, ok_GS, r_G, tau: float):
    """Visit valid states in row order. A leader claims each unassigned state whose dot product with it is at least tau.
    Supply unit-length vectors for a cosine threshold. Subtract the cluster's mean reward at each valid step, using
    zero for clusters from only one try. Return the step advantages and counts of all clusters and shared clusters."""
    items = ok_GS.nonzero()
    A_S = torch.zeros(ok_GS.shape, device=r_G.device)
    if len(items) == 0:
        return A_S, 0, 0
    zz = z_GSD[items[:, 0], items[:, 1]].float()
    lab, r_items = leader_labels(zz @ zz.T, tau), r_G[items[:, 0]]
    n_shared = 0
    for c in lab.unique():
        m = lab == c
        if items[m, 0].unique().numel() > 1:
            n_shared += 1
            A_S[items[m, 0], items[m, 1]] = r_items[m] - r_items[m].mean()
    return A_S, len(lab.unique()), n_shared


def all_reduce_mean_(params):
    """Average gradients in place across processes so each process updates the same head."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        for p in params:
            if p.grad is not None:
                torch.distributed.all_reduce(p.grad)
                p.grad /= torch.distributed.get_world_size()


class AdvantageEstimator(nn.Module):
    """For a state-based estimator, observe receives detached final normalized states, token masks and IDs for each
    scoring sub-batch. The trainer concatenates each returned field in row order before calling forward.
    Return shape (n,) for a try advantage or (n, T) for token advantages. Report local estimator work in flops
    and scalar diagnostics in metrics."""

    needs_states = False

    def __init__(self):
        super().__init__()
        self.flops, self.metrics, self.gather = 0.0, {}, lambda x: x

    def observe(self, h_bTD, mask_bT, ids_bT) -> dict:
        return {}

    def forward(self, rewards_N, G: int, local: slice, obs: dict) -> torch.Tensor:
        raise NotImplementedError

    def extra_state(self) -> dict:
        """Return the estimator state needed to resume training, including any fitted head and optimizer."""
        return {}

    def load_extra_state(self, state: dict):
        pass


class ZeroAdvantage(AdvantageEstimator):
    def forward(self, rewards_N, G, local, obs):
        return torch.zeros_like(rewards_N[local])


def mlp(d_in, d_hid, d_out):
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(0.1), nn.Linear(d_hid, d_out))


class ClusterReadout(nn.Module):
    """Estimate success at the nearest center as (weighted successes + prior) / (total weight + 1).
    The added observation has the prior success rate. The forward pass returns log odds."""

    def __init__(self, Z: int, C: int):
        super().__init__()
        for name, shape in (("centers", (C, Z)), ("num", (C,)), ("den", (C,)), ("prior", ())):
            self.register_buffer(name, torch.zeros(shape))
        self.register_buffer("rescaled", torch.zeros((), dtype=torch.bool))

    def assign(self, z):
        return (
            torch.cdist(z.reshape(-1, z.shape[-1]).float(), self.centers)
            .argmin(1)
            .view(z.shape[:-1])
        )

    def value(self, z):
        return ((self.num + self.prior) / (self.den + 1))[self.assign(z)]

    def forward(self, z):
        return torch.logit(self.value(z), eps=1e-6)[..., None]


class ValueHead(nn.Module):
    """Map a standardized hidden state to a value logit. The optional projection has unit norm."""

    def __init__(self, D: int, proj: dict | None, hidden: int, clusters: int = 0):
        super().__init__()
        self.register_buffer("mu", torch.zeros(D))
        self.register_buffer("sd", torch.ones(D))
        self.proj = mlp(D, proj["hidden"], proj["dim"]) if proj else None
        d = proj["dim"] if proj else D
        self.readout = (
            ClusterReadout(d, clusters) if clusters
            else nn.Linear(d, 1) if hidden == 0
            else mlp(d, hidden, 1)
        )

    def flops_per_item(self) -> float:
        """Count two operations per parameter and three per center coordinate for distance calculations."""
        f = 2.0 * sum(p.numel() for p in self.parameters())
        return f + 3.0 * self.readout.centers.numel() if isinstance(self.readout, ClusterReadout) else f

    def features(self, h):
        x = (h.float() - self.mu) / self.sd
        return F.normalize(self.proj(x), dim=-1) if self.proj is not None else x

    def forward(self, h):
        return self.readout(self.features(h))[..., 0]

    @classmethod
    def load(cls, path):
        """Load D, proj, hidden and state_dict, with clusters defaulting to zero. A nonempty proj must contain
        hidden and dim. The weights must match the specified architecture.
        """
        spec = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(spec["D"], spec["proj"], spec["hidden"], spec.get("clusters", 0))
        head.load_state_dict(spec["state_dict"])
        return head


class HiddenValue(AdvantageEstimator):
    """Compute per-token advantages from hidden-state values before fitting the head to this batch's outcomes.
    Use the value advantage alone or add omega times that advantage to the group-relative advantage.
    Each scored, nonempty try supplies K prefix states with the same target, its reward clipped to [0, 1].
    Minimize binary cross-entropy on these states. Missing rewards give zero advantage and supply no fit targets.
    With train="readout" only the readout learns, "all" fits the entire head, and "none" freezes it.
    Without an initial head, use the first scoring sub-batch across processes to standardize the features."""

    needs_states = True

    def __init__(
        self, init=None, kind="mlp", hidden=512, train="all", lam=1.0,
        combine="replace", omega=1.0, scale="group",
        lr=1.0e-3, steps=4, tokens=64, seed=0
    ):
        super().__init__()
        self.head = ValueHead.load(init) if init else None
        self.kind, self.hidden, self.train_mode, self.lam = kind, hidden, train, lam
        self.combine, self.omega, self.scale, self.lr, self.steps, self.K = combine, omega, scale, lr, steps, tokens
        self.gen = torch.Generator().manual_seed(seed)
        self.opt, self._pending_opt = None, None  # Restore optimizer state after the head exists.

    def _params(self):
        if self.train_mode == "readout":
            return list(self.head.readout.parameters())
        return list(self.head.parameters()) if self.train_mode == "all" else []

    def _setup(self, h_bTD, mask_bT):
        if self.head is None:  # Pool the first scoring batch across processes.
            x = h_bTD[mask_bT.bool()].float()
            stats = torch.cat([x.sum(0), (x * x).sum(0), x.new_tensor([len(x)])])
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                torch.distributed.all_reduce(stats)
            D = h_bTD.shape[-1]
            n = stats[-1].clamp(min=2)
            mu = stats[:D] / n
            var = (stats[D:2 * D] - n * mu * mu) / (n - 1)
            self.head = ValueHead(D, None, self.hidden if self.kind == "mlp" else 0)
            self.head.mu.copy_(mu.cpu())
            self.head.sd.copy_(var.clamp(min=0).sqrt().cpu() + 1e-4)
        self.head.to(h_bTD.device)
        if self.opt is None and self._params():
            self.opt = torch.optim.AdamW(self._params(), lr=self.lr, weight_decay=1e-2)
            if self._pending_opt:
                self.opt.load_state_dict(self._pending_opt)

    @torch.no_grad()
    def observe(self, h_bTD, mask_bT, ids_bT):
        self._setup(h_bTD, mask_bT)
        self.head.eval()
        V_bT = torch.sigmoid(self.head(h_bTD))
        self.flops += self.head.flops_per_item() * float(mask_bT.sum())
        # Sample uniformly with replacement from real tokens in each try.
        u = torch.rand(mask_bT.shape[0], self.K, generator=self.gen).to(h_bTD.device)
        n_tok = mask_bT.sum(1, keepdim=True)
        idx = (u * n_tok).long().clamp(max=mask_bT.shape[1] - 1)
        h_fit = torch.gather(h_bTD, 1, idx[..., None].expand(-1, -1, h_bTD.shape[-1]))
        return {"V": V_bT.float(), "mask": mask_bT, "h_fit": h_fit, "fit_ok": (n_tok > 0).expand(-1, self.K)}

    def forward(self, rewards_N, G, local, obs):
        r_n = rewards_N[local]
        ok_n = ~torch.isnan(r_n)
        r_n = torch.nan_to_num(r_n, nan=0.0)
        V, mask = obs["V"], obs["mask"]
        A = gae(r_n, V, mask, self.lam)
        if self.combine == "add":
            A = torch.nan_to_num(group_relative(rewards_N, G, self.scale), nan=0.0)[local, None] + self.omega * A
        A = A * ok_n[:, None]
        self.metrics = {
            "V0_mean": float(V[:, 0].mean()),
            "abs_adv_mean": float((A.abs() * mask).sum() / mask.sum().clamp(min=1))
        }
        n_real = mask.sum(1).long()
        last, keep = (n_real - 1).clamp(min=0), ok_n & (n_real > 0)
        at_last = lambda X: (
            float(X[torch.arange(len(X), device=X.device), last][keep].mean())
            if keep.any()
            else float("nan")
        )
        self.metrics.update(adv_mean=float((A * mask).sum() / mask.sum().clamp(min=1)), Vlast_mean=at_last(V),
                            adv_last_mean=at_last(A))
        if self.training:
            self._update(obs["h_fit"], obs["fit_ok"] & ok_n[:, None], r_n.clamp(0, 1))
        return A

    def _update(self, h_nKD, ok_nK, y_n):
        """Fit sampled states to their try's reward and average gradients across processes."""
        if self.opt is None:
            return
        x, y = h_nKD[ok_nK], y_n[:, None].expand_as(ok_nK)[ok_nK]
        self.head.eval()  # Keep dropout off in a fixed projection.
        (self.head.readout if self.train_mode == "readout" else self.head).train()
        for _ in range(self.steps):
            self.opt.zero_grad()
            loss = (
                F.binary_cross_entropy_with_logits(self.head(x), y)
                if len(x)
                else sum(p.sum() for p in self._params()) * 0
            )
            loss.backward()
            all_reduce_mean_(self._params())
            self.opt.step()
        self.head.eval()
        n_fit = sum(p.numel() for p in self._params())
        self.flops += (self.head.flops_per_item() + 4.0 * n_fit) * len(x) * self.steps
        self.metrics.update(fit_loss=float(loss.detach()), fit_params=n_fit)

    def extra_state(self):
        return {"head": None if self.head is None else self.head.state_dict(),
                "head_shape": None if self.head is None else (self.head.mu.shape[0], self.kind, self.hidden),
                "opt": None if self.opt is None else self.opt.state_dict(), "gen": self.gen.get_state()}

    def load_extra_state(self, state):
        if state.get("head") is not None:
            if self.head is None:
                D, kind, hidden = state["head_shape"]
                self.head = ValueHead(D, None, hidden if kind == "mlp" else 0)
            self.head.load_state_dict(state["head"])
        self._pending_opt = state.get("opt")
        self.gen.set_state(state["gen"])


def corr(x, y):
    """Return the Pearson correlation, or NaN for fewer than three observations or a constant input."""
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([x.float(), y.float()]))[0, 1])


def all_reduce_sum_(*tensors):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        for t in tensors:
            torch.distributed.all_reduce(t)


class HiddenKMeans(HiddenValue):
    """Estimate value from decaying success counts at fixed cluster centers.
    Split unit weight over each eligible try's sampled states.
    Pool weights across processes. Scale the initial counts to the first nonempty batch weight divided by (1 - decay),
    then decay and add counts.

    eff_clusters is exp(-sum p log p), where p is each hit cluster's share of the batch weight. cal_err is the mean
    absolute gap between the pre-update value and the batch success rate, weighted by that batch's cluster counts.
    value_drift weights the absolute change from the initial cluster values by the updated counts. v_outcome_corr
    correlates the try's mean token value with reward. Compute the local within-prompt correlation only when the
    whole process slice aligns with group boundaries. Centre both values within groups that have every reward."""

    def __init__(self, init, decay=0.95, lam=1.0, combine="replace", omega=1.0, scale="group", tokens=64, seed=0):
        super().__init__(
            init=init, train="none", lam=lam, combine=combine, omega=omega,
            scale=scale, tokens=tokens, seed=seed
        )
        self.decay = decay
        ro = self.head.readout
        self.v0_C = ((ro.num + ro.prior) / (ro.den + 1)).clone()  # Reference values for measuring drift.

    def forward(self, rewards_N, G, local, obs):
        A = super().forward(rewards_N, G, local, obs)
        r, mask = rewards_N[local], obs["mask"].float()
        ok = ~torch.isnan(r)
        V_row = (obs["V"] * mask).sum(1) / mask.sum(1).clamp(min=1)
        within = float("nan")
        if local.start % G == 0 and len(r) % G == 0:
            full = ok.view(-1, G).all(1)
            V_g, r_g = V_row.view(-1, G)[full], r.view(-1, G)[full]
            within = corr((V_g - V_g.mean(1, keepdim=True)).flatten(), (r_g - r_g.mean(1, keepdim=True)).flatten())
        real = mask.bool() & ok[:, None]
        self.metrics.update(v_outcome_corr=corr(V_row[ok], r[ok]), v_outcome_corr_within=within,
                            adv_std=float(A[real].std()) if real.sum() > 1 else float("nan"))
        return A

    @torch.no_grad()
    def _update(self, h_nKD, ok_nK, y_n):
        ro = self.head.eval().readout  # Disable dropout so cluster assignments use a fixed projection.
        z = self.head.features(h_nKD[ok_nK])
        w = (
            ok_nK.sum(1, keepdim=True)
            .clamp(min=1).float().reciprocal()
            .expand_as(ok_nK)[ok_nK]
        )
        a, y = ro.assign(z), y_n[:, None].expand_as(ok_nK)[ok_nK]
        d_num, d_den = (
            torch.zeros_like(ro.num).index_add_(0, a, y * w),
            torch.zeros_like(ro.den).index_add_(0, a, w)
        )
        all_reduce_sum_(d_num, d_den)

        hit, V_C = d_den > 0, (ro.num + ro.prior) / (ro.den + 1)
        cal_err = (
            float((V_C - d_num / d_den.clamp(min=1e-12)).abs()[hit] @ d_den[hit] / d_den.sum())
            if hit.any()
            else float("nan")
        )
        share = d_den[hit] / d_den.sum()

        if not ro.rescaled and d_den.sum() > 0:
            k = d_den.sum() / (1 - self.decay) / ro.den.sum()
            ro.num.mul_(k), ro.den.mul_(k), ro.rescaled.fill_(True)
        ro.num.mul_(self.decay).add_(d_num), ro.den.mul_(self.decay).add_(d_den)
        self.flops += self.head.flops_per_item() * len(z)

        V_C = (ro.num + ro.prior) / (ro.den + 1)
        drift = float((V_C - self.v0_C.to(V_C.device)).abs() @ ro.den / ro.den.sum())
        self.metrics.update(
            clusters_hit=int(hit.sum()), batch_rollouts=float(d_den.sum()),
            cal_err=cal_err, value_drift=drift,
            eff_clusters=(
                float(torch.exp(-(share * share.log()).sum()))
                if hit.any()
                else float("nan")
            )
        )


class HiddenCluster(AdvantageEstimator):
    """Add omega times the step advantage to each token's group-relative advantage. Cluster step starts within a prompt
    using the first token and any token following a token that contains a blank line. Keep at most S starts spaced
    across this list. Assign each token to its most recent retained start. A leader takes the remaining starts
    whose cosine with it reaches tau, in try and token order. Each member step contributes its try's reward
    to the cluster mean, so a try with several member steps contributes several times."""

    needs_states = True

    def __init__(self, model_path, tau=0.9, omega=1.0, steps=64, scale="group"):
        super().__init__()
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_path)
        vocab = torch.zeros(max(len(tok), max(tok.get_vocab().values()) + 1), dtype=torch.bool)
        for t, i in tok.get_vocab().items():
            vocab[i] = "\n\n" in tok.convert_tokens_to_string([t])
        self.register_buffer("blank", vocab, persistent=False)
        self.tau, self.omega, self.S, self.scale = tau, omega, steps, scale

    @torch.no_grad()
    def observe(self, h_bTD, mask_bT, ids_bT):
        b, T = mask_bT.shape
        brk = torch.zeros_like(mask_bT, dtype=torch.bool)
        brk[:, 0] = True
        brk[:, 1:] = self.blank.to(ids_bT.device)[ids_bT[:, :-1].clamp(0, len(self.blank) - 1)]
        brk &= mask_bT.bool()
        start_bS = torch.zeros(b, self.S, dtype=torch.long, device=h_bTD.device)
        ok_bS = torch.zeros(b, self.S, dtype=torch.bool, device=h_bTD.device)
        step_bT = torch.zeros(b, T, dtype=torch.long, device=h_bTD.device)
        for i in range(b):
            s = brk[i].nonzero()[:, 0]
            if len(s) == 0:
                continue
            s = s[
                torch.linspace(0, len(s) - 1, min(len(s), self.S), device=s.device)
                .round().long().unique()
            ]
            start_bS[i, :len(s)], ok_bS[i, :len(s)] = s, True
            step_bT[i] = (torch.searchsorted(s, torch.arange(T, device=s.device), right=True) - 1).clamp(min=0)
        z = F.normalize(torch.gather(h_bTD, 1, start_bS[..., None].expand(-1, -1, h_bTD.shape[-1])).float(), dim=-1)
        return {"z": z.to(torch.bfloat16), "ok": ok_bS, "step": step_bT, "mask": mask_bT}

    def forward(self, rewards_N, G, local, obs):
        z_NSD, ok_NS = self.gather(obs["z"]), self.gather(obs["ok"])  # A prompt group can span processes.
        ok_NS = ok_NS & ~torch.isnan(rewards_N)[:, None]
        r_N = torch.nan_to_num(rewards_N, nan=0.0)
        A_S_NS = torch.zeros(ok_NS.shape, device=r_N.device)
        n_clusters, n_shared = 0, 0
        for g in range(len(r_N) // G):
            rows = slice(g * G, (g + 1) * G)
            A_S_NS[rows], n_c, n_s = step_advantage(z_NSD[rows], ok_NS[rows], r_N[rows], self.tau)
            n_clusters, n_shared = n_clusters + n_c, n_shared + n_s
        A_S = torch.gather(A_S_NS[local], 1, obs["step"])
        A_E = torch.nan_to_num(group_relative(rewards_N, G, self.scale), nan=0.0)[local]
        A = (A_E[:, None] + self.omega * A_S) * obs["mask"] * (~torch.isnan(rewards_N[local]))[:, None]
        self.metrics = {"clusters_per_group": n_clusters / max(len(r_N) // G, 1),
                        "shared_cluster_frac": n_shared / max(n_clusters, 1)}
        return A


class StepCredit(AdvantageEstimator):
    """Spread each value change evenly over its span, the tokens between scored positions.
    For a span [b,e), each token receives q = (value[e] - value[b]) / (e - b). Other tokens start at q = 0.
    On active tokens the correction is L * (q - mean_active(q)), where L counts all loss tokens in the try.
    A window restricts active tokens to the specified width before the first box and requires a box.
    Clip by shrinking all corrections in the try together, then multiply by weight / (group reward std + 1e-4).
    A constant-reward group gets zero correction. Adding the correction preserves the try's mean advantage."""
    needs_rollouts = True

    def __init__(self, weight, window=None, clip=None):
        super().__init__()
        self.weight, self.window, self.clip = weight, window, clip

    def _coefficients(self, plain_n, std_n, mask_nT, boxes, values, spans):
        if self.weight == 0:
            plain_nT = plain_n[:, None] * mask_nT
            return plain_nT, torch.zeros_like(plain_nT), torch.zeros_like(mask_nT, dtype=torch.bool)

        q_nT = torch.zeros_like(mask_nT, dtype=plain_n.dtype)
        support_nT = torch.zeros_like(mask_nT, dtype=torch.bool)
        active_nT = mask_nT.bool().clone()
        for i, ((start, _, arg), row, neighbors) in enumerate(zip(boxes, values, spans, strict=True)):
            if self.window is not None:
                active_nT[i, :max(0, start - self.window)] = False
                active_nT[i, start if arg is not None else 0:] = False
            for begin, end in neighbors:
                if begin in row and end in row:
                    q_nT[i, begin:end] = (row[end] - row[begin]) / (end - begin)
                    support_nT[i, begin:end] = True

        L_n1 = mask_nT.sum(1, keepdim=True)
        mean_n1 = (q_nT * active_nT).sum(1, keepdim=True) / active_nT.sum(1, keepdim=True).clamp(min=1)
        delta_nT = L_n1 * (q_nT - mean_n1) * active_nT
        if self.clip is not None:
            peak_n1 = delta_nT.abs().amax(1, keepdim=True)
            delta_nT *= self.clip / peak_n1.clamp(min=max(self.clip, 1e-30))
        delta_nT *= (self.weight * (std_n != 0) / (std_n + 1e-4))[:, None]
        return plain_n[:, None] * mask_nT + delta_nT, delta_nT, support_nT & active_nT


class ConservedStep(StepCredit):
    """Estimate prefix values with a reader, a trained adapter and readout that forecast answer categories.
    Compute credit from the change in value between adjacent scored positions on a fixed token grid."""
    def __init__(self, checkpoint, readout, weight, window=None, clip=None):
        super().__init__(weight, window, clip)
        self.checkpoint, self.readout = checkpoint, readout
        self.reader = None

    def coefficients(self, plain_n, std_n, mask_nT, boxes, values):
        from credit.estimator import STEP

        spans = (((end - STEP, end) for end in row) for row in values)
        return self._coefficients(plain_n, std_n, mask_nT, boxes, values, spans)

    def _read(self, obs, rewards_N, G, local):
        from accelerate.utils import gather_object
        from credit import kernels
        from credit.reader import GridReader, unmatched_grades

        n = local.stop - local.start
        if obs["smoke"]:
            assert obs["world"] == 2 and G == 8 and n % G, "reader smoke needs two ranks splitting an eight-try group"
        rows = []
        for i, (start, _, arg) in enumerate(obs["boxes"]):
            prompt = obs["prompt_ids"][i][obs["prompt_mask"][i].bool()].tolist()
            prefix = obs["completion_ids"][i, :start].tolist()
            row = (prompt, prefix, arg, float(rewards_N[local][i]))
            rows.append((local.start + i, row))
        indexed = gather_object(rows)
        identities, rows = zip(*indexed)
        if obs["smoke"]:
            assert list(identities) == list(range(len(rows))), "rollout gather changed row identities"
        groups = {i: rows[i:i + G] for i in range(0, len(rows), G)}
        for group in groups.values():
            assert all(r[0] == group[0][0] for r in group), "TRL generation group spans distinct prompts"
        priors = unmatched_grades(groups)
        rank = obs["rank"]
        device = rewards_N.device
        if self.reader is None:
            self.reader = GridReader(self.checkpoint, self.readout, device, obs["flop_model"])
        self.reader.flops = 0.
        shards, errors = [], []
        for g, (i, group) in enumerate(groups.items()):
            if g % obs["world"] != rank:
                continue
            values, differences = self.reader.values(group, priors[i], smoke=obs["smoke"] and not errors)
            errors.extend(differences)
            shards.extend(zip(identities[i:i + G], values))

        kernels.verify(forward_only=True)  # Only the reader's forward kernels run here.
        if shards and not any(tuner.cache for tuner in kernels._tuners()):
            raise RuntimeError("no pinned FLA kernel executed on this reader rank")
        if obs["smoke"]:
            measured = gather_object(errors)
            if not measured or not all(error <= 0.01 for error in measured):
                raise ValueError(f"offline/online smoke requires common values within 0.01: {measured}")
        self.flops = self.reader.flops
        result = sorted(gather_object(shards))
        returned = result[local]
        if obs["smoke"]:
            assert [i for i, _ in returned] == list(range(local.start, local.stop)), "reader returned other rows"
            split_start = n // G * G
            split_rows = list(range(split_start, split_start + G))
            observed = [i for i, _ in returned if i in split_rows]
            print(f"[smoke rank {rank}] split_group_rows={split_rows} returned_rows={observed}", flush=True)
        return [values for _, values in returned]

    def forward(self, rewards_N, G, local, obs):
        import time
        from accelerate.utils import pad_across_processes

        mask_nT, plain_n = obs["completion_mask"], obs["plain"]
        device = plain_n.device
        smoke = obs["smoke"]
        if smoke:
            assert self.weight != 0, "reader smoke requires a nonzero correction weight"
            torch.cuda.reset_peak_memory_stats(device)
            initial_memory = torch.cuda.memory_allocated(device)
        start = time.perf_counter()
        rows = self._read(obs, rewards_N, G, local) if self.weight else [{} for _ in plain_n]
        seconds = time.perf_counter() - start if self.weight else 0.
        std_n = nanstd(rewards_N.view(-1, G), dim=1).repeat_interleave(G)[local]
        adv_nT, delta_nT, support_nT = self.coefficients(plain_n, std_n, mask_nT, obs["boxes"], rows)

        abs_K = delta_nT[mask_nT.bool()].abs()
        all_K = self.gather(pad_across_processes(abs_K, dim=0, pad_index=-1))
        all_K = all_K[all_K >= 0]
        quantiles = all_K.quantile(all_K.new_tensor([.5, .9, .99, 1.])).tolist()
        self.metrics = dict(zip(("correction_p50", "correction_p90", "correction_p99", "correction_max"), quantiles))
        plain_nT = plain_n[:, None] * mask_nT
        sums = torch.stack([support_nT.sum(), mask_nT.sum(), adv_nT.square().sum(), plain_nT.square().sum()])
        supported, tokens, second, base = self.gather(sums[None]).sum(0).tolist()
        timing = plain_n.new_tensor([seconds, self.flops], dtype=torch.float64)
        costs = self.gather(timing[None])
        coverage = supported / max(1, tokens) if self.weight else float("nan")
        self.metrics.update(supported_share=coverage, second_moment_ratio=second/base if base else float("nan"),
                            reader_seconds=float(costs[:, 0].max()), reader_flops=float(costs[:, 1].sum()))
        if smoke:
            assert supported > 0 and quantiles[-1] > 0, "reader smoke needs a supported nonzero correction"
            zero = ConservedStep(self.checkpoint, self.readout, weight=0)
            zero_nT, _, _ = zero.coefficients(plain_n, std_n, mask_nT, obs["boxes"], rows)
            zero_equal = torch.equal(zero_nT, plain_nT) and torch.equal(plain_n, group_relative(rewards_N, G)[local])
            means_n = adv_nT.sum(1) / mask_nT.sum(1).clamp(min=1)
            torch.testing.assert_close(means_n, plain_n, atol=1e-5, rtol=1e-5)
            assert zero_equal, "TRL and weight-zero GRPO coefficients differ"
            peak = torch.cuda.max_memory_allocated(device) - initial_memory
            print(f"[smoke rank {obs['rank']}] mean_error={(means_n-plain_n).abs().max():.3g} "
                  f"weight_zero_equal={zero_equal} reader_extra_peak_GiB={peak/2**30:.2f} {self.metrics}", flush=True)
        return adv_nT


class SampledStep(StepCredit):
    """Estimate credit from two sets of continuations per prefix. Equal-reward groups get zero correction
    but can still contribute to the fixed-prefix diagnostic."""
    samples_policy = True

    def __init__(self, rule, weight, n, grid, branch_seed, sample_flat_groups,
                 boundary_rule="fixed", target=1024, window=256, diagnostic_updates=None, max_steps=None):
        from omegaconf import ListConfig
        from shape_rl.stretch_boundaries import validate_rule

        super().__init__(weight)
        if rule not in ("td", "conserved") or n < 2 or n % 2 or grid <= 0:
            raise ValueError("sampled credit needs td or conserved, an even draw count >= 2, and a positive grid")
        self.rule, self.n, self.grid, self.branch_seed = rule, n, grid, branch_seed
        validate_rule(boundary_rule, target, window)
        self.boundary_rule, self.target, self.boundary_window = boundary_rule, target, window
        self.sample_flat_groups = sample_flat_groups
        if diagnostic_updates is not None:
            message = ("objective.estimator.diagnostic_updates must be null or a list of distinct integers "
                       f"in 1..max_steps (max_steps={max_steps})")
            if not isinstance(diagnostic_updates, (list, ListConfig)):
                raise ValueError(message)
            if any(type(step) is not int or max_steps is None or not 1 <= step <= max_steps
                   for step in diagnostic_updates):
                raise ValueError(message)
            if len(set(diagnostic_updates)) != len(diagnostic_updates):
                raise ValueError(message)
        self.diagnostic_updates = diagnostic_updates

    def forward(self, rewards_N, G, local, obs):
        import time
        from accelerate.utils import gather_object
        from shape_rl.branches import credit_positions, sample_values, save_calibration
        from shape_rl.sampled_credit import calibration_metrics, sampled_metrics, split_half, td_coefficients

        plain_n, mask_nT, boxes = obs["plain"], obs["completion_mask"], obs["boxes"]
        grouped = rewards_N.view(-1, G)
        std_n = nanstd(grouped, dim=1).repeat_interleave(G)[local]
        draw_n = (std_n != 0) | self.sample_flat_groups
        halves = ([{} for _ in boxes], [{} for _ in boxes])
        diagnostic = self.weight != 0 and self.training and (
            self.diagnostic_updates is None or obs["step"] + 1 in self.diagnostic_updates)
        counts, self.flops = (0, 0, 0, 0, 0, 0, 0, 0.), 0.
        start = time.perf_counter()
        positions, open_displays = credit_positions(
            obs, self.boundary_rule, self.grid, self.target, self.boundary_window
        )
        if self.weight:
            device = plain_n.device
            with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
                halves, records, counts, self.flops = sample_values(
                    obs, local.start, draw_n.tolist(), positions, self.n, self.branch_seed,
                    diagnostic, rewards_N[local].tolist() if diagnostic else (),
                )
        seconds = time.perf_counter() - start if self.weight else 0.
        values = [{t: (v + b[t]) / 2 for t, v in a.items()} for a, b in zip(*halves)]
        args = (plain_n, std_n, mask_nT, boxes, values)
        if self.rule == "td":
            means_n = grouped.mean(1).repeat_interleave(G)[local]
            adv_nT, _, support_nT = td_coefficients(*args, rewards_N[local], means_n, self.weight)
        else:
            adv_nT, _, support_nT = self._coefficients(*args, map(pairwise, positions))

        self.metrics = sampled_metrics(adv_nT, plain_n, mask_nT, support_nT, boxes, obs["try_weights"], self.gather)
        drawn = "all_groups" if self.sample_flat_groups else "nonflat_groups"
        agreement = split_half(halves, boxes, draw_n, self.gather)
        self.metrics.update({f"split_half/{drawn}/{k}": v for k, v in agreement.items()})
        if diagnostic:
            save_calibration(records, obs["output_dir"], obs["step"] + 1, obs["rank"])
            residual = calibration_metrics(gather_object(records))
            self.metrics.update({f"own_residual/fixed_512/{k}": v for k, v in residual.items()})

        grid_counts = [len(ends) for ends in positions]
        nonflat = sum(count for count, std in zip(grid_counts, std_n.tolist()) if std != 0)
        local_costs = [open_displays, sum(grid_counts), nonflat, *counts, seconds]
        costs = self.gather(plain_n.new_tensor([local_costs], dtype=torch.float64))
        names = ("open_display_tries", "grid_points", "nonflat_grid_points", "sampled_grid_points", "diagnostic_points",
                 "diagnostic_extra_points", "sampled_points", "branch_draws", "branch_tokens",
                 "branch_prefix_tokens", "branch_decode_seconds", "branch_seconds")
        for rank, row in enumerate(costs.tolist()):
            self.metrics.update({f"rank_{rank}/{name}": value for name, value in zip(names, row)})

        totals = torch.cat((
            costs[:, :-2].sum(0),
            costs[:, -2:].amax(0)
        )).tolist()
        self.metrics.update(zip(names, totals))
        gpu_seconds = len(costs) * self.metrics["branch_decode_seconds"]
        self.metrics["branch_tokens_per_gpu_second"] = (
            self.metrics["branch_tokens"] / gpu_seconds
            if gpu_seconds else 0.
        )
        return adv_nT
