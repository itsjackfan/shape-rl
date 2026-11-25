"""Advantage estimators: one subclass per ablation; each replaces TRL's group-relative advantage.

Shapes: N = completions in the global batch (all processes, prompt-major: rows g*G .. g*G+G-1 are prompt g's group),
n = this process's rows (`local`, a slice of N), G = generations per prompt, T = completion width, D = hidden size,
K = states kept per row for the online head fit, S = step states kept per row (HiddenCluster), Z = projection dim,
C = k-means clusters (HiddenKMeans).
State contract (as encode.py): completion token t sits at column P + t of prompt + completion (P = padded prompt width), so
h_nTD[:, t] = post-norm last-layer state at column P + t - 1 = h(s_t), the input of V(s_t) (the state that predicts r_t).
rewards_N: weighted reward sum, NaN for an unscorable row (TRL's rule); such rows get advantage 0 and are not fit targets.
"""
import torch
import torch.nn.functional as F
from torch import nn
from trl.trainer.utils import nanstd


def group_relative(rewards_N, G: int, scale: str = "group"):
    """TRL's built-in advantage (sum_then_normalize): r - group mean, divided by (group std + 1e-4) if scale == "group"."""
    r_PG = rewards_N.view(-1, G)
    a_PG = r_PG - r_PG.nanmean(1, keepdim=True)
    if scale == "group":
        a_PG = a_PG / (nanstd(r_PG, dim=1).unsqueeze(1) + 1e-4)
    return a_PG.flatten()


def gae(r_n, V_nT, mask_nT, lam: float):
    """Per-token advantage with gamma = 1: A_t = sum_k lam^k delta_{t+k}, delta_t = V_{t+1} - V_t on real tokens and
    delta_last = r - V_last at the row's last real token (masks are right-padded). lam = 1 gives A_t = r - V_t. Padding -> 0."""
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
    """Greedy leader clustering: in item order, an unlabelled item becomes a leader and takes every unlabelled item with
    similarity >= tau to it (itself included). -> label = the leader's index, for every item."""
    lab = torch.full((len(sim),), -1, dtype=torch.long, device=sim.device)
    for i in range(len(sim)):
        if lab[i] < 0:
            lab[(lab < 0) & (sim[i] >= tau)] = i
            lab[i] = i
    return lab


def step_advantage(z_GSD, ok_GS, r_G, tau: float):
    """Step advantages of one prompt group: cluster the valid step states (cosine >= tau to the leader), then
    A_S = r - mean r over the cluster's members, or 0 for a cluster whose members all come from one trajectory.
    -> (A_S_GS, number of clusters, number of clusters shared by >= 2 trajectories)."""
    items = ok_GS.nonzero()  # (row in group, step)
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
    """Average gradients over processes so that every process keeps the same head."""
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        for p in params:
            if p.grad is not None:
                torch.distributed.all_reduce(p.grad)
                p.grad /= torch.distributed.get_world_size()


class AdvantageEstimator(nn.Module):
    """Base class. If needs_states, the trainer calls observe(h_bTD, mask_bT, ids_bT) on every sub-batch of the scoring
    forward (no grad, rows in order) and passes the row-concatenated results as `obs`. forward returns the advantages of
    this process's rows: (n,) or (n, T). `flops` counts the estimator's own FLOPs on this process; `metrics` are logged
    under policy/estimator/*."""

    needs_states = False

    def __init__(self):
        super().__init__()
        self.flops, self.metrics, self.gather = 0.0, {}, lambda x: x

    def observe(self, h_bTD, mask_bT, ids_bT) -> dict:
        return {}

    def forward(self, rewards_N, G: int, local: slice, obs: dict) -> torch.Tensor:
        raise NotImplementedError

    def extra_state(self) -> dict:
        """State that a requeued job must restore (online heads and their optimizers)."""
        return {}

    def load_extra_state(self, state: dict):
        pass


class ZeroAdvantage(AdvantageEstimator):
    def forward(self, rewards_N, G, local, obs):
        return torch.zeros_like(rewards_N[local])


def mlp(d_in, d_hid, d_out):
    """The ssl.py head body (also used for the contrastive projection)."""
    return nn.Sequential(nn.Linear(d_in, d_hid), nn.GELU(), nn.Dropout(0.1), nn.Linear(d_hid, d_out))


class ClusterReadout(nn.Module):
    """k-means readout (ssl C3): V(z) = (num + prior) / (den + 1) of the nearest center, a cluster's weighted success rate
    with one pseudo-count at the prior. num/den: weighted successes and weights per cluster (buffers, no gradient)."""

    def __init__(self, Z: int, C: int):
        super().__init__()
        for name, shape in (("centers", (C, Z)), ("num", (C,)), ("den", (C,)), ("prior", ())):
            self.register_buffer(name, torch.zeros(shape))
        self.register_buffer("rescaled", torch.zeros((), dtype=torch.bool))  # HiddenKMeans: offline counts rescaled once

    def assign(self, z):
        return torch.cdist(z.reshape(-1, z.shape[-1]).float(), self.centers).argmin(1).view(z.shape[:-1])

    def value(self, z):
        return ((self.num + self.prior) / (self.den + 1))[self.assign(z)]

    def forward(self, z):
        return torch.logit(self.value(z), eps=1e-6)[..., None]


class ValueHead(nn.Module):
    """logit P(success | prefix) from a state: standardize with (mu, sd), optional unit-norm projection z = g(h) (the
    contrastive estimators), then a linear, MLP or k-means (clusters > 0) readout. Same layout as the heads that ssl.py
    saves (head_seed*.pt)."""

    def __init__(self, D: int, proj: dict | None, hidden: int, clusters: int = 0):
        super().__init__()
        self.register_buffer("mu", torch.zeros(D))
        self.register_buffer("sd", torch.ones(D))
        self.proj = mlp(D, proj["hidden"], proj["dim"]) if proj else None
        d = proj["dim"] if proj else D
        self.readout = ClusterReadout(d, clusters) if clusters else nn.Linear(d, 1) if hidden == 0 else mlp(d, hidden, 1)

    def flops_per_item(self) -> float:
        """Forward FLOPs per state: 2 per weight, plus the squared distances to the centers of a k-means readout."""
        f = 2.0 * sum(p.numel() for p in self.parameters())
        return f + 3.0 * self.readout.centers.numel() if isinstance(self.readout, ClusterReadout) else f

    def features(self, h):
        x = (h.float() - self.mu) / self.sd
        return F.normalize(self.proj(x), dim=-1) if self.proj is not None else x

    def forward(self, h):
        return self.readout(self.features(h))[..., 0]

    @classmethod
    def load(cls, path):
        spec = torch.load(path, map_location="cpu", weights_only=True)
        head = cls(spec["D"], spec["proj"], spec["hidden"], spec.get("clusters", 0))
        head.load_state_dict(spec["state_dict"])
        return head


class HiddenValue(AdvantageEstimator):
    """The proposal's method: a value head V(s_t) on the policy's own last-layer states, used as a per-token baseline.
    A_t = sum_k lam^k delta_{t+k}, delta_t = V(s_{t+1}) - V(s_t), delta_{last} = r - V(s_last) (GAE, gamma = 1); lam = 1
    gives A_t = r - V(s_t). combine: "replace" (A = A_value) or "add" (A = group-relative A + omega * A_value).
    Online fit after each batch: weighted BCE of V on the batch's outcome r (clamped to [0, 1]) at K sampled states per
    row; `train` = "readout" (the projection stays fixed), "all" or "none". init: a head file from ssl.py, or null
    (a new head: kind "linear" or "mlp", mu/sd from the first batch)."""

    needs_states = True

    def __init__(self, init=None, kind="mlp", hidden=512, train="all", lam=1.0, combine="replace", omega=1.0, scale="group",
                 lr=1.0e-3, steps=4, tokens=64, seed=0):
        super().__init__()
        self.head = ValueHead.load(init) if init else None
        self.kind, self.hidden, self.train_mode, self.lam = kind, hidden, train, lam
        self.combine, self.omega, self.scale, self.lr, self.steps, self.K = combine, omega, scale, lr, steps, tokens
        self.gen = torch.Generator().manual_seed(seed)
        self.opt, self._pending_opt = None, None  # optimizer state of a requeue, loaded once the head's params exist (_setup)

    def _params(self):
        if self.train_mode == "readout":
            return list(self.head.readout.parameters())
        return list(self.head.parameters()) if self.train_mode == "all" else []

    def _setup(self, h_bTD, mask_bT):
        if self.head is None:  # new head: standardize with the first batch's states, pooled over processes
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
        # K states per row for the online fit, uniform over the row's real tokens (with replacement)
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
        self.metrics = {"V0_mean": float(V[:, 0].mean()), "abs_adv_mean": float((A.abs() * mask).sum() / mask.sum().clamp(min=1))}
        # ssl-diag: the signed token-mean advantage (net push on the batch's own tokens) and the value and advantage at each
        # row's last real token (the stop token of a finished response: A = r - V there)
        n_real = mask.sum(1).long()
        last, keep = (n_real - 1).clamp(min=0), ok_n & (n_real > 0)
        at_last = lambda X: float(X[torch.arange(len(X), device=X.device), last][keep].mean()) if keep.any() else float("nan")
        self.metrics.update(adv_mean=float((A * mask).sum() / mask.sum().clamp(min=1)), Vlast_mean=at_last(V),
                            adv_last_mean=at_last(A))
        if self.training:
            self._update(obs["h_fit"], obs["fit_ok"] & ok_n[:, None], r_n.clamp(0, 1))
        return A

    def _update(self, h_nKD, ok_nK, y_n):
        """Online fit; gradients are averaged over processes (every process keeps the same head)."""
        if self.opt is None:
            return
        x, y = h_nKD[ok_nK], y_n[:, None].expand_as(ok_nK)[ok_nK]
        self.head.eval()  # the trainer sets train mode on the whole estimator; a fixed projection keeps dropout off
        (self.head.readout if self.train_mode == "readout" else self.head).train()
        for _ in range(self.steps):
            self.opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(self.head(x), y) if len(x) else sum(p.sum() for p in self._params()) * 0
            loss.backward()
            all_reduce_mean_(self._params())
            self.opt.step()
        self.head.eval()
        n_fit = sum(p.numel() for p in self._params())
        self.flops += (self.head.flops_per_item() + 4.0 * n_fit) * len(x) * self.steps  # fwd + bwd of the trained part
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
    """Pearson correlation; NaN below 3 items or for a constant input."""
    if len(x) < 3 or x.std() == 0 or y.std() == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([x.float(), y.float()]))[0, 1])


def all_reduce_sum_(*tensors):
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        for t in tensors:
            torch.distributed.all_reduce(t)


class HiddenKMeans(HiddenValue):
    """The proposal's clustering estimator (ssl C3): V(s_t) = success rate of the k-means cluster of z = g(h(s_t)) in the
    contrastive projection; the advantage is HiddenValue's (GAE over V). Online, after each batch, the cluster counts decay
    by `decay` and add the batch's outcomes at K sampled states per row (weight 1/K each, so one rollout adds 1). At the
    first batch the offline counts are rescaled to the steady-state total of the decay (batch rollouts / (1 - decay)):
    the offline values start with the weight of one memory window. The projection and the centers stay fixed.
    Metrics per batch: clusters_hit, eff_clusters (exp entropy of the batch's cluster weights), cal_err (weighted mean
    |V_c - batch success rate of c|, before the update), value_drift (count-weighted mean |V_c - offline V_c|),
    v_outcome_corr (row-mean V vs reward), v_outcome_corr_within (the same within prompt groups), adv_std."""

    def __init__(self, init, decay=0.95, lam=1.0, combine="replace", omega=1.0, scale="group", tokens=64, seed=0):
        super().__init__(init=init, train="none", lam=lam, combine=combine, omega=omega, scale=scale, tokens=tokens, seed=seed)
        self.decay = decay
        ro = self.head.readout
        self.v0_C = ((ro.num + ro.prior) / (ro.den + 1)).clone()  # offline cluster values (a requeue rebuilds them from init)

    def forward(self, rewards_N, G, local, obs):
        A = super().forward(rewards_N, G, local, obs)
        r, mask = rewards_N[local], obs["mask"].float()
        ok = ~torch.isnan(r)
        V_row = (obs["V"] * mask).sum(1) / mask.sum(1).clamp(min=1)
        within = float("nan")
        if local.start % G == 0 and len(r) % G == 0:  # whole groups on this process
            full = ok.view(-1, G).all(1)
            V_g, r_g = V_row.view(-1, G)[full], r.view(-1, G)[full]
            within = corr((V_g - V_g.mean(1, keepdim=True)).flatten(), (r_g - r_g.mean(1, keepdim=True)).flatten())
        real = mask.bool() & ok[:, None]
        self.metrics.update(v_outcome_corr=corr(V_row[ok], r[ok]), v_outcome_corr_within=within,
                            adv_std=float(A[real].std()) if real.sum() > 1 else float("nan"))
        return A

    @torch.no_grad()
    def _update(self, h_nKD, ok_nK, y_n):
        ro = self.head.eval().readout  # the trainer sets train mode; the fixed projection keeps dropout off
        z = self.head.features(h_nKD[ok_nK])
        w = ok_nK.sum(1, keepdim=True).clamp(min=1).float().reciprocal().expand_as(ok_nK)[ok_nK]
        a, y = ro.assign(z), y_n[:, None].expand_as(ok_nK)[ok_nK]
        d_num, d_den = torch.zeros_like(ro.num).index_add_(0, a, y * w), torch.zeros_like(ro.den).index_add_(0, a, w)
        all_reduce_sum_(d_num, d_den)  # every process keeps the same counts
        hit, V_C = d_den > 0, (ro.num + ro.prior) / (ro.den + 1)
        cal_err = float((V_C - d_num / d_den.clamp(min=1e-12)).abs()[hit] @ d_den[hit] / d_den.sum()) if hit.any() else float("nan")
        share = d_den[hit] / d_den.sum()
        if not ro.rescaled and d_den.sum() > 0:
            k = d_den.sum() / (1 - self.decay) / ro.den.sum()
            ro.num.mul_(k), ro.den.mul_(k), ro.rescaled.fill_(True)
        ro.num.mul_(self.decay).add_(d_num), ro.den.mul_(self.decay).add_(d_den)
        self.flops += self.head.flops_per_item() * len(z)
        V_C = (ro.num + ro.prior) / (ro.den + 1)
        drift = float((V_C - self.v0_C.to(V_C.device)).abs() @ ro.den / ro.den.sum())
        self.metrics.update(clusters_hit=int(hit.sum()), batch_rollouts=float(d_den.sum()), cal_err=cal_err, value_drift=drift,
                            eff_clusters=float(torch.exp(-(share * share.log()).sum())) if hit.any() else float("nan"))


class HiddenCluster(AdvantageEstimator):
    """GiGPO-style step groups formed in the policy's hidden-state space (the state grouping of BiPACE; its action-
    conditioned PACE baseline is not implemented). Steps start at t = 0 and after each token that contains a blank line
    ("\\n\\n"); at most S evenly spaced step starts per row are kept, and each token belongs to the last kept start <= t.
    Within each prompt group, step-start states with cosine similarity >= tau form a cluster (greedy leader clustering in
    row-major order). Step advantage A_S = r - mean r over the cluster's members; it is 0 if all members come from one
    trajectory. A_t = group-relative A (episode) + omega * A_S(step of t), as in GiGPO."""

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
            s = s[torch.linspace(0, len(s) - 1, min(len(s), self.S), device=s.device).round().long().unique()]
            start_bS[i, :len(s)], ok_bS[i, :len(s)] = s, True
            step_bT[i] = (torch.searchsorted(s, torch.arange(T, device=s.device), right=True) - 1).clamp(min=0)
        z = F.normalize(torch.gather(h_bTD, 1, start_bS[..., None].expand(-1, -1, h_bTD.shape[-1])).float(), dim=-1)
        return {"z": z.to(torch.bfloat16), "ok": ok_bS, "step": step_bT, "mask": mask_bT}

    def forward(self, rewards_N, G, local, obs):
        z_NSD, ok_NS = self.gather(obs["z"]), self.gather(obs["ok"])  # step states of every process (groups can straddle)
        ok_NS = ok_NS & ~torch.isnan(rewards_N)[:, None]  # an unscorable row joins no cluster (its reward is unknown)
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
