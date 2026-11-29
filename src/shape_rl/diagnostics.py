"""Measure how decoder layers change the residual stream and how optimizer updates change the weights.
A layer's write is its output minus its input at a completion token.

B batch rows, L sequence tokens, D hidden features, n real completion tokens, N sampled tokens, P prompt width."""
import re
from collections import defaultdict

import torch
import torch.nn.functional as F


def layer_group(name: str) -> str:
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        return f"layer{int(m.group(1)):02d}"
    return "embed" if "embed_tokens" in name else "final_norm" if name.endswith("norm.weight") else "other"


def erank(x_ND) -> float:
    """Return the exponential entropy of the normalized singular values after centering the sampled states."""
    s = torch.linalg.svdvals(x_ND - x_ND.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


class LayerStats:
    """Measure each tracked layer on real completion tokens in the first sampled policy scoring call.
    For input x and write w, res_norm and w_norm average their vector lengths across tokens on all processes.
    res_maxabs averages the largest absolute input feature per token. res_cos and w_cos average the cosine
    over distinct token pairs. A value near one means the vectors point in nearly the same direction.
    w_cos_res averages cos(w, x) for the same token. A negative value means the write opposes the input.
    w_varshare = 1 - ||mean(w)||^2 / mean(||w||^2), the fraction of write energy that varies between tokens.
    res_erank measures centered residuals on sampled tokens per process, then averages the positive ranks."""
    SCALARS = ("n", "res_norm", "res_maxabs", "w_norm", "w_sq", "w_cos_res")
    VECTORS = ("x_unit", "w_unit", "w_sum")

    def __init__(self, layers, D, n_tok=32, stride=4, seed=0):
        self.layers, self.D = layers, D
        self.track = sorted(set(range(0, len(layers), stride)) | {len(layers) - 1})
        self.n_tok, self.gen = n_tok, torch.Generator().manual_seed(seed)
        self.reset()

    def reset(self):
        self.sums = defaultdict(float)
        self.vecs = defaultdict(lambda: torch.zeros(self.D, dtype=torch.float64))
        self.samples = defaultdict(list)

    def update(self, i, x_nD, w_nD):
        """Accumulate statistics for the input residual x and layer write w at real completion tokens."""
        x, w = x_nD.float(), w_nD.float()
        n = len(x)
        if n == 0:
            return
        s, v = self.sums, self.vecs
        wn = w.norm(dim=-1)
        s[("n", i)] += n
        s[("res_norm", i)] += float(x.norm(dim=-1).sum())
        s[("res_maxabs", i)] += float(x.abs().amax(-1).sum())
        s[("w_norm", i)] += float(wn.sum())
        s[("w_sq", i)] += float((wn * wn).sum())
        s[("w_cos_res", i)] += float(F.cosine_similarity(w, x, dim=-1).sum())

        v[("x_unit", i)] = v[("x_unit", i)] + F.normalize(x, dim=-1).sum(0).double().cpu()
        v[("w_unit", i)] = v[("w_unit", i)] + F.normalize(w, dim=-1).sum(0).double().cpu()
        v[("w_sum", i)] = v[("w_sum", i)] + w.sum(0).double().cpu()

        self.samples[i].append(
            x[torch.randperm(n, generator=self.gen)[:self.n_tok].to(x.device)].cpu()
        )

    def finalize(self, reduce_sum, device) -> dict:
        """Reduce sums across processes, average the effective ranks measured on each process and clear the
        accumulators."""
        out = {}
        for i in self.track:
            n, rn, rm, wn, wsq, wcr = reduce_sum(torch.tensor([self.sums[(k, i)] for k in self.SCALARS],
                                                              dtype=torch.float64, device=device)).tolist()
            xu, wu, ws = (reduce_sum(self.vecs[(k, i)].to(device)) for k in self.VECTORS)
            er = (
                erank(torch.cat(self.samples[i]).to(device))
                if len(self.samples[i]) and sum(map(len, self.samples[i])) > 1 else 0.0
            )
            er_sum, er_n = reduce_sum(torch.tensor([er, float(er > 0)], dtype=torch.float64, device=device)).tolist()
            if n < 2:
                continue
            # For n unit vectors, the sum of off-diagonal dot products is the squared norm of their sum minus n.
            pair = lambda u: float((u.pow(2).sum() - n) / (n * (n - 1)))
            varshare = 1 - float((ws / n).pow(2).sum()) / (wsq / n) if wsq else float("nan")
            out.update({f"res_norm/{i}": rn / n, f"res_maxabs/{i}": rm / n, f"res_cos/{i}": pair(xu),
                        f"w_norm/{i}": wn / n, f"w_cos_res/{i}": wcr / n,
                        f"w_cos/{i}": pair(wu) if wsq else float("nan"),
                        f"w_varshare/{i}": varshare})
            if er_n:
                out[f"res_erank/{i}"] = er_sum / er_n
        self.reset()
        return out

    def attach(self, attention_mask_BL, P):
        """Return removable hooks for one scoring call. Sub-batches must follow the row order of the attention mask."""
        rows = {i: 0 for i in self.track}

        def hook(i, args, kwargs, out):
            x = args[0] if args else kwargs["hidden_states"]
            y = out[0] if isinstance(out, tuple) else out
            b = x.shape[0]
            m = attention_mask_BL[rows[i]:rows[i] + b, P:].bool()
            self.update(i, x[:, P:][m], (y - x)[:, P:][m])
            rows[i] += b

        return [self.layers[i].register_forward_hook(lambda mod, a, k, o, i=i: hook(i, a, k, o), with_kwargs=True)
                for i in self.track]


class OptimStats:
    """Compare gradients across sampled steps and measure each weight change relative to its post-update norm.
    grad_norm is the gradient norm before the update, before clipping under DeepSpeed and after clipping in the
    standard trainer callback. grad_cos compares this gradient with the previous measured gradient in the same
    parameter group. update_rel = ||W_after - W_before|| / ||W_after||. Sum squares and dot products across
    parameter partitions before forming each norm or cosine. Count replicated parameters once."""
    KINDS = ("grad", "upd", "w", "dot", "last")

    def __init__(self, model, num_processes=1):
        self.params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.num_processes = num_processes
        self.groups = sorted({layer_group(n) for n, _ in self.params})
        self.prev, self.last = {}, {}

    @staticmethod
    def _local(p):
        """Return this process's weight and gradient partitions under ZeRO-3, or full tensors for an unsharded
        parameter."""
        if hasattr(p, "ds_id"):
            from deepspeed.utils import safe_get_local_fp32_param, safe_get_local_grad
            return safe_get_local_fp32_param(p), safe_get_local_grad(p)
        return p.data, p.grad

    @torch.no_grad()
    def before(self):
        self.sq, self.had_last = defaultdict(float), bool(self.last)
        for n, p in self.params:
            w, g = self._local(p)
            grp = layer_group(n)
            copies = 1 if hasattr(p, "ds_id") else self.num_processes
            if g is not None:
                g = g.float()
                self.sq[("grad", grp)] += float(g.pow(2).sum()) / copies
                if self.had_last and n in self.last:
                    last = self.last[n].to(g.device).float()
                    self.sq[("dot", grp)] += float((g * last).sum()) / copies
                    self.sq[("last", grp)] += float(last.pow(2).sum()) / copies
                self.last[n] = g.to("cpu", torch.bfloat16, copy=True)
            # Snapshot the weights before the in-place optimizer update.
            self.prev[n] = w.detach().to("cpu", torch.float32, copy=True)

    @torch.no_grad()
    def after(self, reduce_sum, device) -> dict:
        s, had_last = self.sq, self.had_last
        for n, p in self.params:
            w, _ = self._local(p)
            d = w.float() - self.prev.pop(n).to(w.device)
            g = layer_group(n)
            copies = 1 if hasattr(p, "ds_id") else self.num_processes
            s[("upd", g)] += float(d.pow(2).sum()) / copies
            s[("w", g)] += float(w.float().pow(2).sum()) / copies

        # Use the same reduction order on every process so weight and gradient partitions add by group.
        keys = [(k, g) for g in self.groups for k in self.KINDS]
        tot = dict(zip(
            keys, reduce_sum(torch.tensor([s[k] for k in keys], dtype=torch.float64, device=device)).tolist()
        ))

        out = {"grad_norm/total": sum(tot[("grad", g)] for g in self.groups) ** 0.5}
        for g in self.groups:
            out[f"grad_norm/{g}"] = tot[("grad", g)] ** 0.5
            out[f"update_rel/{g}"] = (tot[("upd", g)] / max(tot[("w", g)], 1e-30)) ** 0.5
            if had_last:
                out[f"grad_cos/{g}"] = tot[("dot", g)] / max((tot[("grad", g)] * tot[("last", g)]) ** 0.5, 1e-30)
        return out


def adv_profile(adv, mask, correct, logp=None, bins=5) -> dict:
    """Average advantage by relative token position and correlate total advantage with length separately by outcome.
    pos0 through pos4 are the default fifths of each try's token positions, pooled over real tokens.
    len_corr correlates token count with summed advantage across tries. logp_cov averages the product of centered
    log probability and centered advantage over real tokens. A positive covariance favors likely tokens."""
    m = mask.float()
    n_tok = m.sum(1)
    A = (adv if adv.dim() == 2 else adv[:, None].expand_as(m)).float()
    real = m.bool()
    pos = (torch.cumsum(m, 1) - 1) / (n_tok[:, None] - 1).clamp(min=1)
    out = {}
    for b in range(bins):
        sel = real & (pos >= b / bins) & ((pos < (b + 1) / bins) if b < bins - 1 else True)
        out[f"pos{b}"] = float(A[sel].mean()) if sel.any() else float("nan")
    tot = (A * m).sum(1)
    for name, k in (("solved", correct == 1), ("failed", correct != 1)):
        if int(k.sum()) > 2 and float(n_tok[k].std()) > 0:
            out[f"len_corr/{name}"] = float(torch.corrcoef(torch.stack([tot[k], n_tok[k]]))[0, 1])
    if logp is not None:
        x, a = logp[real].float(), A[real]
        out["logp_cov"] = float(((x - x.mean()) * (a - a.mean())).mean())
    return out
