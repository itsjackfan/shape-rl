"""Training diagnostics (branch ssl-diag): summaries that would show a collapse of the policy's representations or of its
updates. Off unless train.yaml `diag.*_every` > 0. Only sums and counts are kept, except the sampled states of `erank`.

LayerStats: forward hooks on the decoder layers during the first scoring forward of a training step (the policy's own
rollouts, no gradient). For each tracked layer i, over the real completion tokens of every process:
  res_norm/i     mean ||x|| of the layer's input residual x
  res_maxabs/i   mean max_d |x_d| (outlier features)
  res_cos/i      mean cosine between two different tokens' residuals (anisotropy; 1 = every token points the same way)
  res_erank/i    effective rank of sampled residuals, centered (Roy and Vetterli, 2007); per process, then averaged
  w_norm/i       mean ||w|| of the layer's write w = output - input
  w_cos_res/i    mean cosine of w with x (negative: the layer erases what it reads)
  w_varshare/i   1 - ||mean w||^2 / mean ||w||^2: the share of the write's energy that varies across tokens
  w_cos/i        mean cosine between two different tokens' writes
The pairwise cosines are exact over all tokens: mean_{s != t} cos = (||sum_t u_t||^2 - n) / (n (n - 1)), u_t = unit vectors.

OptimStats: around the optimizer step. Per group g (decoder layer, embed, final_norm, other):
  grad_norm/g    gradient norm before the step (DeepSpeed: before clipping; plain Trainer: after clipping)
  grad_cos/g     cosine between this gradient and the gradient of the previous diagnostic step: near 0 for noise,
                 > 0 for a direction that persists across batches (successive Adam updates share momentum, so their
                 cosine is high even for noise; gradients do not)
  update_rel/g   ||W_after - W_before|| / ||W_after||
Under ZeRO-3 each process holds a partition of every parameter and of its gradient: per-group sums of squares and dot
products over the partitions are summed across processes. Every process runs the same collectives in the same order.

Shapes: B = rows of a sub-batch, L = sequence width, D = hidden size, n = real completion tokens of a sub-batch.
"""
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
    s = torch.linalg.svdvals(x_ND - x_ND.mean(0))
    p = s / s.sum()
    return float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum()))


class LayerStats:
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
        """One sub-batch of layer i: x = input residuals, w = writes, at real completion tokens."""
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
        self.samples[i].append(x[torch.randperm(n, generator=self.gen)[:self.n_tok].to(x.device)].cpu())

    def finalize(self, reduce_sum, device) -> dict:
        """reduce_sum: all-reduce SUM of a 1-D float64 tensor on `device`."""
        out = {}
        for i in self.track:
            n, rn, rm, wn, wsq, wcr = reduce_sum(torch.tensor([self.sums[(k, i)] for k in self.SCALARS],
                                                              dtype=torch.float64, device=device)).tolist()
            xu, wu, ws = (reduce_sum(self.vecs[(k, i)].to(device)) for k in self.VECTORS)
            er = erank(torch.cat(self.samples[i]).to(device)) if len(self.samples[i]) and sum(map(len, self.samples[i])) > 1 else 0.0
            er_sum, er_n = reduce_sum(torch.tensor([er, float(er > 0)], dtype=torch.float64, device=device)).tolist()
            if n < 2:
                continue
            pair = lambda u: float((u.pow(2).sum() - n) / (n * (n - 1)))
            out.update({f"res_norm/{i}": rn / n, f"res_maxabs/{i}": rm / n, f"res_cos/{i}": pair(xu),
                        f"w_norm/{i}": wn / n, f"w_cos_res/{i}": wcr / n, f"w_cos/{i}": pair(wu),
                        f"w_varshare/{i}": 1 - float((ws / n).pow(2).sum()) / (wsq / n)})
            if er_n:
                out[f"res_erank/{i}"] = er_sum / er_n
        self.reset()
        return out

    def attach(self, attention_mask_BL, P):
        """Hooks for one scoring call (TRL runs it over sub-batches in row order). -> handles to remove."""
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
    KINDS = ("grad", "upd", "w", "dot", "last")  # dot, last: this gradient . the last one, ||last gradient||^2

    def __init__(self, model):
        self.params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.groups = sorted({layer_group(n) for n, _ in self.params})
        self.prev, self.last = {}, {}  # fp32 local weights before this step; bf16 local gradient of the last diagnostic step

    @staticmethod
    def _local(p):
        """(local weight, local gradient) of this process: ZeRO-3 partitions, or the full tensors without DeepSpeed."""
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
            if g is not None:
                g = g.float()
                self.sq[("grad", grp)] += float(g.pow(2).sum())
                if self.had_last and n in self.last:
                    last = self.last[n].to(g.device).float()
                    self.sq[("dot", grp)] += float((g * last).sum())
                    self.sq[("last", grp)] += float(last.pow(2).sum())
                self.last[n] = g.to("cpu", torch.bfloat16, copy=True)
            self.prev[n] = w.detach().to("cpu", torch.float32, copy=True)  # a copy also when w is an fp32 CPU tensor

    @torch.no_grad()
    def after(self, reduce_sum, device) -> dict:
        s, had_last = self.sq, self.had_last
        for n, p in self.params:
            w, _ = self._local(p)
            d = w.float() - self.prev.pop(n).to(w.device)
            g = layer_group(n)
            s[("upd", g)] += float(d.pow(2).sum())
            s[("w", g)] += float(w.float().pow(2).sum())
        keys = [(k, g) for g in self.groups for k in self.KINDS]
        tot = dict(zip(keys, reduce_sum(torch.tensor([s[k] for k in keys], dtype=torch.float64, device=device)).tolist()))
        out = {"grad_norm/total": sum(tot[("grad", g)] for g in self.groups) ** 0.5}
        for g in self.groups:
            out[f"grad_norm/{g}"] = tot[("grad", g)] ** 0.5
            out[f"update_rel/{g}"] = (tot[("upd", g)] / max(tot[("w", g)], 1e-30)) ** 0.5
            if had_last:
                out[f"grad_cos/{g}"] = tot[("dot", g)] / max((tot[("grad", g)] * tot[("last", g)]) ** 0.5, 1e-30)
        return out


def adv_profile(adv, mask, correct, logp=None, bins=5) -> dict:
    """Advantage diagnostics of this process's rows (adv: (n,) per row or (n, T) per token; mask, logp: (n, T)):
    pos<b>        mean A over real tokens in the b-th fifth of each response (relative position)
    len_corr/<o>  correlation of a row's summed A with its length, among solved and among failed rows: negative = long
                  responses are pushed down more (VC-PPO, arXiv 2503.01491, Sec. 3.2-3.3)
    logp_cov      Cov(log pi(y_t), A_t) over real tokens: positive = likely tokens gain, so entropy falls (Cui et al.,
                  arXiv 2505.22617, Sec. 3.2-3.3)"""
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
