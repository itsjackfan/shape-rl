"""Reading adapter, placement (a) (Kaden, 2026-11-19: "Go ahead with the list as recommended. Let's run (a) first.";
2026-11-20: "Yes." to the eight launch choices).
The released model reads each try's text with its own weights and no gradient; at a point t the cue
"\\n\\nSo the final answer is \\boxed{" is appended on a COPY of the cache and a rank-16 low-rank add-on on every weight
matrix of the language model (in_proj_qkv / in_proj_z / in_proj_b / in_proj_a / out_proj, q / k / v / o_proj,
gate / up / down_proj) is switched on for the cue tokens only, so the model's own writing never changes. The read state is
the layer-32 output at the cue's last token (as cat_cue_states.py).
Target (choice 5): the try's own final-answer category among the answers the problem's OTHER kept tries reached, else "an
answer no other try reached"; log loss. Kept tries = a reference state just before the answer (T1) and an answer (step 1).
Loss points (choice 8 + launch choice 1): every 256 tokens, t > 0, strictly before the try's first appearance of its answer,
ALL positions of a problem in one step, summed loss divided by a fixed number (the mean loss points per training problem),
so every point has equal weight and is seen once per pass.
Readout (choices 6, 7; launch choice 2): states standardized with frozen statistics; a point is centred by the mean of ALL
other kept tries' points at the same t (tries past their own answer enter without gradient), as step 1 and the evaluation;
references (kept tries' cue states at T1) standardized with frozen statistics, and for a point of try j every other reference
is centred by the mean of the kept tries other than j (never try j's own reference); score of a candidate = mean cosine with
the other tries' references in it; logit = (a0 + a1 u) score + (b0 + b1 u) log(count of other tries in it), u = log(1 + t/256);
one learned offset for "an answer no other try reached". --refs adapted: references pass through the add-on; --refs frozen:
the saved references (attribution arm, launch choice 3).
Planted run (launch choice 4): --plant 0.5 marks half the tries (fixed seed): "(mark: A)\\n" or "(mark: B)\\n" is placed at the
start of the response; A = the try's answer is reached by another kept try; the mark tells the truth on --plant-acc (0.75)
of marked tries; the text, the references and the adapter-off comparison all see the mark.
Modes:
  readout CACHE OUT   (CPU) the readout numbers on the SAVED states (= adapter off; the comparator and the start), and the
                      position-only comparator (special offset also linear in u) -> OUT/readout0.pt, readout0.json
  check CACHE OUT     (GPU) adapter off and at initialization reproduce saved states (tolerance); per-point adapter-off losses
                      through the GPU path against the same losses from saved states (2 training problems)
  train CACHE OUT     (GPU, torchrun) data parallel, one problem per GPU per update; every --eval-every updates paired on/off
                      losses on a fixed sample of checking problems
                      (per point, saved) and on a fixed sample of training problems (fit check); keeps the lowest checking
                      loss; checkpoint every --ckpt-every updates and resume. Each try is read once per update (snapshots).
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # long tries fragment the allocator
import sys

if os.environ.get("FLA_DIR"):  # fast kernels for the 24 recurrent layers (efficiency, Kaden 2026-11-20); before transformers loads
    sys.path.insert(0, os.environ["FLA_DIR"])
import argparse
import copy
import json
import math
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from anscat_common import MODEL, load_tries
from cat_train import load

A_ROOT = Path("/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat")
CUE = "\n\nSo the final answer is \\boxed{"
MARKS = {1: "(mark: A)\n", 0: "(mark: B)\n"}
LREAD, STEP = 32, 256
TARGETS = {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj",
           "gate_proj", "up_proj", "down_proj"}
BINS = ["<=256", "257-1024", ">1024"]
everything = lambda t, T1: np.ones(len(t), bool)


# ---------------------------------------------------------------- data (shared by every mode)
def pool(cache):
    """kept tries, first appearances, centring rows, loss points, per-problem structure, frozen statistics, saved states."""
    meta, _, _, _, _, _, unm, index, S, _ = load(cache, LREAD, keep_t=everything)
    tri, tt = index["try"].values, index.t.values
    T1 = meta.T1.values
    is_T1 = tt == T1[tri]
    t1_row = np.full(len(meta), -1)
    t1_row[tri[is_T1]] = np.flatnonzero(is_T1)
    kept = (t1_row >= 0) & (meta.cat.values >= 0)
    w = pd.read_parquet(A_ROOT / "readout/written.parquet").set_index(["prompt_id", "g"])
    tw = w.t_written.reindex(pd.MultiIndex.from_arrays([meta.prompt_id.values, meta.g.values])).values
    first = np.where(np.nan_to_num(tw, nan=-1) >= 0, tw, T1).astype(np.int64)
    pcode = pd.factorize(meta.prompt_id.values)[0]
    trn = meta.split.values == "train"
    cand = np.flatnonzero(~is_T1 & kept[tri] & (tt > 0))  # centring rows: every kept try's saved point (step 1's rows)
    key = pcode[tri[cand]].astype(np.int64) * 100000 + tt[cand]
    _, kinv, kcnt = np.unique(key, return_inverse=True, return_counts=True)
    cen = cand[kcnt[kinv] > 1]  # rows with at least one other try at the same t
    st_rows = cen[trn[tri[cen]]]
    xmu, xsd = S[st_rows].astype(np.float32).mean(0), S[st_rows].astype(np.float32).std(0) + 1e-3
    a_rows = t1_row[kept & trn]
    amu, asd = S[a_rows].astype(np.float32).mean(0), S[a_rows].astype(np.float32).std(0) + 1e-3
    pts = cen[tt[cen] < first[tri[cen]]]  # loss points: before the try's own first appearance, with a centring peer
    struct = {}
    is_pt = np.zeros(len(tt), bool)
    is_pt[pts] = True
    for p, rr in pd.Series(cen).groupby(pcode[tri[cen]]):
        rr = rr.values
        if not is_pt[rr].any():
            continue
        groups = {}
        for t, g in pd.Series(rr).groupby(tt[rr]):
            g = np.sort(g.values)
            if is_pt[g].any():
                groups[int(t)] = (g, is_pt[g])
        struct[int(p)] = (np.flatnonzero((pcode == p) & kept), groups)
    unm_grade = float(np.mean([y for s, y in unm if s == "train"]))
    return dict(meta=meta, tri=tri, tt=tt, t1_row=t1_row, kept=kept, first=first, pcode=pcode, S=S, struct=struct,
                xmu=xmu, xsd=xsd, amu=amu, asd=asd, unm_grade=unm_grade)


def dist_bin(gap):
    return np.where(gap <= 256, 0, np.where(gap <= 1024, 1, 2))


# ---------------------------------------------------------------- readout
class Readout(nn.Module):
    def __init__(self, init=None):
        super().__init__()
        v = init if init is not None else [1.0, 0.0, 1.0, 0.0, -3.0]
        self.p = nn.Parameter(torch.tensor(v, dtype=torch.float32))  # a0, a1, b0, b1, bu

    def logits(self, score, cnt, u, fixed=False):
        a0, a1, b0, b1, bu = self.p.detach() if fixed else self.p  # fixed: the extra output does not train the readout
        lg = (a0 + a1 * u)[:, None] * score + (b0 + b1 * u)[:, None] * torch.log(cnt.clamp(min=1))
        lg = lg.masked_fill(cnt == 0, float("-inf"))
        return torch.cat([lg, bu.expand(len(lg), 1)], 1)


class AuxPredictor(nn.Module):
    """the separate output's predictor (--aux-k > 0): a rank-r map of the standardized cue state, zero at initialization,
    giving a predicted later cue state H + ((H - xmu) / xsd) A B * xsd that is read through the same geometry."""
    def __init__(self, D, r, xmu, xsd):
        super().__init__()
        self.A = nn.Parameter(torch.randn(D, r) / math.sqrt(D))
        self.B = nn.Parameter(torch.zeros(r, D))
        self.xmu, self.xsd = xmu, xsd

    def forward(self, H):
        return (((H.float() - self.xmu) / self.xsd) @ self.A @ self.B) * self.xsd


def std_refs(Aref, amu, asd):
    """[K, D] references -> standardized, and per kept try j the mean of the OTHER kept tries' references (K >= 2): a point of
    try j sees every other reference centred by m[j], which excludes try j's own reference (step 1's rule)."""
    A = (Aref - amu) / asd
    return A, (A.sum(0, keepdim=True) - A) / max(len(A) - 1, 1)


def group_terms(Pc, own_c, is_loss, t, refs, cats, xmu, xsd):
    """Pc [m, D] states of the m kept tries with a point at t; own_c [m] their index among the kept tries; is_loss [m] which of
    them are loss points. Each point is centred by the mean of the OTHER m - 1 points. -> score, counts, target, u (loss rows)."""
    A, mref = refs
    m = len(Pc)
    X = (Pc - xmu) / xsd
    Xc = (X - (X.sum(0, keepdim=True) - X) / (m - 1))[is_loss]
    own = own_c[is_loss]
    n = len(own)
    An = F.normalize(A[None] - mref[own][:, None], dim=-1)  # [n, K, D]
    Sm = torch.einsum("nd,nkd->nk", F.normalize(Xc, dim=-1), An)
    K, C = A.shape[0], int(cats.max()) + 1
    ar = torch.arange(n, device=Pc.device)
    M = torch.ones(n, K, device=Pc.device)
    M[ar, own] = 0.0
    oh = F.one_hot(cats, C).float()
    cnt = M @ oh
    score = ((Sm * M) @ oh) / cnt.clamp(min=1)
    mycat = cats[own]
    tgt = torch.where(cnt[ar, mycat] > 0, mycat, torch.full_like(mycat, C))
    u = torch.full((n,), math.log1p(t / STEP), device=Pc.device)
    return score, cnt, tgt, u


def saved_problem_terms(d, p, refs_np=None):
    """readout inputs of one problem from the SAVED states (adapter off) -> list of (score, cnt, tgt, u, bins, rows)."""
    meta, S = d["meta"], d["S"]
    rows, groups = d["struct"][p]
    cats = torch.tensor(pd.factorize(meta.cat.values[rows])[0])
    pos_of = {int(r): i for i, r in enumerate(rows)}
    refs = std_refs(torch.tensor(S[d["t1_row"][rows]].astype(np.float32)), torch.tensor(d["amu"]), torch.tensor(d["asd"]))
    out = []
    for t, (g, isl) in groups.items():
        own = torch.tensor([pos_of[int(d["tri"][r])] for r in g])
        sc, cnt, tgt, u = group_terms(torch.tensor(S[g].astype(np.float32)), own, torch.tensor(isl), t, refs, cats,
                                      torch.tensor(d["xmu"]), torch.tensor(d["xsd"]))
        out.append((sc, cnt, tgt, u, dist_bin(d["first"][d["tri"][g[isl]]] - t), g[isl]))
    return out


# ---------------------------------------------------------------- mode readout (CPU, saved states = adapter off)
def mode_readout(args):
    torch.set_num_threads(16)
    d = pool(Path(args.cache))
    meta = d["meta"]
    feats = {"train": [], "val": []}
    for p in d["struct"]:
        sp = meta.split.values[d["struct"][p][0][0]]
        feats[sp if sp in feats else "val"] += [x[:4] + (torch.tensor(x[4]),) for x in saved_problem_terms(d, p)]
    out = {}
    for sp in feats:
        C_of = torch.cat([torch.full((len(f[2]),), f[0].shape[1]) for f in feats[sp]])
        sc, cnt, tgt, u, b = (torch.cat([F.pad(f[i], (0, 8 - f[i].shape[1])) if f[i].dim() == 2 else f[i] for f in feats[sp]]) for i in range(5))
        tgt = torch.where(tgt == C_of, torch.full_like(tgt, 8), tgt)  # the special slot sits after the 8 padded columns
        out[sp] = (sc, cnt, tgt, u, b)
    fits = {}

    def fit(name, n_par, init, free, lgf):
        q = nn.Parameter(torch.tensor(init, dtype=torch.float32))
        mask = torch.zeros(n_par)
        mask[free] = 1.0
        opt = torch.optim.LBFGS([q], lr=0.5, max_iter=200, line_search_fn="strong_wolfe")
        sc, cnt, tgt, u, _ = out["train"]

        def closure():
            opt.zero_grad()
            loss = F.cross_entropy(lgf(q, sc, cnt, u), tgt)
            loss.backward()
            q.grad *= mask
            return loss
        opt.step(closure)
        res = {"params": [round(float(x), 4) for x in q.detach()]}
        for sp in out:
            sc_, cnt_, tgt_, u_, b_ = out[sp]
            with torch.no_grad():
                lo = F.cross_entropy(lgf(q, sc_, cnt_, u_), tgt_, reduction="none")
            res[sp] = {"points": int(len(lo)), "loss": round(float(lo.mean()), 4), **{BINS[k]: round(float(lo[b_ == k].mean()), 4) for k in range(3)}}
        fits[name] = res
        print(f"[readout] {name}: {json.dumps(res)}", flush=True)

    def lg5(q, sc, cnt, u):
        return Readout.logits(types.SimpleNamespace(p=q), sc, cnt, u)

    def lg6(q, sc, cnt, u):
        lg = (q[0] + q[1] * u)[:, None] * sc + (q[2] + q[3] * u)[:, None] * torch.log(cnt.clamp(min=1))
        return torch.cat([lg.masked_fill(cnt == 0, float("-inf")), (q[4] + q[5] * u)[:, None]], 1)
    fit("counts only", 5, [0.0, 0.0, 1.0, 0.0, -3.0], [2, 4], lg5)
    fit("one pair", 5, [1.0, 0.0, 1.0, 0.0, -3.0], [0, 2, 4], lg5)
    fit("by position", 5, [1.0, 0.0, 1.0, 0.0, -3.0], [0, 1, 2, 3, 4], lg5)
    fit("by position, special offset by position (comparator)", 6, fits["by position"]["params"] + [0.0], list(range(6)), lg6)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.save({"params": fits["by position"]["params"], "comparator": fits["by position, special offset by position (comparator)"]["params"],
                "xmu": d["xmu"], "xsd": d["xsd"], "amu": d["amu"], "asd": d["asd"], "unm_grade": d["unm_grade"], "fits": fits}, Path(args.out) / "readout0.pt")
    (Path(args.out) / "readout0.json").write_text(json.dumps(fits, indent=1))


# ---------------------------------------------------------------- model with the adapter (GPU modes)
class LoRALinear(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.s, self.on = base, alpha / r, False
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))  # standard start: B = 0, so the add-on starts as the released model

    def forward(self, x):
        y = self.base(x)
        if self.on:
            y = y + ((x.float() @ self.A.T) @ self.B.T * self.s).to(y.dtype)
        return y


def _assign_recurrent(self, recurrent_states, state_idx=0, **kw):
    self.recurrent_states[state_idx] = recurrent_states
    return recurrent_states


def _assign_conv(self, conv_states, state_idx=0, conv_kernel_size=None, **kw):
    assert self.has_previous_state[state_idx] and not self.record_past  # a cue branch always follows a read prefix
    full = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
    self.conv_states[state_idx] = full[..., -self.conv_kernel_size[state_idx]:]
    return full


def snapshot(cache, offload=False):
    """a read prefix at its current end: copies of the 24 recurrent layers' recurrent and convolution states (about 50 MB) and
    the key/value length of the 8 attention layers (their keys and values are sliced later from the try's final cache, because
    the attention cache only grows by concatenation). offload: the copies go to pinned CPU memory (a long problem holds
    hundreds of snapshots); the copy is queued on the same stream before the next in-place update, so it reads the right values."""
    def keep(v):
        if not offload:
            return v.clone()
        b = torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True)
        return b.copy_(v, non_blocking=True)
    out = []
    for layer in cache.layers:
        if hasattr(layer, "recurrent_states"):
            out.append(("lin", {k: keep(v) for k, v in layer.conv_states.items()}, {k: keep(v) for k, v in layer.recurrent_states.items()}))
        else:
            out.append(("att", int(layer.keys.shape[-2])))
    return out


def rebuild(final, snap, dev=None):
    """a fresh cache equal to the prefix at the snapshot: recurrent states from the snapshot, attention keys and values as
    views of the final cache's first L positions (a cue branch only concatenates onto them, never writes into them)."""
    c = copy.copy(final)
    c.layers = []
    for layer, s_ in zip(final.layers, snap):
        l2 = copy.copy(layer)
        if s_[0] == "lin":
            l2.conv_states = {k: v.to(dev, non_blocking=True) if dev is not None else v for k, v in s_[1].items()}
            l2.recurrent_states = {k: v.to(dev, non_blocking=True) if dev is not None else v for k, v in s_[2].items()}
            l2.has_previous_state, l2.is_conv_states_initialized = dict(layer.has_previous_state), dict(layer.is_conv_states_initialized)
            l2.is_recurrent_states_initialized = dict(layer.is_recurrent_states_initialized)
        else:
            l2.keys, l2.values = layer.keys[..., :s_[1], :], layer.values[..., :s_[1], :]
        c.layers.append(l2)
    return c


class Reader:
    def __init__(self, r=16, alpha=16, dtype=torch.bfloat16, dev="cuda"):
        from transformers import AutoTokenizer
        from shape_rl.hidden import load_model
        self.dev = dev
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.cue = torch.tensor([self.tok.encode(CUE, add_special_tokens=False)], device=dev)
        self.marks = {k: self.tok.encode(v, add_special_tokens=False) for k, v in MARKS.items()}
        self.model = load_model(MODEL, dtype=dtype).to(dev)
        import importlib.util
        print(f"[reader] recurrent-layer kernels: {'fla (fast)' if importlib.util.find_spec('fla') else 'torch fallback'}", flush=True)
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.lora = []
        dec = self.model.get_decoder()
        for _, mod in list(dec.layers.named_modules()):
            for child, sub in list(mod.named_children()):
                if child in TARGETS and isinstance(sub, nn.Linear):
                    lo = LoRALinear(sub, r, alpha)
                    setattr(mod, child, lo)
                    self.lora.append(lo)
        self.cap = {}
        dec.layers[LREAD - 1].register_forward_hook(lambda m, i, o: self.cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))

    def params(self):
        return [p for lo in self.lora for p in (lo.A, lo.B)]

    def set_on(self, on):
        for lo in self.lora:
            lo.on = on

    @torch.no_grad()
    def extend(self, ids, cache):
        self.set_on(False)
        out = self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.past_key_values

    def batched_cache(self, items):
        """items: [(final cache, snapshot or None for the final state)] -> one batched cache: recurrent states stacked,
        attention keys / values left-padded to the longest prefix (a padding mask hides them), and the prefix lengths."""
        tpl = items[0][0]
        att = [k for k, layer in enumerate(tpl.layers) if not hasattr(layer, "recurrent_states")]
        lens = [int(f.layers[att[0]].keys.shape[-2]) if s_ is None else s_[att[0]][1] for f, s_ in items]
        m, Lmax = len(items), max(lens)
        c = copy.copy(tpl)
        c.layers = []
        for k, layer in enumerate(tpl.layers):
            l2 = copy.copy(layer)
            if hasattr(layer, "recurrent_states"):
                conv = torch.cat([(f.layers[k].conv_states[0] if s_ is None else s_[k][1][0]).to(self.dev, non_blocking=True) for f, s_ in items], 0)
                rec = torch.cat([(f.layers[k].recurrent_states[0] if s_ is None else s_[k][2][0]).to(self.dev, non_blocking=True) for f, s_ in items], 0)
                l2.conv_states, l2.recurrent_states = {0: conv}, {0: rec}
                l2.has_previous_state, l2.is_conv_states_initialized = dict(layer.has_previous_state), dict(layer.is_conv_states_initialized)
                l2.is_recurrent_states_initialized = dict(layer.is_recurrent_states_initialized)
            else:
                K = layer.keys.new_zeros((m, layer.keys.shape[1], Lmax, layer.keys.shape[3]))
                V = layer.values.new_zeros((m, layer.values.shape[1], Lmax, layer.values.shape[3]))
                for i, ((f, _), L) in enumerate(zip(items, lens)):
                    K[i, :, Lmax - L:] = f.layers[k].keys[0, :, :L]
                    V[i, :, Lmax - L:] = f.layers[k].values[0, :, :L]
                l2.keys, l2.values = K, V
            c.layers.append(l2)
        return c, lens, Lmax

    def branch_batch(self, items, adapter=True):
        """the cue read at several prefixes in one forward -> [m, D]; equal to the single reads up to rounding (check mode)."""
        c, lens, Lmax = self.batched_cache(items)
        for layer in c.layers:
            if hasattr(layer, "recurrent_states"):
                layer.update_recurrent_state = types.MethodType(_assign_recurrent, layer)
                layer.update_conv_state = types.MethodType(_assign_conv, layer)
        m, nc = len(items), self.cue.shape[1]
        am = torch.ones(m, Lmax + nc, dtype=torch.long, device=self.dev)
        for i, L in enumerate(lens):
            am[i, :Lmax - L] = 0
        pos = torch.tensor(lens, device=self.dev)[:, None] + torch.arange(nc, device=self.dev)[None]
        self.set_on(adapter)
        self.model(input_ids=self.cue.expand(m, -1), attention_mask=am, position_ids=pos, past_key_values=c, use_cache=True, logits_to_keep=1)
        self.set_on(False)
        return self.cap["h"][:, -1].float()

    def branch(self, cache, adapter=True, fresh=False):
        """the cue read from a copy of the cache (fresh=True: the cache is already a rebuilt one-use copy); gradients flow into
        the add-on only."""
        c = cache if fresh else copy.deepcopy(cache)
        for layer in c.layers:  # the released cache layers copy new states INTO the old tensors, which autograd still needs
            if hasattr(layer, "recurrent_states"):
                layer.update_recurrent_state = types.MethodType(_assign_recurrent, layer)
                layer.update_conv_state = types.MethodType(_assign_conv, layer)
        self.set_on(adapter)
        self.model(input_ids=self.cue, past_key_values=c, use_cache=True, logits_to_keep=1)
        self.set_on(False)
        return self.cap["h"][0, -1].float()


def plant_marks(d, frac, acc, seed=777):
    """try row -> mark (1 = A, 0 = B) for the marked tries; A = another kept try reached the same answer (the readout's
    'matched' target); the mark tells the truth with probability acc."""
    meta, kept = d["meta"], d["kept"]
    rng = np.random.default_rng(seed)
    pick, flip = rng.random(len(meta)) < frac, rng.random(len(meta)) >= acc
    marks = {}
    for p, (rows, _) in d["struct"].items():
        cats = meta.cat.values[rows]
        for r, c in zip(rows, cats):
            if pick[r]:
                matched = int((cats == c).sum() > 1)
                marks[int(r)] = matched ^ int(flip[r])
    return marks


# ---------------------------------------------------------------- the problem pass shared by check, train and evaluation
class Pass:
    def __init__(self, d, R, tries, refs_mode, xmu, xsd, amu, asd, marks=None, beta=0.0, k=5, boundary="full", aux=None,
                 aux_k=4, aux_w=1.0):
        self.d, self.R, self.tries, self.refs_mode, self.marks, self.beta, self.k = d, R, tries, refs_mode, marks or {}, beta, k
        self.boundary, self.aux, self.aux_k, self.aux_w = boundary, aux, aux_k, aux_w
        self.force_td = False  # smoke only: the self-prediction path at beta = 0 must equal the standard path
        self.xmu, self.xsd, self.amu, self.asd = xmu, xsd, amu, asd

    def ids(self, i):
        x = self.tries[self.d["meta"].prompt_id.values[i]]
        pr = [int(v) for v in x[1]] + (self.R.marks[self.marks[i]] if i in self.marks else [])
        return pr, [int(v) for v in x[2][int(self.d["meta"].g.values[i])]]

    def run(self, p, ro_on, ro_off=None, grad=False, norm=1.0, want_on=True):
        """one problem, all its positions -> per-point records [(row, bin, loss_on, loss_off)], prefix tokens. Each try's text
        is read ONCE (prompt, then up to each of its positions, then up to T1), with a snapshot at every position; the cue at
        a position is read from a cache rebuilt from the snapshot. With grad, the on-loss (sum / norm) is backpropagated
        position by position."""
        d, R = self.d, self.R
        meta = d["meta"]
        rows, groups = d["struct"][p]
        dev = R.dev
        cats = torch.tensor(pd.factorize(meta.cat.values[rows])[0], device=dev)
        pos_of = {int(r): i for i, r in enumerate(rows)}
        want_off = ro_off is not None
        pos_by_try = {int(i): [] for i in rows}
        for t in sorted(groups):
            for r in groups[t][0]:
                pos_by_try[int(d["tri"][r])].append(t)
        toks, finals, snaps, Aon, Aoff = 0, {}, {}, [], []
        for i in rows:
            i = int(i)
            pr, rs = self.ids(i)
            T1 = int(meta.T1.values[i])
            cache, pos = R.extend(pr, None), 0
            toks += len(pr)
            snaps[i] = {}
            for t in pos_by_try[i]:
                cache, pos = R.extend(rs[pos:t], cache), t
                snaps[i][t] = snapshot(cache, offload=True)
            if T1 > pos:
                cache = R.extend(rs[pos:T1], cache)
            toks += T1
            finals[i] = cache
        A_graph = None
        if self.refs_mode == "adapted":
            items = [(finals[int(i)], None) for i in rows]
            if want_on:
                with torch.set_grad_enabled(grad):
                    Aon = R.branch_batch(items, adapter=True)
                if grad:  # the references' gradient is summed over positions and sent back once per update
                    A_graph, Aon = Aon, Aon.detach().requires_grad_(True)
            if want_off:
                with torch.no_grad():
                    Aoff = R.branch_batch(items, adapter=False)
        else:
            Aon = Aoff = torch.tensor(d["S"][d["t1_row"][rows]].astype(np.float32), device=dev)
        refs_on = std_refs(Aon, self.amu, self.asd) if want_on else None
        refs_off = std_refs(Aoff, self.amu, self.asd) if want_off else None
        recs = []
        self.aux_sum, self.aux_n = 0.0, 0  # logged: the separate output's loss
        # SPR-inspired anchored self-prediction (--spr-beta > 0, training only): positions are visited from the last to the
        # first; the target at t is (one-hot of the realized answer slot + beta x the mean of the try's own forecasts at its next
        # --spr-k positions, without gradient) / (1 + beta): the realized-answer loss at full weight plus SPR's auxiliary
        # multi-step self-prediction (SPR: K = 5, weight 2) against a stop-gradient target; beta = 0 is the main arm
        # --spr-boundary one (2026-11-20, approved): a loss point with no later forecast of its own try weighs 1, as in the main
        # arm, instead of the full (1 + beta) on the realized answer ("full" reproduces the first SPR run)
        td = grad and want_on and (self.beta > 0 or self.force_td)
        # separate-output self-prediction (--aux-k > 0, training only; 2026-11-20, approved; RUDDER's extra output beside its
        # per-step loss): the main forecast keeps the realized answer as its ONLY target; an extra output (AuxPredictor on the
        # adapted cue state, read through the same geometry with the readout scalars held fixed) predicts the try's own forecast
        # --aux-k positions later (the furthest later one if fewer remain; none: no extra loss), held fixed, weight --aux-w;
        # its gradient reaches the predictor and the adapter, never the readout scalars
        ax = grad and want_on and self.aux is not None
        assert not (td and ax), "self-prediction as target and as separate output are separate arms"
        nxt = {}
        for t in sorted(groups, reverse=td or ax):
            g, isl = groups[t]
            items = [(finals[int(d["tri"][r])], snaps[int(d["tri"][r])][t]) for r in g]
            own = torch.tensor([pos_of[int(d["tri"][r])] for r in g], device=dev)
            isl_t = torch.tensor(isl, device=dev)
            if want_on:
                with torch.set_grad_enabled(grad):
                    Hon = R.branch_batch(items, adapter=True)
                    Hon = torch.where(isl_t[:, None], Hon, Hon.detach())  # tries past their own answer: no gradient
            if want_off:
                with torch.no_grad():
                    Hoff = R.branch_batch(items, adapter=False)
            lon = loff = None
            if grad and want_on and A_graph is not None:  # the references' standardization is rebuilt per position: each
                refs_on = std_refs(Aon, self.amu, self.asd)  # position's backward frees the graph it used
            if want_on and td:
                sc, cnt, tgt, u = group_terms(Hon, own, torch.ones_like(isl_t), t, refs_on, cats, self.xmu, self.xsd)
                lg = ro_on.logits(sc, cnt, u)
                logp = torch.log_softmax(lg, -1)
                with torch.no_grad():
                    pdet = logp.exp()
                    Gs, Ws = [], []
                    for k in range(len(g)):
                        j, oh = int(own[k]), F.one_hot(tgt[k], lg.shape[1]).float()
                        fut = nxt.get(j, [])[:self.k]
                        Gs.append((oh + self.beta * torch.stack(fut).mean(0)) / (1.0 + self.beta) if fut else oh)
                        Ws.append(1.0 + self.beta if (fut or self.boundary == "full") else 1.0)
                    Gs, Ws = torch.stack(Gs), torch.tensor(Ws, device=dev)
                    for k in range(len(g)):
                        nxt.setdefault(int(own[k]), []).insert(0, pdet[k])
                # (1 + beta) x the soft-target loss = CE(realized answer) + beta x CE(next forecasts): the anchor at full weight
                lo_td = -(Ws * (Gs * logp.masked_fill(Gs == 0, 0.0)).sum(1))[isl_t]
                (lo_td.sum() / norm).backward()
                lon = F.cross_entropy(lg[isl_t].detach(), tgt[isl_t], reduction="none")  # logged: the realized-answer log loss
            elif want_on and ax:
                sc, cnt, tgt, u = group_terms(Hon, own, torch.ones_like(isl_t), t, refs_on, cats, self.xmu, self.xsd)
                lg = ro_on.logits(sc, cnt, u)
                lo_all = F.cross_entropy(lg, tgt, reduction="none")  # the main loss, unchanged (read at the loss rows)
                with torch.no_grad():
                    pdet = torch.softmax(lg, -1)
                    tq, uq, has = [], [], []
                    for k in range(len(g)):
                        fut = nxt.get(int(own[k]), [])
                        if fut and bool(isl[k]):
                            q, t_q = fut[min(self.aux_k, len(fut)) - 1]
                            tq.append(q), uq.append(math.log1p(t_q / STEP)), has.append(True)
                        else:
                            tq.append(torch.zeros_like(pdet[k])), uq.append(math.log1p(t / STEP)), has.append(False)
                    for k in range(len(g)):
                        nxt.setdefault(int(own[k]), []).insert(0, (pdet[k], t))
                has_t = torch.tensor(has, device=dev)
                total = lo_all[isl_t].sum()
                if bool(has_t.any()):
                    sa, ca, _, _ = group_terms(Hon + self.aux(Hon), own, torch.ones_like(isl_t), t, refs_on, cats, self.xmu, self.xsd)
                    lpa = torch.log_softmax(ro_on.logits(sa, ca, torch.tensor(uq, device=dev), fixed=True), -1)
                    TQ = torch.stack(tq)
                    la = -(TQ * lpa.masked_fill(TQ == 0, 0.0)).sum(1)[has_t]
                    total = total + self.aux_w * la.sum()
                    self.aux_sum, self.aux_n = self.aux_sum + float(la.detach().sum()), self.aux_n + int(has_t.sum())
                (total / norm).backward()
                lon = lo_all[isl_t].detach()
            elif want_on:
                with torch.set_grad_enabled(grad):
                    sc, cnt, tgt, u = group_terms(Hon, own, isl_t, t, refs_on, cats, self.xmu, self.xsd)
                    lon = F.cross_entropy(ro_on.logits(sc, cnt, u), tgt, reduction="none")
                    if grad:
                        (lon.sum() / norm).backward()
            if want_off:
                with torch.no_grad():
                    sc, cnt, tgt, u = group_terms(Hoff, own, isl_t, t, refs_off, cats, self.xmu, self.xsd)
                    loff = F.cross_entropy(ro_off.logits(sc, cnt, u), tgt, reduction="none")
            bins = dist_bin(d["first"][d["tri"][g[isl]]] - t)
            for k, r in enumerate(g[isl]):
                recs.append((int(r), int(bins[k]), float(lon[k].detach()) if lon is not None else np.nan, float(loff[k]) if loff is not None else np.nan))
        if A_graph is not None and Aon.grad is not None:
            A_graph.backward(Aon.grad)
        del finals, snaps
        return recs, toks


def mode_check(args):
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    R = Reader(dtype=torch.float32 if args.check_fp32 else torch.bfloat16)
    dev = R.dev
    trn_p = [p for p in d["struct"] if meta.split.values[d["struct"][p][0][0]] == "train"]
    rng = np.random.default_rng(5)
    probs = list(rng.choice(trn_p, size=2, replace=False))
    tries = load_tries(sorted(set(meta.prompt_id.values[np.isin(d["pcode"], probs)])), set(meta.source.values))
    # (1) states: adapter off and at initialization against the saved states, every saved point of two tries
    for p in (probs if not args.check_fp32 else []):
        i = int(d["struct"][p][0][0])
        rows = np.flatnonzero(d["tri"] == i)
        rows = rows[np.argsort(d["tt"][rows])]
        pr, rs = [int(x) for x in tries[meta.prompt_id.values[i]][1]], [int(x) for x in tries[meta.prompt_id.values[i]][2][int(meta.g.values[i])]]
        cache, pos, rel_off, rel_on, snaps_chk = R.extend(pr, None), 0, [], [], []
        for r in rows:
            t = int(d["tt"][r])
            if t > pos:
                cache, pos = R.extend(rs[pos:t], cache), t
            ref = torch.tensor(d["S"][r].astype(np.float32), device=dev)
            with torch.no_grad():
                for on, acc in ((False, rel_off), (True, rel_on)):
                    h = R.branch(cache, adapter=on)
                    acc.append(float((h - ref).norm() / ref.norm()))
                snaps_chk.append((t, snapshot(cache), R.branch(cache, adapter=False)))
        print(f"[check] try {meta.prompt_id.values[i]}/{meta.g.values[i]}: {len(rows)} points; adapter off vs saved median "
              f"{np.median(rel_off):.2e} max {np.max(rel_off):.2e}; at initialization vs off max difference "
              f"{max(abs(x - y) for x, y in zip(rel_off, rel_on)):.1e}", flush=True)
        assert np.all(np.isfinite(rel_off)) and np.median(rel_off) < args.check_tol
        assert max(abs(x - y) for x, y in zip(rel_off, rel_on)) < 1e-6
        with torch.no_grad():  # the one-pass path: a branch from a cache rebuilt from a snapshot equals the live branch
            rb = max(float((R.branch(rebuild(cache, s_), adapter=False, fresh=True) - h_).norm() / h_.norm()) for _, s_, h_ in snaps_chk)
        print(f"[check] rebuilt-cache branch vs live branch, max relative difference over {len(snaps_chk)} points: {rb:.2e}", flush=True)
        assert rb < 1e-3
    # (1b) batched cue reads against single reads, adapter off and on (a random add-on), on one problem's positions
    p = probs[0]
    rows_, groups_ = d["struct"][p]
    fin, sn = {}, {}
    for i in rows_:
        i = int(i)
        pr, rs = [int(x) for x in tries[meta.prompt_id.values[i]][1]], [int(x) for x in tries[meta.prompt_id.values[i]][2][int(meta.g.values[i])]]
        cache, pos, sn[i] = R.extend(pr, None), 0, {}
        for t in sorted(groups_):
            if t < int(meta.T1.values[i]):
                cache, pos = R.extend(rs[pos:t], cache), t
                sn[i][t] = snapshot(cache, offload=True)
        fin[i] = R.extend(rs[pos:int(meta.T1.values[i])], cache) if int(meta.T1.values[i]) > pos else cache
    gen = torch.Generator(device="cpu").manual_seed(0)
    for lo in R.lora:
        lo.B.data.copy_(torch.randn(lo.B.shape, generator=gen) * 1e-3)
    worst = {}
    with torch.no_grad():
        for on in (False, True):
            for t in sorted(groups_)[:6] + [None]:
                its = [(fin[int(d["tri"][r])], sn[int(d["tri"][r])][t]) for r in groups_[t][0]] if t is not None else [(fin[int(i)], None) for i in rows_]
                hb = R.branch_batch(its, adapter=on)
                hs = torch.stack([R.branch(rebuild(f, s_, dev) if s_ is not None else f, adapter=on, fresh=s_ is not None) for f, s_ in its])
                worst[on] = max(worst.get(on, 0.0), float(((hb - hs).norm(dim=1) / hs.norm(dim=1)).max()))
    for lo in R.lora:
        lo.B.data.zero_()
    print(f"[check] batched vs single cue reads ({'float32' if args.check_fp32 else 'bfloat16'}), max relative difference: adapter off "
          f"{worst[False]:.2e}, adapter on (random add-on) {worst[True]:.2e}", flush=True)
    if args.check_fp32:
        assert max(worst.values()) < 1e-3
        return
    assert max(worst.values()) < args.batch_tol
    # (2) losses: the GPU pass with the adapter off (references recomputed) against the same losses from saved states
    ro0 = Readout(r0["params"]).to(dev)
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    for refs_mode in ("adapted", "frozen"):
        ps = Pass(d, R, tries, refs_mode, *stats)
        for p in probs:
            recs, _ = ps.run(p, ro_on=ro0, ro_off=ro0, grad=False)
            gpu_off = {r: lo for r, _, _, lo in recs}
            gpu_on = {r: lo for r, _, lo, _ in recs}
            cpu = {}
            for sc, cnt, tgt, u, _, rr in saved_problem_terms(d, p):
                with torch.no_grad():
                    lo = F.cross_entropy(Readout(r0["params"]).logits(sc, cnt, u), tgt, reduction="none")
                cpu.update({int(r): float(x) for r, x in zip(rr, lo)})
            ks = sorted(cpu)
            a, b = np.array([gpu_off[k] for k in ks]), np.array([cpu[k] for k in ks])
            print(f"[check] refs {refs_mode}, problem {p}: {len(ks)} points; adapter-off loss GPU pass vs saved states: mean "
                  f"{a.mean():.4f} vs {b.mean():.4f}, mean |difference| {np.abs(a - b).mean():.4f}, correlation "
                  f"{np.corrcoef(a, b)[0, 1]:.4f}; on vs off at initialization max |difference| "
                  f"{max(abs(gpu_on[k] - gpu_off[k]) for k in ks):.1e}", flush=True)


# ---------------------------------------------------------------- mode train (torchrun)
def mode_train(args):
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lrank)
    dev = f"cuda:{lrank}"
    say = (lambda *a: print(*a, flush=True)) if rank == 0 else (lambda *a: None)
    torch.manual_seed(args.seed)  # every rank starts the add-on from the same numbers
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    R = Reader(r=args.rank, alpha=args.rank, dev=dev)
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    ro, ro0 = Readout(r0["params"]).to(dev), Readout(r0["params"]).to(dev)
    aux = AuxPredictor(len(stats[0]), args.aux_rank, stats[0], stats[1]).to(dev) if args.aux_k > 0 else None
    aux_p = list(aux.parameters()) if aux is not None else []
    params = R.params() + list(ro.parameters()) + aux_p
    if ddp:  # identical starting numbers on every GPU
        for q in params:
            dist.broadcast(q.data, 0)
    opt = torch.optim.AdamW([{"params": R.params() + aux_p, "lr": args.lr}, {"params": list(ro.parameters()), "lr": args.readout_lr}], weight_decay=0.0)
    split_of = {p: meta.split.values[d["struct"][p][0][0]] for p in d["struct"]}
    train_p = sorted(p for p in d["struct"] if split_of[p] == "train")
    val_p = sorted(p for p in d["struct"] if split_of[p] != "train")
    val_eval = sorted(np.random.default_rng(1234).choice(val_p, size=min(args.eval_problems, len(val_p)), replace=False).tolist())
    trn_eval = sorted(np.random.default_rng(4321).choice(train_p, size=min(args.fit_problems, len(train_p)), replace=False).tolist())
    norm = float(np.mean([sum(int(isl.sum()) for _, isl in d["struct"][p][1].values()) for p in train_p]))
    marks = plant_marks(d, args.plant, args.plant_acc) if args.plant > 0 else {}
    tries = load_tries(sorted(set(meta.prompt_id.values[np.isin(d["pcode"], train_p + val_eval)])), set(meta.source.values))
    samples = {"checking": val_eval, "training (fit check)": trn_eval}
    ps = Pass(d, R, tries, args.refs, *stats, marks=marks, beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary,
              aux=aux, aux_k=args.aux_k, aux_w=args.aux_w)
    ps.force_td = args.force_td
    per_pass = math.ceil(len(train_p) / world)
    size_of = {p: int(meta.T1.values[d["struct"][p][0]].sum()) for p in train_p}

    def pass_groups(pas):
        """the updates of one pass: problems sorted by text length (random ties) and cut into groups of `world`, the groups in
        random order, so the GPUs of one update read texts of similar length and few wait for the slowest (efficiency only)."""
        r_ = np.random.default_rng(args.seed * 1000 + pas)
        srt = sorted(r_.permutation(train_p).tolist(), key=lambda q: size_of[q])
        grp = [srt[j:j + world] for j in range(0, len(srt), world)]
        return [grp[j] for j in r_.permutation(len(grp))]
    max_updates = args.passes * per_pass if args.max_updates <= 0 else args.max_updates
    say(f"[train] world {world}; {len(train_p)} training problems ({per_pass} updates per pass, {max_updates} updates); "
        f"{len(val_p)} checking problems ({len(val_eval)} in the checking sample, {len(trn_eval)} training problems in the fit check); norm {norm:.2f} loss points per problem; "
        f"{len(R.lora)} adapted matrices, {sum(p.numel() for p in R.params()) / 1e6:.1f}M add-on numbers; refs {args.refs}; "
        f"marked tries {len(marks)}")
    # ---- resume
    ck, state = out / "checkpoint.pt", {"update": 0, "log": {"updates": [], "evals": []}, "best": None}
    if ck.exists():
        c = torch.load(ck, weights_only=False, map_location=dev)
        for lo, (a, b) in zip(R.lora, c["lora"]):
            lo.A.data.copy_(a), lo.B.data.copy_(b)
        ro.p.data.copy_(c["readout"])
        if aux is not None:
            aux.load_state_dict(c["aux"])
        opt.load_state_dict(c["opt"])
        state = c["state"]
        say(f"[train] resumed at update {state['update']}")

    def save(path, extra=None):
        if rank == 0:
            tmp = path.with_suffix(".tmp")
            torch.save({"lora": [(lo.A.detach().cpu(), lo.B.detach().cpu()) for lo in R.lora], "readout": ro.p.detach().cpu(),
                        "aux": {k: v.detach().cpu() for k, v in aux.state_dict().items()} if aux is not None else None,
                        "opt": opt.state_dict(), "state": state, "args": vars(args), **(extra or {})}, tmp)
            tmp.rename(path)

    def evaluate(upd):
        """paired on/off losses per point on the fixed checking sample and the fixed training sample (fit check); the
        adapter-off losses are computed at the first evaluation and kept."""
        allres = {"update": upd}
        for sname, plist in samples.items():
            mine = plist[rank::world]
            need_off = not state.get("off_done", {}).get(sname, False)
            recs = []
            for p in mine:
                r_, _ = ps.run(p, ro_on=ro, ro_off=ro0 if need_off else None, grad=False)
                recs += [(p,) + x for x in r_]
            allr = [None] * world
            if ddp:
                dist.all_gather_object(allr, recs)
            else:
                allr = [recs]
            state.setdefault("off_done", {})[sname] = True
            if rank != 0:
                continue
            recs = [x for part in allr for x in part]
            if need_off:
                state.setdefault("off", {})[sname] = {x[1]: x[4] for x in recs}
            prob = np.array([x[0] for x in recs])
            rows = np.array([x[1] for x in recs])
            b = np.array([x[2] for x in recs])
            lon = np.array([x[3] for x in recs])
            loff = np.array([state["off"][sname][r] for r in rows])
            ups, pidx = np.unique(prob, return_inverse=True)
            Bt = np.random.default_rng(0).integers(len(ups), size=(1000, len(ups)))

            def paired(sel):
                dd = (lon - loff)[sel]
                s_ = np.bincount(pidx[sel], weights=dd, minlength=len(ups))
                c_ = np.bincount(pidx[sel], minlength=len(ups)).astype(float)
                m_ = s_[Bt].sum(1) / np.maximum(c_[Bt].sum(1), 1)
                return {"on": round(float(lon[sel].mean()), 4), "off": round(float(loff[sel].mean()), 4), "on minus off": round(float(dd.mean()), 4),
                        "ci95": [round(float(np.percentile(m_, 2.5)), 4), round(float(np.percentile(m_, 97.5)), 4)], "points": int(sel.sum())}
            res = {"all": paired(np.ones(len(rows), bool)), **{BINS[k]: paired(b == k) for k in range(3) if (b == k).any()}}
            if marks:
                mk = np.array([int(d["tri"][r]) in marks for r in rows])
                for nm, sel in (("marked, far", mk & (b == 2)), ("unmarked, far", ~mk & (b == 2)), ("marked", mk), ("unmarked", ~mk)):
                    if sel.any():
                        res[nm] = paired(sel)
            np.savez(out / f"points_{sname.split()[0]}_{upd}.npz", prob=prob, rows=rows, bins=b, on=lon, off=loff)
            allres[sname] = res
            say(f"[eval] update {upd} | {sname}: {json.dumps(res)}")
        return allres if rank == 0 else None

    t_start, win = time.time(), []
    torch.cuda.reset_peak_memory_stats()
    while state["update"] < max_updates:
        upd = state["update"]
        pas, k = divmod(upd, per_pass)
        grp = pass_groups(pas)[k]
        if args.largest and upd == 0:
            grp = sorted(train_p, key=lambda q: -size_of[q])[:world]
        p = grp[rank % len(grp)]
        t0 = time.time()
        opt.zero_grad(set_to_none=True)
        recs, toks = ps.run(p, ro_on=ro, grad=True, norm=norm)
        for q in params:
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            if ddp:
                dist.all_reduce(q.grad)
                q.grad /= world
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        torch.cuda.synchronize()
        lon = np.array([x[2] for x in recs])
        st = torch.tensor([lon.sum(), ps.aux_sum, len(lon), toks, time.time() - t0, ps.aux_n], device=dev, dtype=torch.float64)
        if ddp:
            dist.all_reduce(st)
        state["update"] = upd + 1
        rec = {"update": upd + 1, "on": float(st[0] / st[2]), "points": int(st[2]), "tokens": int(st[3]),
               "sec": round(time.time() - t0, 2), "grad_norm": round(float(gn), 3), "aux": float(st[1] / max(float(st[5]), 1.0)), "aux_points": int(st[5]), "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        state["log"]["updates"].append(rec)
        win.append(rec)
        if (upd + 1) % args.log_every == 0 or upd == 0:
            say(f"[train] update {upd + 1} (pass {pas + 1}): training loss {np.mean([x['on'] for x in win]):.4f} | "
                f"{np.mean([x['sec'] for x in win]):.1f} s/update | {np.sum([x['tokens'] for x in win]) / max(np.sum([x['sec'] for x in win]), 1e-9):.0f} "
                f"prefix tokens/s (all GPUs) | grad norm {np.mean([x['grad_norm'] for x in win]):.3f} | peak {rec['peak_gb']} GB | "
                f"readout {[round(float(x), 3) for x in ro.p.detach()]}" + (f" | separate-output loss {np.mean([x['aux'] for x in win]):.4f}" if aux is not None else ""))
            win = []
        if (upd + 1) % args.eval_every == 0 or state["update"] == max_updates:
            res = evaluate(upd + 1)
            if rank == 0:
                state["log"]["evals"].append(res)
                if state["best"] is None or res["checking"]["all"]["on"] < state["best"]["loss"]:
                    state["best"] = {"update": upd + 1, "loss": res["checking"]["all"]["on"]}
                    save(out / "best.pt")
        if (upd + 1) % args.ckpt_every == 0 or state["update"] == max_updates:
            save(ck)
            if rank == 0:
                (out / "log.json").write_text(json.dumps(state["log"], indent=1))
        if ddp:
            dist.barrier()
    say(f"[train] done: {state['update']} updates; this run {round((time.time() - t_start) / 60, 1)} min; best {state['best']}")
    if ddp:
        dist.destroy_process_group()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["readout", "check", "train"])
    ap.add_argument("cache"), ap.add_argument("out")
    ap.add_argument("--readout0", default=None)
    ap.add_argument("--refs", choices=["adapted", "frozen"], default="adapted")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--readout-lr", type=float, default=1e-3)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--max-updates", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-problems", type=int, default=200)
    ap.add_argument("--fit-problems", type=int, default=100)
    ap.add_argument("--largest", action="store_true")  # smoke only
    ap.add_argument("--force-td", action="store_true")  # smoke only
    ap.add_argument("--ckpt-every", type=int, default=10)  # requeue preemptions are frequent
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--plant", type=float, default=0.0)
    ap.add_argument("--spr-beta", type=float, default=0.0)  # > 0: the SPR-inspired arm (anchored multi-step self-prediction)
    ap.add_argument("--spr-k", type=int, default=5)
    ap.add_argument("--spr-boundary", choices=["full", "one"], default="full")  # one: no later forecast -> weight 1 (approved fix)
    ap.add_argument("--aux-k", type=int, default=0)  # > 0: separate-output arm, predicts the forecast this many positions later
    ap.add_argument("--aux-w", type=float, default=1.0)
    ap.add_argument("--aux-rank", type=int, default=16)
    ap.add_argument("--plant-acc", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="smoke")
    ap.add_argument("--check-tol", type=float, default=0.05)
    ap.add_argument("--check-fp32", action="store_true")
    ap.add_argument("--batch-tol", type=float, default=0.03)
    args = ap.parse_args()
    {"readout": mode_readout, "check": mode_check, "train": mode_train}[args.mode](args)


if __name__ == "__main__":
    main()
