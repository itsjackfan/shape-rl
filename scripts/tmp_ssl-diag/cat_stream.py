"""State-stream adapter arm (Kaden, 2026-11-23: "Yes, go ahead as recommended." Loss: the SPR loss with the fixed end weight,
seed 1, compared against the fixed SPR seed-1 arm; build: gradient through the whole try, the state-stream adapter on the
same layers and matrices as the cue adapter, with a gradient smoke test against a plain single-graph read before launch).
Source of the idea: Monea et al., "The State-Prediction Separation Hypothesis" (arXiv 2607.01218); this is our adaptation for
a frozen model, see plan_checks/state_stream_design_2026-11-20.md.
In the main and SPR arms (cat_adapter.py) the try's text is read by the released model without gradient and only the cue
tokens carry the adapter: training changes how the stored state is READ, never what the try STORES. Here a second rank-16
add-on, the state-stream adapter, is on while the text is read (--stream-prompt 1: the prompt too), and the cue losses reach
it through the stored state:
  sweep 1 (forward order, as cat_adapter.py): each try is read once in 256-token chunks with the state-stream adapter on and
    no gradient, with a snapshot at every chunk boundary; every cue read (positions and references) takes gradients with
    respect to the stored state it reads: the recurrent and convolution states of the 24 recurrent layers (snapshot copies
    made leaves) and the keys and values of the 8 attention layers (the final cache's tensors made leaves; their gradients
    are summed in float32 buffers); the per-position state gradients wait in pinned CPU memory;
  sweep 2 (per try, from the last chunk to the first): each chunk is re-read from its snapshot with the state-stream adapter
    on and gradient, and back-propagates the gradient at its end (from the later chunks and the cue read there) and the
    summed key / value gradients of its own positions; this yields the gradient at its start and adds key / value gradients
    for earlier positions. This is exact back-propagation through the whole try with the memory of one chunk.
The cue adapter, the readout, the loss (cat_adapter.Pass, SPR branch), the data order and the evaluation are those of
cat_adapter.py. The cue matrices are created first and the state-stream matrices after, so a seed gives the cue adapter the
same starting numbers as the comparator.
Modes:
  gradcheck CACHE OUT   (GPU, 1) gradients of the full SPR loss on a training problem with short tries, two-sweep path vs a
                        plain single-graph path (every prefix re-read with gradient in one forward), per parameter group,
                        with a random non-zero add-on; repeat noise of each path
  train CACHE OUT       (GPU, torchrun) as cat_adapter.py train, plus the state-stream adapter (--no-stream: parity runs)
  extract comp|old CK OUT  (GPU, torchrun) test-set states as cat_adapter_eval.py extract: on = state-stream adapter on the
                        text and cue adapter on the cue; off = both off; score with cat_adapter_eval.py score
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys

if os.environ.get("FLA_DIR"):  # fast kernels for the 24 recurrent layers; before transformers loads
    sys.path.insert(0, os.environ["FLA_DIR"])
import argparse
import copy
import json
import math
import resource
import time
import types
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from anscat_common import load_tries
from cat_adapter import (BINS, STEP, LoRALinear, Pass, Reader, Readout, _assign_conv, _assign_recurrent, dist_bin, group_terms,
                         plant_marks, pool, snapshot, std_refs)


def pin(v):
    """a GPU tensor -> pinned CPU copy, queued on the same stream (as cat_adapter.snapshot)."""
    b = torch.empty(v.shape, dtype=v.dtype, device="cpu", pin_memory=True)
    return b.copy_(v, non_blocking=True)


def patch(layer):
    layer.update_recurrent_state = types.MethodType(_assign_recurrent, layer)
    layer.update_conv_state = types.MethodType(_assign_conv, layer)


def _assign_conv_replay(self, conv_states, state_idx=0, conv_kernel_size=None, **kw):
    """_assign_conv for sweep 2, where the layer is marked record_past (see patch_replay)."""
    assert self.has_previous_state[state_idx]
    full = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
    self.conv_states[state_idx] = full[..., -self.conv_kernel_size[state_idx]:]
    return full


def patch_replay(layer):
    """a chunk re-read with gradient may be ONE token long (T1 = 1 more than a multiple of 256; review 2026-11-23): the model's
    one-token path updates the convolution state in place and uses a recurrence kernel without a backward. record_past sends
    the convolution through update_conv_state (assigned here, out of place), and the module-level recurrence is replaced by
    the chunked rule while gradients are on (below)."""
    layer.record_past = True
    layer.update_recurrent_state = types.MethodType(_assign_recurrent, layer)
    layer.update_conv_state = types.MethodType(_assign_conv_replay, layer)


import transformers.models.qwen3_5.modeling_qwen3_5 as _mq  # noqa: E402  (after FLA_DIR is on the path)

_recurrent_rule = _mq.torch_recurrent_gated_delta_rule


def _recurrent_or_chunk(*a, **kw):
    return (_mq.torch_chunk_gated_delta_rule if torch.is_grad_enabled() else _recurrent_rule)(*a, **kw)


_mq.torch_recurrent_gated_delta_rule = _recurrent_or_chunk


# ---------------------------------------------------------------- model with the two add-ons
class StreamLoRALinear(LoRALinear):
    """LoRALinear plus the state-stream add-on (As, Bs). on: False, True (the cue adapter), "stream", "both"."""

    def forward(self, x):
        y = self.base(x)
        if self.on is True or self.on == "both":
            y = y + ((x.float() @ self.A.T) @ self.B.T * self.s).to(y.dtype)
        if self.on in ("stream", "both"):
            y = y + ((x.float() @ self.As.T) @ self.Bs.T * self.ss).to(y.dtype)
        return y


class StreamReader(Reader):
    def __init__(self, r=16, alpha=16, stream_rank=16, dtype=torch.bfloat16, dev="cuda", stream=True):
        super().__init__(r=r, alpha=alpha, dtype=dtype, dev=dev)  # the cue matrices first (same starting numbers per seed)
        self.has_stream = stream
        if stream:
            for lo in self.lora:  # then the state-stream matrices: standard start, Bs = 0, so the text is read as released
                lo.__class__ = StreamLoRALinear
                w = lo.base.weight
                lo.As = nn.Parameter(torch.empty(stream_rank, lo.base.in_features, device=w.device, dtype=torch.float32))
                lo.Bs = nn.Parameter(torch.zeros(lo.base.out_features, stream_rank, device=w.device, dtype=torch.float32))
                nn.init.kaiming_uniform_(lo.As, a=math.sqrt(5))
                lo.ss = 1.0  # alpha = rank, as the cue adapter

    def stream_params(self):
        return [p for lo in self.lora for p in (lo.As, lo.Bs)] if self.has_stream else []

    def set_on(self, on):
        for lo in self.lora:
            lo.on = on

    @torch.no_grad()
    def extend(self, ids, cache, stream=False):
        self.set_on("stream" if stream else False)
        out = self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache, use_cache=True, logits_to_keep=1)
        self.set_on(False)
        return out.past_key_values

    def batched_cache(self, items, leaves=None):
        """as Reader.batched_cache; leaves (a list with one list per item): an item's snapshot states are copied to the GPU as
        leaves that take gradients, recorded as (layer, convolution leaf, recurrent leaf). An item without a snapshot uses its
        final cache's tensors (made leaves beforehand when its gradient is wanted)."""
        tpl = items[0][0]
        att = [k for k, layer in enumerate(tpl.layers) if not hasattr(layer, "recurrent_states")]
        lens = [int(f.layers[att[0]].keys.shape[-2]) if s_ is None else s_[att[0]][1] for f, s_ in items]
        m, Lmax = len(items), max(lens)
        c = copy.copy(tpl)
        c.layers = []
        for k, layer in enumerate(tpl.layers):
            l2 = copy.copy(layer)
            if hasattr(layer, "recurrent_states"):
                convs, recs = [], []
                for n, (f, s_) in enumerate(items):
                    if s_ is None:
                        cv, rc = f.layers[k].conv_states[0], f.layers[k].recurrent_states[0]
                    else:
                        cv, rc = s_[k][1][0].to(self.dev, non_blocking=True), s_[k][2][0].to(self.dev, non_blocking=True)
                        if leaves is not None:
                            cv, rc = cv.requires_grad_(), rc.requires_grad_()
                            leaves[n].append((k, cv, rc))
                    convs.append(cv), recs.append(rc)
                l2.conv_states, l2.recurrent_states = {0: torch.cat(convs, 0)}, {0: torch.cat(recs, 0)}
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

    def branch_batch(self, items, adapter=True, leaves=None):
        """the cue read at several prefixes in one forward -> [m, D] (as Reader.branch_batch, with snapshot leaves)."""
        c, lens, Lmax = self.batched_cache(items, leaves)
        for layer in c.layers:
            if hasattr(layer, "recurrent_states"):
                patch(layer)
        m, nc = len(items), self.cue.shape[1]
        am = torch.ones(m, Lmax + nc, dtype=torch.long, device=self.dev)
        for i, L in enumerate(lens):
            am[i, :Lmax - L] = 0
        pos = torch.tensor(lens, device=self.dev)[:, None] + torch.arange(nc, device=self.dev)[None]
        self.set_on(adapter)
        self.model(input_ids=self.cue.expand(m, -1), attention_mask=am, position_ids=pos, past_key_values=c, use_cache=True, logits_to_keep=1)
        self.set_on(False)
        return self.cap["h"][:, -1].float()

    def chunk_grad(self, final, snap, ids, g_end, kvb, L0, L1):
        """one chunk of sweep 2: re-read ids from the state after L0 tokens (snap; None = the empty state, i.e. the prompt) with
        the state-stream adapter on and gradient; back-propagate g_end {layer: (convolution, recurrent) gradients after L1
        tokens} and the summed key / value gradients kvb {layer: (keys, values) float32 buffers} of positions L0..L1-1. The
        key / value gradients of earlier positions reach the buffers through the final cache's leaves. -> {layer: gradients
        after L0 tokens} (None for the prompt)."""
        leaves = []
        if snap is None:
            c = None
        else:
            c = copy.copy(final)
            c.layers = []
            for k, (layer, s_) in enumerate(zip(final.layers, snap)):
                l2 = copy.copy(layer)
                if s_[0] == "lin":
                    cv = s_[1][0].to(self.dev, non_blocking=True).requires_grad_()
                    rc = s_[2][0].to(self.dev, non_blocking=True).requires_grad_()
                    l2.conv_states, l2.recurrent_states = {0: cv}, {0: rc}
                    l2.has_previous_state, l2.is_conv_states_initialized = dict(layer.has_previous_state), dict(layer.is_conv_states_initialized)
                    l2.is_recurrent_states_initialized = dict(layer.is_recurrent_states_initialized)
                    patch_replay(l2)
                    leaves.append((k, cv, rc))
                else:
                    assert s_[1] == L0
                    l2.keys, l2.values = layer.keys[..., :L0, :], layer.values[..., :L0, :]  # views of the leaves
                c.layers.append(l2)
        self.set_on("stream")
        with torch.enable_grad():
            c = self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=c, use_cache=True, logits_to_keep=1).past_key_values
        self.set_on(False)
        outs, grads = [], []
        for k, layer in enumerate(c.layers):
            if hasattr(layer, "recurrent_states"):
                outs += [layer.conv_states[0], layer.recurrent_states[0]]
                grads += [g_end[k][0].to(layer.conv_states[0].dtype), g_end[k][1].to(layer.recurrent_states[0].dtype)]
            else:
                assert layer.keys.shape[-2] == L1
                outs += [layer.keys[..., L0:, :], layer.values[..., L0:, :]]
                grads += [kvb[k][0][..., L0:L1, :].to(layer.keys.dtype), kvb[k][1][..., L0:L1, :].to(layer.values.dtype)]
        torch.autograd.backward(outs, grads)
        if snap is None:
            return None
        return {k: (cv.grad if cv.grad is not None else torch.zeros_like(cv), rc.grad if rc.grad is not None else torch.zeros_like(rc))
                for k, cv, rc in leaves}


# ---------------------------------------------------------------- the problem pass
class StreamPass(Pass):
    def __init__(self, *a, stream_prompt=True, stream_cue=False, ref=False, drift=False, **kw):
        super().__init__(*a, **kw)
        assert self.aux is None, "the separate-output arm is a different arm"
        self.stream_prompt, self.ref, self.drift = stream_prompt, ref, drift
        self.cue_mode = "both" if stream_cue else True
        self.drift_rec = None
        self.prof = None  # a dict: seconds per phase are added to it (profile mode)

    def _tick(self, name):
        if self.prof is not None:
            torch.cuda.synchronize()
            t_ = time.time()
            if name is not None:
                self.prof[name] = self.prof.get(name, 0.0) + t_ - self._t0
            self._t0 = t_

    def read(self, pr, rs, T1, stream, snap=True):
        """one try's text, the prompt and then 256-token chunks up to T1, with the state-stream adapter (stream) -> final cache,
        {t: snapshot after t response tokens} at every chunk boundary (t = 0: after the prompt; none if not snap)."""
        R = self.R
        cache = R.extend(pr, None, stream=stream and self.stream_prompt)
        snaps = {0: snapshot(cache, offload=True)} if snap else {}
        for b in range(STEP, T1, STEP):
            cache = R.extend(rs[b - STEP:b], cache, stream=stream)
            if snap:
                snaps[b] = snapshot(cache, offload=True)
        cache = R.extend(rs[(T1 - 1) // STEP * STEP:T1], cache, stream=stream)
        return cache, snaps

    def read_grad(self, pr, rs_t, grad=True):
        """the plain single-graph path (gradient check only): the prompt in one forward, then rs_t in one forward, or in the
        same 256-token chunks as read() inside one graph (self.ref_chunked); gradient on if grad; no snapshots, no sweeps."""
        R = self.R
        chunked = getattr(self, "ref_chunked", False)
        R.set_on("stream" if self.stream_prompt else False)
        with torch.set_grad_enabled(grad and self.stream_prompt):
            c = R.model(input_ids=torch.tensor([pr], device=R.dev), use_cache=True, logits_to_keep=1).past_key_values
        for layer in c.layers:
            if hasattr(layer, "recurrent_states"):
                (patch_replay if chunked else patch)(layer)
        R.set_on("stream")
        step = STEP if chunked else len(rs_t)
        with torch.set_grad_enabled(grad):
            for b in range(0, len(rs_t), step):
                c = R.model(input_ids=torch.tensor([rs_t[b:b + step]], device=R.dev), past_key_values=c, use_cache=True, logits_to_keep=1).past_key_values
        R.set_on(False)
        for layer in c.layers:  # the cue read patches its own copies (cat_adapter._assign_conv expects record_past off)
            if hasattr(layer, "recurrent_states"):
                layer.record_past = False
        return c

    def vjp(self, pr, rs_t, gh):
        """gradient check: send gh (the loss gradient at one cue state) back through a fresh single-graph read of the text and
        the cue read, one try at a time (exact by the chain rule; keeps one graph alive)."""
        h = self.R.branch_batch([(self.read_grad(pr, rs_t), None)], adapter=self.cue_mode)[0]
        (h * gh).sum().backward()

    def leafify(self, final):
        """the final cache's tensors become leaves: recurrent and convolution states (their gradient comes from the reference
        read) and keys and values (gradients summed in float32 buffers by a hook after every backward) -> buffers."""
        kvb = {}
        for k, layer in enumerate(final.layers):
            if hasattr(layer, "recurrent_states"):
                layer.conv_states[0] = layer.conv_states[0].detach().requires_grad_()
                layer.recurrent_states[0] = layer.recurrent_states[0].detach().requires_grad_()
            else:
                bufs = []
                for nm in ("keys", "values"):
                    t_ = getattr(layer, nm).detach().requires_grad_()
                    buf = torch.zeros(t_.shape, dtype=torch.float32, device=t_.device)

                    def hook(x, buf=buf):
                        buf.add_(x.grad)
                        x.grad = None
                    t_.register_post_accumulate_grad_hook(hook)
                    setattr(layer, nm, t_)
                    bufs.append(buf)
                kvb[k] = tuple(bufs)
        return kvb

    def sweep(self, final, snaps, gcue, kvb, pr, rs, T1):
        """sweep 2 for one try: chunks from the last to the first."""
        R = self.R
        plen = len(pr)
        g = {}
        for k, layer in enumerate(final.layers):  # the gradient after T1 tokens: from the reference read
            if hasattr(layer, "recurrent_states"):
                cv, rc = layer.conv_states[0], layer.recurrent_states[0]
                g[k] = (cv.grad if cv.grad is not None else torch.zeros_like(cv), rc.grad if rc.grad is not None else torch.zeros_like(rc))
        bounds = sorted(snaps)
        for s, e in reversed(list(zip(bounds, bounds[1:] + [T1]))):
            g = R.chunk_grad(final, snaps[s], rs[s:e], g, kvb, plen + s, plen + e)
            if s in gcue:
                g = {k: (a + gcue[s][k][0].to(R.dev, non_blocking=True), b + gcue[s][k][1].to(R.dev, non_blocking=True))
                     if k in gcue[s] else (a, b) for k, (a, b) in g.items()}
        if self.stream_prompt:
            R.chunk_grad(final, None, pr, g, kvb, 0, plen)

    def run(self, p, ro_on, ro_off=None, grad=False, norm=1.0, want_on=True):
        """as cat_adapter.Pass.run, with the state-stream reads and the two sweeps -> per-point records, prefix tokens."""
        d, R = self.d, self.R
        meta = d["meta"]
        rows, groups = d["struct"][p]
        dev = R.dev
        cats = torch.tensor(pd.factorize(meta.cat.values[rows])[0], device=dev)
        pos_of = {int(r): i for i, r in enumerate(rows)}
        want_off = ro_off is not None
        stream = R.has_stream
        sg = grad and want_on and stream and not self.ref  # gradient through the stored state by the two sweeps
        self._tick(None)
        toks, txt, fin_on, sn_on, fin_off, sn_off, kvb, gcue = 0, {}, {}, {}, {}, {}, {}, {}
        for i in rows:
            i = int(i)
            pr, rs = self.ids(i)
            T1 = int(meta.T1.values[i])
            assert T1 > 0
            txt[i] = (pr, rs, T1)
            if want_on:
                fin_on[i], sn_on[i] = self.read(pr, rs, T1, stream)
            if want_off:
                if stream or not want_on:
                    fin_off[i], sn_off[i] = self.read(pr, rs, T1, False)
                else:
                    fin_off[i], sn_off[i] = fin_on[i], sn_on[i]
            if sg:
                kvb[i], gcue[i] = self.leafify(fin_on[i]), {}
            toks += len(pr) + T1
        if grad and stream and self.drift:  # monitor: cue state after T1 tokens, cue adapter off, state-stream read vs released read
            i0 = int(rows[0])
            with torch.no_grad():
                plain, _ = self.read(*txt[i0], False, snap=False)
                h_p = R.branch_batch([(plain, None)], adapter=False)[0]
                h_s = R.branch_batch([(fin_on[i0], None)], adapter=False)[0]
            self.drift_rec = (float((h_s - h_p).norm() / h_p.norm()), float(F.cosine_similarity(h_s, h_p, dim=0)))
            del plain
        A_graph = None
        if self.refs_mode == "adapted":
            if want_on:
                if self.ref and grad:  # gradient check: values from fresh reads; the gradient goes back by vjp at the end
                    with torch.no_grad():
                        Aon = R.branch_batch([(self.read_grad(txt[int(i)][0], txt[int(i)][1][:txt[int(i)][2]], grad=False), None)
                                              for i in rows], adapter=self.cue_mode)
                    Aon = Aon.detach().requires_grad_(True)
                else:
                    items = [(fin_on[int(i)], None) for i in rows]
                    with torch.set_grad_enabled(grad):
                        Aon = R.branch_batch(items, adapter=self.cue_mode)
                    if grad:
                        A_graph, Aon = Aon, Aon.detach().requires_grad_(True)
                    del items
            if want_off:
                with torch.no_grad():
                    Aoff = R.branch_batch([(fin_off[int(i)], None) for i in rows], adapter=False)
        else:
            assert not stream, "frozen references and a state-stream adapter are not one arm"
            Aon = Aoff = torch.tensor(d["S"][d["t1_row"][rows]].astype(np.float32), device=dev)
        self._tick("read the tries (and the drift monitor)")
        refs_on = std_refs(Aon, self.amu, self.asd) if want_on else None
        refs_off = std_refs(Aoff, self.amu, self.asd) if want_off else None
        recs = []
        self.aux_sum, self.aux_n = 0.0, 0
        td = grad and want_on and (self.beta > 0 or self.force_td)  # the SPR loss, as cat_adapter.Pass.run
        nxt = {}
        for t in sorted(groups, reverse=td):
            assert t % STEP == 0
            g, isl = groups[t]
            tries_t = [int(d["tri"][r]) for r in g]
            own = torch.tensor([pos_of[j] for j in tries_t], device=dev)
            isl_t = torch.tensor(isl, device=dev)
            leaves = Hleaf = None
            if want_on:
                if self.ref and grad:  # gradient check: values from fresh reads; the gradient goes back by vjp below
                    with torch.no_grad():
                        Hleaf = R.branch_batch([(self.read_grad(txt[j][0], txt[j][1][:t], grad=False), None) for j in tries_t],
                                               adapter=self.cue_mode).requires_grad_(True)
                    Hon = torch.where(isl_t[:, None], Hleaf, Hleaf.detach())
                else:
                    items = [(fin_on[j], sn_on[j][t]) for j in tries_t]
                    leaves = [[] for _ in tries_t] if sg else None
                    with torch.set_grad_enabled(grad):
                        Hon = R.branch_batch(items, adapter=self.cue_mode, leaves=leaves)
                        Hon = torch.where(isl_t[:, None], Hon, Hon.detach())  # tries past their own answer: no gradient
                    del items
            if want_off:
                with torch.no_grad():
                    Hoff = R.branch_batch([(fin_off[j], sn_off[j][t]) for j in tries_t], adapter=False)
            lon = loff = None
            if grad and want_on and Aon.requires_grad:  # each position's backward frees the graph it used
                refs_on = std_refs(Aon, self.amu, self.asd)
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
                lo_td = -(Ws * (Gs * logp.masked_fill(Gs == 0, 0.0)).sum(1))[isl_t]
                (lo_td.sum() / norm).backward()
                lon = F.cross_entropy(lg[isl_t].detach(), tgt[isl_t], reduction="none")
            elif want_on:
                with torch.set_grad_enabled(grad):
                    sc, cnt, tgt, u = group_terms(Hon, own, isl_t, t, refs_on, cats, self.xmu, self.xsd)
                    lon = F.cross_entropy(ro_on.logits(sc, cnt, u), tgt, reduction="none")
                    if grad:
                        (lon.sum() / norm).backward()
            if Hleaf is not None and Hleaf.grad is not None:
                for n, j in enumerate(tries_t):
                    if bool(isl[n]):
                        self.vjp(txt[j][0], txt[j][1][:t], Hleaf.grad[n])
            if leaves is not None:  # the state gradients at t wait in pinned CPU memory for sweep 2
                for n, j in enumerate(tries_t):
                    gg = {k: (pin(cv.grad), pin(rc.grad)) for k, cv, rc in leaves[n] if cv.grad is not None and rc.grad is not None}
                    if gg:
                        gcue[j][t] = gg
                del leaves
            if want_off:
                with torch.no_grad():
                    sc, cnt, tgt, u = group_terms(Hoff, own, isl_t, t, refs_off, cats, self.xmu, self.xsd)
                    loff = F.cross_entropy(ro_off.logits(sc, cnt, u), tgt, reduction="none")
            bins = dist_bin(d["first"][d["tri"][g[isl]]] - t)
            for k, r in enumerate(g[isl]):
                recs.append((int(r), int(bins[k]), float(lon[k].detach()) if lon is not None else np.nan, float(loff[k]) if loff is not None else np.nan))
        if A_graph is not None and Aon.grad is not None:
            A_graph.backward(Aon.grad)
        if self.ref and grad and want_on and self.refs_mode == "adapted" and Aon.grad is not None:
            for n, i in enumerate(rows):
                i = int(i)
                self.vjp(txt[i][0], txt[i][1][:txt[i][2]], Aon.grad[n])
        self._tick("cue reads, losses, backward to the stored state")
        if sg:
            for i in rows:
                i = int(i)
                self.sweep(fin_on[i], sn_on[i], gcue[i], kvb[i], *txt[i])
        self._tick("sweep 2")
        del fin_on, sn_on, fin_off, sn_off, kvb, gcue
        return recs, toks


def sizes(R):
    """|B A| (Frobenius) per adapted matrix, median and max, for the cue adapter and the state-stream adapter."""
    out = {}
    with torch.no_grad():
        for nm, (a, b) in {"cue": ("A", "B"), "stream": ("As", "Bs")}.items():
            if nm == "stream" and not R.has_stream:
                continue
            v = torch.stack([torch.sqrt(torch.clamp(torch.trace((getattr(lo, b).T @ getattr(lo, b)) @ (getattr(lo, a) @ getattr(lo, a).T)), min=0)) for lo in R.lora])
            out[nm] = [round(float(v.median()), 4), round(float(v.max()), 4)]
    return out


# ---------------------------------------------------------------- mode gradcheck (one GPU)
def mode_gradcheck(args):
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    dt = torch.float32 if args.check_fp32 else torch.bfloat16
    torch.manual_seed(args.seed)
    R = StreamReader(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank, dtype=dt)
    dev = R.dev
    gen = torch.Generator(device=dev).manual_seed(11)
    with torch.no_grad():  # a random non-zero add-on, so every factor of both add-ons gets a gradient
        for lo in R.lora:
            lo.B.normal_(0.0, args.check_b, generator=gen)
            lo.Bs.normal_(0.0, args.check_b, generator=gen)
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    ro = Readout(r0["params"]).to(dev)
    # a training problem with short tries and at least 3 positions and 3 kept tries (cross-try centring, references, targets)
    trn = [p for p in d["struct"] if meta.split.values[d["struct"][p][0][0]] == "train"]
    cand = [(int(meta.T1.values[d["struct"][p][0]].sum()), p) for p in trn  # the least text to re-read
            if len(d["struct"][p][0]) >= 3 and len(d["struct"][p][1]) >= 3]
    p = sorted(cand)[args.check_pick][1]
    rows = d["struct"][p][0]
    print(f"[gradcheck] problem {meta.prompt_id.values[rows[0]]}: {len(rows)} kept tries, T1 {sorted(meta.T1.values[rows].tolist())}, "
          f"positions {sorted(d['struct'][p][1])}; dtype {dt}; kernels {'fla' if os.environ.get('FLA_DIR') else 'torch fallback'}", flush=True)
    tries = load_tries([meta.prompt_id.values[rows[0]]], set(meta.source.values))
    groups_ = {"cue": [q for lo in R.lora for q in (lo.A, lo.B)], "stream": R.stream_params(), "readout": list(ro.parameters())}
    allp = [q for v in groups_.values() for q in v]
    norm = float(np.mean([sum(int(isl.sum()) for _, isl in d["struct"][q][1].values()) for q in trn]))

    def grads(ref):
        ps = StreamPass(d, R, tries, "adapted", *stats, beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary,
                        stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue), ref=ref)
        ps.ref_chunked = bool(args.check_chunked)
        for q in allp:
            q.grad = None
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        recs, _ = ps.run(p, ro_on=ro, grad=True, norm=norm)
        sec = time.time() - t0
        out = {nm: torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in v]).double().clone() for nm, v in groups_.items()}
        return out, float(np.mean([x[2] for x in recs])), sec, torch.cuda.max_memory_allocated() / 2**30

    def chunk_test(T1x):
        """sweep 2 on one try cut at T1x tokens, with a proxy loss on two cue reads (after 256 tokens: snapshot; after T1x:
        final cache): two-sweep vs single-graph gradient of the state-stream add-on. T1x = 257 ends in a one-token chunk."""
        i = int(rows[np.argmax(meta.T1.values[rows])])
        ps = StreamPass(d, R, tries, "adapted", *stats, stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue))
        ps.ref_chunked = bool(args.check_chunked)
        pr, rs = ps.ids(i)
        assert len(rs) >= T1x > STEP
        w = torch.randn(2, len(stats[0]), device=dev, generator=gen) / 50
        out = []
        for ref in (False, True):
            for q in allp:
                q.grad = None
            if not ref:
                fin, snaps = ps.read(pr, rs, T1x, True)
                kvb = ps.leafify(fin)
                lv = [[]]
                (R.branch_batch([(fin, snaps[STEP])], adapter=ps.cue_mode, leaves=lv)[0] @ w[0]).backward()
                gc = {STEP: {k: (cv.grad, rc.grad) for k, cv, rc in lv[0]}}
                (R.branch_batch([(fin, None)], adapter=ps.cue_mode)[0] @ w[1]).backward()
                ps.sweep(fin, snaps, gc, kvb, pr, rs, T1x)
                del fin, snaps, kvb, lv, gc
            else:
                (R.branch_batch([(ps.read_grad(pr, rs[:STEP]), None)], adapter=ps.cue_mode)[0] @ w[0]).backward()
                (R.branch_batch([(ps.read_grad(pr, rs[:T1x]), None)], adapter=ps.cue_mode)[0] @ w[1]).backward()
            out.append(torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in groups_["stream"]]).double().clone())
        r_ = {"relative difference": float((out[0] - out[1]).norm() / out[1].norm()), "cosine": float(F.cosine_similarity(out[0], out[1], dim=0)),
              "norm": float(out[1].norm())}
        print(f"[gradcheck] chunk test, one try cut at {T1x} tokens (state-stream add-on): {json.dumps(r_)}", flush=True)
        return r_

    if args.check_long:  # precision at real length: two-sweep only (exact in float32 above); compared across runs offline
        cand_l = sorted((int(meta.T1.values[i]), int(i)) for p_ in trn for i in d["struct"][p_][0] if meta.T1.values[i] >= 4200)
        T1i, i = cand_l[0]
        tries_l = load_tries([meta.prompt_id.values[i]], set(meta.source.values))
        ps = StreamPass(d, R, tries_l, "adapted", *stats, stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue))
        pr, rs = ps.ids(i)
        out_l = {"try": f"{meta.prompt_id.values[i]}/{int(meta.g.values[i])}", "T1": T1i}
        for T1x in (2048, 4096):
            ts = list(range(STEP, T1x, STEP))
            W = torch.randn(len(ts) + 1, len(stats[0]), device=dev, generator=gen) / 50
            for q in allp:
                q.grad = None
            fin, snaps = ps.read(pr, rs, T1x, True)
            kvb, gc = ps.leafify(fin), {}
            for n, t in enumerate(ts):  # a cue read every 256 tokens, as the loss points, with random weights
                lv = [[]]
                (R.branch_batch([(fin, snaps[t])], adapter=ps.cue_mode, leaves=lv)[0] @ W[n]).backward()
                gc[t] = {k: (cv.grad, rc.grad) for k, cv, rc in lv[0]}
            (R.branch_batch([(fin, None)], adapter=ps.cue_mode)[0] @ W[-1]).backward()
            ps.sweep(fin, snaps, gc, kvb, pr, rs, T1x)
            out_l[T1x] = {nm: torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in groups_[nm]]).double().cpu()
                          for nm in ("cue", "stream")}
            print(f"[gradcheck] long try {out_l['try']} cut at {T1x}: norms { {nm: float(v.norm()) for nm, v in out_l[T1x].items()} }", flush=True)
            del fin, snaps, kvb, gc
        Path(args.out).mkdir(parents=True, exist_ok=True)
        torch.save(out_l, Path(args.out) / f"long_{'fp32' if args.check_fp32 else 'bf16'}_{'fla' if os.environ.get('FLA_DIR') else 'torch'}.pt")
        return
    res = {"chunk test": {str(T1x): chunk_test(T1x) for T1x in (STEP + 1, STEP + 44, 2 * STEP, 2 * STEP + 1)}}
    two_a, la, sa, ma = grads(False)
    two_b, _, _, _ = grads(False)
    print(f"[gradcheck] two-sweep: loss {la:.6f}, {sa:.1f} s, peak {ma:.1f} GB; norms "
          f"{ {nm: float(v.norm()) for nm, v in two_a.items()} }; repeat noise "
          f"{ {nm: float((two_a[nm] - two_b[nm]).norm() / max(float(two_b[nm].norm()), 1e-30)) for nm in two_a} }", flush=True)
    one_a, lb, sb, mb = grads(True)
    one_b, _, _, _ = grads(True)
    for nm in groups_:
        g1, g2 = two_a[nm], one_a[nm]
        rel = lambda x, y: float((x - y).norm() / max(float(y.norm()), 1e-30))
        res[nm] = {"norm two-sweep": float(g1.norm()), "norm single-graph": float(g2.norm()),
                   "relative difference two-sweep vs single-graph": rel(g1, g2),
                   "cosine": float(F.cosine_similarity(g1, g2, dim=0)),
                   "repeat noise two-sweep": rel(two_a[nm], two_b[nm]), "repeat noise single-graph": rel(one_a[nm], one_b[nm])}
        print(f"[gradcheck] {nm}: {json.dumps(res[nm])}", flush=True)
    res["loss"] = {"two-sweep": la, "single-graph": lb}
    res["seconds, peak GB"] = {"two-sweep": [round(sa, 2), round(ma, 1)], "single-graph": [round(sb, 2), round(mb, 1)]}
    print(f"[gradcheck] loss {res['loss']}; {res['seconds, peak GB']}", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tag = f"{'fp32' if args.check_fp32 else 'bf16'}_{'fla' if os.environ.get('FLA_DIR') else 'torch'}_p{args.stream_prompt}c{args.stream_cue}_pick{args.check_pick}{'_chunked' if args.check_chunked else ''}"
    (Path(args.out) / f"gradcheck_{tag}.json").write_text(json.dumps(res, indent=1))
    torch.save({"two-sweep": {k: v.cpu() for k, v in two_a.items()}, "single-graph": {k: v.cpu() for k, v in one_a.items()}}, Path(args.out) / f"grads_{tag}.pt")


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
    torch.manual_seed(args.seed)  # every rank starts the add-ons from the same numbers; the cue adapter as the comparator
    out = Path(args.out) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    R = StreamReader(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank, dev=dev, stream=not args.no_stream)
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    ro, ro0 = Readout(r0["params"]).to(dev), Readout(r0["params"]).to(dev)
    main_p = R.params() + list(ro.parameters())  # the comparator's trained numbers
    st_p = R.stream_params()
    params = main_p + st_p
    if ddp:
        for q in params:
            dist.broadcast(q.data, 0)
    groups_ = [{"params": R.params(), "lr": args.lr}, {"params": list(ro.parameters()), "lr": args.readout_lr}]
    if st_p:
        groups_.append({"params": st_p, "lr": args.stream_lr})
    opt = torch.optim.AdamW(groups_, weight_decay=0.0)
    split_of = {p: meta.split.values[d["struct"][p][0][0]] for p in d["struct"]}
    train_p = sorted(p for p in d["struct"] if split_of[p] == "train")
    val_p = sorted(p for p in d["struct"] if split_of[p] != "train")
    val_eval = sorted(np.random.default_rng(1234).choice(val_p, size=min(args.eval_problems, len(val_p)), replace=False).tolist())
    trn_eval = sorted(np.random.default_rng(4321).choice(train_p, size=min(args.fit_problems, len(train_p)), replace=False).tolist())
    norm = float(np.mean([sum(int(isl.sum()) for _, isl in d["struct"][p][1].values()) for p in train_p]))
    marks = plant_marks(d, args.plant, args.plant_acc) if args.plant > 0 else {}
    tries = load_tries(sorted(set(meta.prompt_id.values[np.isin(d["pcode"], train_p + val_eval)])), set(meta.source.values))
    samples = {"checking": val_eval, "training (fit check)": trn_eval}
    ps = StreamPass(d, R, tries, args.refs, *stats, marks=marks, beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary,
                    stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue), drift=True)
    ps.force_td = args.force_td
    per_pass = math.ceil(len(train_p) / world)
    size_of = {p: int(meta.T1.values[d["struct"][p][0]].sum()) for p in train_p}

    def pass_groups(pas):  # as cat_adapter.py (same data order for the same seed and number of GPUs)
        r_ = np.random.default_rng(args.seed * 1000 + pas)
        srt = sorted(r_.permutation(train_p).tolist(), key=lambda q: size_of[q])
        grp = [srt[j:j + world] for j in range(0, len(srt), world)]
        return [grp[j] for j in r_.permutation(len(grp))]
    max_updates = args.passes * per_pass if args.max_updates <= 0 else args.max_updates
    say(f"[train] world {world}; {len(train_p)} training problems ({per_pass} updates per pass, {max_updates} updates); "
        f"{len(val_p)} checking problems ({len(val_eval)} in the checking sample, {len(trn_eval)} training problems in the fit check); norm {norm:.2f} loss points per problem; "
        f"{len(R.lora)} adapted matrices, cue add-on {sum(p.numel() for p in R.params()) / 1e6:.1f}M numbers, state-stream add-on "
        f"{sum(p.numel() for p in st_p) / 1e6:.1f}M; prompt {'with' if args.stream_prompt else 'without'} the state-stream adapter; "
        f"cue tokens: {'both adapters' if args.stream_cue else 'cue adapter only'}; clip {args.clip}; refs {args.refs}")
    ck, state = out / "checkpoint.pt", {"update": 0, "log": {"updates": [], "evals": []}, "best": None}
    if ck.exists():
        c = torch.load(ck, weights_only=False, map_location=dev)
        sci = ("refs", "rank", "lr", "readout_lr", "passes", "max_updates", "spr_beta", "spr_k", "spr_boundary", "seed", "plant",
               "no_stream", "stream_rank", "stream_lr", "stream_prompt", "stream_cue", "clip", "eval_problems", "fit_problems")
        diff = {k: (c["args"].get(k), getattr(args, k)) for k in sci if c["args"].get(k) != getattr(args, k)}
        assert not diff or (set(diff) == {"max_updates"} and args.tag.startswith("smoke")), f"resume with changed settings: {diff}"
        assert len(c["lora"]) == len(R.lora)
        for lo, (a, b) in zip(R.lora, c["lora"]):
            lo.A.data.copy_(a), lo.B.data.copy_(b)
        if st_p:
            assert len(c["stream"]) == len(R.lora)
            for lo, (a, b) in zip(R.lora, c["stream"]):
                lo.As.data.copy_(a), lo.Bs.data.copy_(b)
        ro.p.data.copy_(c["readout"])
        opt.load_state_dict(c["opt"])
        state = c["state"]
        say(f"[train] resumed at update {state['update']}")

    def save(path, extra=None):
        if rank == 0:
            tmp = path.with_suffix(".tmp")
            torch.save({"lora": [(lo.A.detach().cpu(), lo.B.detach().cpu()) for lo in R.lora], "readout": ro.p.detach().cpu(),
                        "stream": [(lo.As.detach().cpu(), lo.Bs.detach().cpu()) for lo in R.lora] if st_p else None, "aux": None,
                        "opt": opt.state_dict(), "state": state, "args": vars(args), **(extra or {})}, tmp)
            tmp.rename(path)

    def evaluate(upd):  # as cat_adapter.py; adapter-off losses at the first evaluation (released reads), kept
        allres = {"update": upd, "sizes": sizes(R)}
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
            np.savez(out / f"points_{sname.split()[0]}_{upd}.npz", prob=prob, rows=rows, bins=b, on=lon, off=loff)
            allres[sname] = res
            say(f"[eval] update {upd} | {sname}: {json.dumps(res)}")
        return allres if rank == 0 else None

    def gnorm(ps_):
        return float(torch.sqrt(sum((q.grad.float() ** 2).sum() for q in ps_))) if ps_ else 0.0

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
        ps.drift_rec = None
        recs, toks = ps.run(p, ro_on=ro, grad=True, norm=norm)
        for q in params:
            if q.grad is None:
                q.grad = torch.zeros_like(q)
            if ddp:
                dist.all_reduce(q.grad)
                q.grad /= world
        g_main, g_st = gnorm(main_p), gnorm(st_p)
        if args.clip == "joint":
            torch.nn.utils.clip_grad_norm_(params, 1.0)
        else:  # one clip per group: the comparator's numbers are clipped as in the comparator
            torch.nn.utils.clip_grad_norm_(main_p, 1.0)
            if st_p:
                torch.nn.utils.clip_grad_norm_(st_p, 1.0)
        opt.step()
        torch.cuda.synchronize()
        lon = np.array([x[2] for x in recs])
        dr = ps.drift_rec or (np.nan, np.nan)
        st = torch.tensor([lon.sum(), len(lon), toks, time.time() - t0, dr[0], dr[1]], device=dev, dtype=torch.float64)
        hm = torch.tensor([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, torch.cuda.max_memory_allocated() / 2**30], device=dev, dtype=torch.float64)
        if ddp:
            dist.all_reduce(st)
            dist.all_reduce(hm, op=dist.ReduceOp.MAX)
        state["update"] = upd + 1
        rec = {"update": upd + 1, "on": float(st[0] / st[1]), "points": int(st[1]), "tokens": int(st[2]),
               "sec": round(time.time() - t0, 2), "grad_norm": round(g_main, 3), "grad_norm_stream": round(g_st, 3),
               "drift": float(st[4] / world), "drift_cos": float(st[5] / world), "peak_gb": round(float(hm[1]), 1),
               "host_gb": round(float(hm[0]), 1)}  # peaks: the largest over the GPUs (host: peak resident memory of one process)
        state["log"]["updates"].append(rec)
        win.append(rec)
        if (upd + 1) % args.log_every == 0 or upd == 0:
            say(f"[train] update {upd + 1} (pass {pas + 1}): training loss {np.mean([x['on'] for x in win]):.4f} | "
                f"{np.mean([x['sec'] for x in win]):.1f} s/update | {np.sum([x['tokens'] for x in win]) / max(np.sum([x['sec'] for x in win]), 1e-9):.0f} "
                f"prefix tokens/s (all GPUs) | grad norm cue+readout {np.mean([x['grad_norm'] for x in win]):.3f}, state-stream "
                f"{np.mean([x['grad_norm_stream'] for x in win]):.3f} | state drift {np.mean([x['drift'] for x in win]):.4f} "
                f"(cosine {np.mean([x['drift_cos'] for x in win]):.4f}) | peak {rec['peak_gb']} GB GPU, {rec['host_gb']} GB host | sizes {sizes(R)} | "
                f"readout {[round(float(x), 3) for x in ro.p.detach()]}")
            win = []
        if (upd + 1) % args.eval_every == 0 or state["update"] == max_updates:
            res = evaluate(upd + 1)
            if rank == 0:
                state["log"]["evals"].append(res)
                if state["best"] is None or res["checking"]["all"]["on"] < state["best"]["loss"]:
                    state["best"] = {"update": upd + 1, "loss": res["checking"]["all"]["on"]}
                    save(out / "best.pt")
                save(out / f"update_{upd + 1}.pt")  # every evaluated checkpoint is kept (the checkpoint rule is under audit)
        if (upd + 1) % args.ckpt_every == 0 or state["update"] == max_updates:
            save(ck)
            if rank == 0:
                (out / "log.json").write_text(json.dumps(state["log"], indent=1))
        if ddp:
            dist.barrier()
    say(f"[train] done: {state['update']} updates; this run {round((time.time() - t_start) / 60, 1)} min; best {state['best']}")
    if ddp:
        dist.destroy_process_group()


# ---------------------------------------------------------------- mode extract (torchrun), as cat_adapter_eval.py extract
def mode_extract(args):
    from cat_adapter_eval import tasks
    which, ck, out = args.cache, Path(args.out), Path(args.extract_out)
    ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if ddp:
        dist.init_process_group("nccl")
    rank, world = (dist.get_rank(), dist.get_world_size()) if ddp else (0, 1)
    lrank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(lrank)
    out.mkdir(parents=True, exist_ok=True)
    c = torch.load(ck, weights_only=False, map_location="cpu")
    ca = c["args"]
    has = c.get("stream") is not None  # a --no-stream checkpoint: the cue adapter only
    R = StreamReader(r=ca["rank"], alpha=ca["rank"], stream_rank=ca["stream_rank"], dev=f"cuda:{lrank}", stream=has)
    assert len(c["lora"]) == len(R.lora) and (not has or len(c["stream"]) == len(R.lora))
    for n, (lo, (a, b)) in enumerate(zip(R.lora, c["lora"])):
        lo.A.data.copy_(a.to(lo.A.device)), lo.B.data.copy_(b.to(lo.B.device))
        if has:
            lo.As.data.copy_(c["stream"][n][0].to(lo.As.device)), lo.Bs.data.copy_(c["stream"][n][1].to(lo.Bs.device))
    sp, cue = has and bool(ca["stream_prompt"]), ("both" if has and ca["stream_cue"] else True)
    st = has  # the text is read with the state-stream adapter only if the checkpoint has one
    pt, an = tasks(which)
    if os.environ.get("EVAL_LIMIT"):  # smoke only
        pt = pt[:int(os.environ["EVAL_LIMIT"])]
        keep_p = {str(k).rsplit("-", 1)[0] for k, *_ in pt}
        an = [x for x in an if x[0][0] in keep_p]
    pt, an = pt[rank::world], an[rank::world]
    t0 = time.time()
    keys, on, off = [], [], []
    with torch.no_grad():
        for n, (key, pr, rs, ts) in enumerate(pt):
            con, coff, pos = R.extend(pr, None, stream=sp), R.extend(pr, None), 0
            for t in ts:
                if t > pos:
                    con, coff, pos = R.extend(rs[pos:t], con, stream=st), R.extend(rs[pos:t], coff), t
                on.append(R.branch(con, adapter=cue).float().cpu().numpy())
                off.append(R.branch(coff, adapter=False).float().cpu().numpy())
                keys.append((str(key), t))
            if n % 50 == 0:
                print(f"[extract {which} {rank}] {n + 1}/{len(pt)} tries, {len(keys)} points, {(time.time() - t0) / 60:.1f} min", flush=True)
        akeys, aon, aoff = [], [], []
        for n, (key, pr, rs, T1) in enumerate(an):
            con, coff = R.extend(pr, None, stream=sp), R.extend(pr, None)
            if T1 > 0:
                con, coff = R.extend(rs[:T1], con, stream=st), R.extend(rs[:T1], coff)
            aon.append(R.branch(con, adapter=cue).float().cpu().numpy())
            aoff.append(R.branch(coff, adapter=False).float().cpu().numpy())
            akeys.append(key)
    np.savez(out / f"states_{which}_{rank}.npz", keys=np.array([k for k, _ in keys], dtype=object), ts=np.array([t for _, t in keys]),
             on=np.stack(on), off=np.stack(off), akeys_p=np.array([p for p, _ in akeys], dtype=object), akeys_g=np.array([g for _, g in akeys]),
             aon=np.stack(aon), aoff=np.stack(aoff))
    print(f"[extract {which} {rank}] done: {len(keys)} points, {len(akeys)} references in {(time.time() - t0) / 60:.1f} min", flush=True)
    if ddp:
        dist.barrier()
        dist.destroy_process_group()


# ---------------------------------------------------------------- mode profile (one GPU): seconds per update, by phase
def mode_profile(args):
    """the comparator's pass (cat_adapter.Pass) and the state-stream pass on the same training problems (sizes at the 25th,
    50th, 75th and 90th percentile of text length), after one warm-up problem; seconds per problem and per phase."""
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    torch.manual_seed(args.seed)
    R = StreamReader(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank, dtype=torch.float32 if args.check_fp32 else torch.bfloat16)
    dev = R.dev
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    ro = Readout(r0["params"]).to(dev)
    trn = sorted((int(meta.T1.values[d["struct"][p][0]].sum()), p) for p in d["struct"] if meta.split.values[d["struct"][p][0][0]] == "train")
    picks = [trn[int(q * (len(trn) - 1))] for q in (0.5, 0.25, 0.5, 0.75, 0.9)]  # the first is the warm-up
    tries = load_tries(sorted({meta.prompt_id.values[d["struct"][p][0][0]] for _, p in picks}), set(meta.source.values))
    norm = float(np.mean([sum(int(isl.sum()) for _, isl in d["struct"][p][1].values()) for _, p in trn]))
    kw = dict(beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary)
    ps_c = Pass(d, R, tries, "adapted", *stats, **kw)
    ps_s = StreamPass(d, R, tries, "adapted", *stats, stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue), drift=True, **kw)
    allp = R.params() + R.stream_params() + list(ro.parameters())
    out = []
    for n, (size, p) in enumerate(picks):
        row = {"text tokens": size, "tries": len(d["struct"][p][0]), "positions": len(d["struct"][p][1])}
        for nm, ps in (("comparator", ps_c), ("state-stream", ps_s)):
            for q in allp:
                q.grad = None
            ps_s.prof = {} if nm == "state-stream" else None
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            ps.run(p, ro_on=ro, grad=True, norm=norm)
            torch.cuda.synchronize()
            row[nm] = round(time.time() - t0, 2)
            row[nm + " peak GB"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
            if nm == "state-stream":
                row["phases"] = {k: round(v, 2) for k, v in ps_s.prof.items()}
        row["ratio"] = round(row["state-stream"] / row["comparator"], 2)
        print(f"[profile] {'warm-up ' if n == 0 else ''}{json.dumps(row)}", flush=True)
        if n:
            out.append(row)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"profile{'_fp32' if args.check_fp32 else ''}.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- mode memory (one GPU): peak memory per problem
def mode_memory(args):
    """the state-stream pass (training, gradient on) on candidate heavy problems -> peak GPU memory and seconds per problem.
    Candidates: every problem of updates 3, 453 and 711 of the seed-1 order on 4 GPUs (the comparator's logged peaks and the
    smoke's 60.9 GB), and the 4 largest by total text, by longest try, and by (kept tries x longest try)."""
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    torch.manual_seed(args.seed)
    R = StreamReader(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank, dtype=torch.float32 if args.check_fp32 else torch.bfloat16)
    dev = R.dev
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    ro = Readout(r0["params"]).to(dev)
    train_p = sorted(p for p in d["struct"] if meta.split.values[d["struct"][p][0][0]] == "train")
    size_of = {p: int(meta.T1.values[d["struct"][p][0]].sum()) for p in train_p}
    longest = {p: int(meta.T1.values[d["struct"][p][0]].max()) for p in train_p}
    world, per_pass = 4, math.ceil(len(train_p) / 4)

    def pass_groups(pas):  # as mode_train with seed 1 and 4 GPUs
        r_ = np.random.default_rng(args.seed * 1000 + pas)
        srt = sorted(r_.permutation(train_p).tolist(), key=lambda q: size_of[q])
        grp = [srt[j:j + world] for j in range(0, len(srt), world)]
        return [grp[j] for j in r_.permutation(len(grp))]
    cand = {}
    for upd in (3, 453, 711):
        pas, k = divmod(upd - 1, per_pass)
        for r, q in enumerate(pass_groups(pas)[k]):
            cand.setdefault(q, []).append(f"update {upd} rank {r}")
    for nm, key in (("total text", size_of), ("longest try", longest),
                    ("tries x longest", {q: longest[q] * len(d["struct"][q][0]) for q in train_p})):
        for q in sorted(train_p, key=lambda q: -key[q])[:4]:
            cand.setdefault(q, []).append(f"top {nm}")
    tries = load_tries(sorted({meta.prompt_id.values[d["struct"][q][0][0]] for q in cand}), set(meta.source.values))
    norm = float(np.mean([sum(int(isl.sum()) for _, isl in d["struct"][q][1].values()) for q in train_p]))
    ps = StreamPass(d, R, tries, "adapted", *stats, beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary,
                    stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue), drift=True)
    allp = R.params() + R.stream_params() + list(ro.parameters())
    out = []
    for q, why in sorted(cand.items(), key=lambda x: size_of[x[0]]):
        for p_ in allp:
            p_.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        ps.run(q, ro_on=ro, grad=True, norm=norm)
        torch.cuda.synchronize()
        row = {"why": why, "text tokens": size_of[q], "longest try": longest[q], "kept tries": len(d["struct"][q][0]),
               "positions": len(d["struct"][q][1]), "seconds": round(time.time() - t0, 1),
               "peak GB": round(torch.cuda.max_memory_allocated() / 2**30, 1), "host GB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)}
        print(f"[memory] {json.dumps(row)}", flush=True)
        out.append(row)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"memory{'_fp32' if args.check_fp32 else ''}.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- mode precision (one GPU): real loss, real-size problems
def mode_precision(args):
    """the SPR loss through the two-sweep path (exact in float32) on 3 training problems of real size (text at the 50th, 65th
    and 75th percentile, with a span far from the answer), with the gradcheck's random non-zero add-ons; saves the gradient
    per problem, to compare half precision with float32 (torch kernels) offline."""
    d = pool(Path(args.cache))
    meta = d["meta"]
    r0 = torch.load(Path(args.readout0), weights_only=False)
    dt = torch.float32 if args.check_fp32 else torch.bfloat16
    torch.manual_seed(args.seed)
    R = StreamReader(r=args.rank, alpha=args.rank, stream_rank=args.stream_rank, dtype=dt)
    dev = R.dev
    gen = torch.Generator(device=dev).manual_seed(11)
    with torch.no_grad():
        for lo in R.lora:
            lo.B.normal_(0.0, args.check_b, generator=gen)
            lo.Bs.normal_(0.0, args.check_b, generator=gen)
    stats = [torch.tensor(r0[k], device=dev) for k in ("xmu", "xsd", "amu", "asd")]
    ro = Readout(r0["params"]).to(dev)
    trn = sorted((int(meta.T1.values[d["struct"][p][0]].sum()), p) for p in d["struct"] if meta.split.values[d["struct"][p][0][0]] == "train")
    far = [x for x in trn if any(int(t) < int(d["first"][d["tri"][g[isl]]].max()) - 1024 for t, (g, isl) in d["struct"][x[1]][1].items())]
    picks = [far[int(q * (len(far) - 1))][1] for q in (0.5, 0.65, 0.75)]
    tries = load_tries(sorted({meta.prompt_id.values[d["struct"][p][0][0]] for p in picks}), set(meta.source.values))
    norm = float(np.mean([sum(int(isl.sum()) for _, isl in d["struct"][p][1].values()) for _, p in trn]))
    ps = StreamPass(d, R, tries, "adapted", *stats, beta=args.spr_beta, k=args.spr_k, boundary=args.spr_boundary,
                    stream_prompt=bool(args.stream_prompt), stream_cue=bool(args.stream_cue))
    groups_ = {"cue": [q for lo in R.lora for q in (lo.A, lo.B)], "stream": R.stream_params(), "readout": list(ro.parameters())}
    out = {}
    for p in picks:
        for q in [x for v in groups_.values() for x in v]:
            q.grad = None
        t0 = time.time()
        ps.run(p, ro_on=ro, grad=True, norm=norm)
        out[str(meta.prompt_id.values[d["struct"][p][0][0]])] = {nm: torch.cat([(q.grad if q.grad is not None else torch.zeros_like(q)).flatten() for q in v]).double().cpu()
                                                                 for nm, v in groups_.items()}
        print(f"[precision] problem {meta.prompt_id.values[d['struct'][p][0][0]]}: text {int(meta.T1.values[d['struct'][p][0]].sum())} tokens, "
              f"longest try {int(meta.T1.values[d['struct'][p][0]].max())}, {time.time() - t0:.1f} s", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    torch.save(out, Path(args.out) / f"precision_{'fp32' if args.check_fp32 else 'bf16'}_{'fla' if os.environ.get('FLA_DIR') else 'torch'}.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gradcheck", "train", "extract", "profile", "memory", "precision"])
    ap.add_argument("cache"), ap.add_argument("out")  # extract: which (comp|old) and the checkpoint
    ap.add_argument("extract_out", nargs="?", default=None)  # extract: the output folder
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
    ap.add_argument("--ckpt-every", type=int, default=3)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--plant", type=float, default=0.0)
    ap.add_argument("--plant-acc", type=float, default=0.75)
    ap.add_argument("--spr-beta", type=float, default=2.0)
    ap.add_argument("--spr-k", type=int, default=5)
    ap.add_argument("--spr-boundary", choices=["full", "one"], default="one")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--tag", default="smoke_stream")
    # the state-stream adapter (settings to confirm with Kaden before the launch)
    ap.add_argument("--no-stream", action="store_true")  # parity runs: the comparator's recipe through this code
    ap.add_argument("--stream-rank", type=int, default=16)
    ap.add_argument("--stream-lr", type=float, default=1e-4)
    ap.add_argument("--stream-prompt", type=int, default=1)  # 1: the prompt is read with the state-stream adapter too
    ap.add_argument("--stream-cue", type=int, default=0)  # 1: the state-stream adapter is also on at the cue tokens
    ap.add_argument("--clip", choices=["joint", "group"], default="group")
    # gradcheck
    ap.add_argument("--check-fp32", action="store_true")
    ap.add_argument("--check-b", type=float, default=0.01)
    ap.add_argument("--check-pick", type=int, default=0)
    ap.add_argument("--check-long", action="store_true")  # half precision vs float32 on a try cut at 2,048 and 4,096 tokens
    ap.add_argument("--check-chunked", action="store_true")  # the reference reads in the same 256-token chunks (one graph)
    args = ap.parse_args()
    {"gradcheck": mode_gradcheck, "train": mode_train, "extract": mode_extract, "profile": mode_profile, "memory": mode_memory, "precision": mode_precision}[args.mode](args)


if __name__ == "__main__":
    main()
