"""Read a sampled response up to a token position and append a cue, a short answer prompt, to that prefix.
Return the cue's final hidden state and replay cached tokens when training low-rank adapters on the text.

B batch size, L tokens, D hidden width, R adapter rank.
"""
import os

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from . import kernels  # noqa: E402

kernels.setup()  # The model loader reads the kernel settings at import time.

from functools import partial
import math

import torch
from torch import nn
import torch.nn.functional as F

from . import _cache

MODEL = 'Qwen/Qwen3.5-4B'
CUE = '\n\nSo the final answer is \\boxed{'
_TARGETS = {'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj',
            'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}


class _Adapter(nn.Module):
    """Add (alpha / rank) B A to the frozen weight on cue tokens and B A with separate factors on stream tokens.
    The 'both' mode adds both updates. Each B starts at zero, so each adapter initially preserves the base output."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale, self.mode = base, alpha / rank, 'off'
        self.cue = self._pair(rank)
        self.stream = None

    def _pair(self, rank):
        weight = self.base.weight
        a = nn.Parameter(torch.empty(rank, self.base.in_features, device=weight.device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros(self.base.out_features, rank, device=weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        return nn.ParameterList([a, b])

    def add_stream(self, rank):
        self.stream = self._pair(rank)

    def select(self, mode):
        self.mode = mode

    def factors(self, group):
        return list(getattr(self, group) or [])

    def export(self, group):
        return tuple(p.detach().cpu().clone() for p in self.factors(group))

    @torch.no_grad()
    def restore(self, group, saved):
        for target, value in zip(self.factors(group), saved, strict=True):
            target.copy_(value)

    @torch.no_grad()
    def randomize(self, scale, generator):
        self.cue[1].normal_(0, scale, generator=generator)
        if self.stream is not None:
            self.stream[1].normal_(0, scale, generator=generator)

    def size(self, group):
        a, b = self.factors(group)
        return torch.sqrt(torch.clamp(torch.trace((b.T @ b) @ (a @ a.T)), min=0))

    def forward(self, x_BLD):
        y_BLD = self.base(x_BLD)
        if self.mode in ('cue', 'both'):
            a_RD, b_DR = self.cue
            y_BLD = y_BLD + ((x_BLD.float() @ a_RD.T) @ b_DR.T * self.scale).to(y_BLD.dtype)
        if self.mode in ('stream', 'both') and self.stream is not None:
            a_RD, b_DR = self.stream
            y_BLD = y_BLD + ((x_BLD.float() @ a_RD.T) @ b_DR.T * 1.0).to(y_BLD.dtype)
        return y_BLD


class _ReplayLayer(nn.Module):
    """Use differentiable kernels for a single token that extends a populated cache during backpropagation."""
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
        layer = self.layer
        replay = (torch.is_grad_enabled() and hidden_states.shape[1] == 1
                  and cache_params is not None and cache_params.has_previous_state(layer.layer_idx))
        if not replay:
            return layer(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
        from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
        hidden_states = qwen.apply_mask_to_padding_states(hidden_states, attention_mask)
        batch, length, _ = hidden_states.shape
        mixed = layer.in_proj_qkv(hidden_states).transpose(1, 2)
        z = layer.in_proj_z(hidden_states).reshape(batch, length, -1, layer.head_v_dim)
        b, a = layer.in_proj_b(hidden_states), layer.in_proj_a(hidden_states)
        mixed = cache_params.update_conv_state(mixed, layer.layer_idx, conv_kernel_size=layer.conv_kernel_size)
        mixed = qwen.causal_conv1d_fn(mixed, layer.conv1d.weight.squeeze(1), layer.conv1d.bias,
                                     activation=layer.activation, **kwargs)[:, :, -length:]
        query, key, value = torch.split(mixed.transpose(1, 2),
                                        [layer.key_dim, layer.key_dim, layer.value_dim], dim=-1)
        query = query.reshape(batch, length, -1, layer.head_k_dim)
        key = key.reshape(batch, length, -1, layer.head_k_dim)
        value = value.reshape(batch, length, -1, layer.head_v_dim)
        beta = b.sigmoid()
        g = -layer.A_log.float().exp() * F.softplus(a.float() + layer.dt_bias)
        if layer.num_v_heads // layer.num_k_heads > 1:
            query = query.repeat_interleave(layer.num_v_heads // layer.num_k_heads, dim=2)
            key = key.repeat_interleave(layer.num_v_heads // layer.num_k_heads, dim=2)
        output, state = qwen.torch_chunk_gated_delta_rule(
            query, key, value, g=g, beta=beta,
            initial_state=cache_params.layers[layer.layer_idx].recurrent_states[0],
            output_final_state=True, use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.pop('cu_seq_lens_q', None), **kwargs)
        cache_params.update_recurrent_state(state, layer.layer_idx)
        output = layer.norm(output.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim))
        return layer.out_proj(output.reshape(batch, length, -1))


class Encoder:
    def __init__(self, r=16, alpha=16, stream_rank=16, dtype=torch.bfloat16, dev='cuda',
                 stream=False, model=None, tokenizer=None, read_layer=32):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(MODEL)
        if model is None:
            from shape_rl.hidden import load_model
            model = load_model(MODEL, dtype=dtype).to(dev)
        self.dev, self.has_stream, self.model = dev, stream, model
        self._cue = torch.tensor([tokenizer.encode(CUE, add_special_tokens=False)], device=dev)
        self._marks = {k: tokenizer.encode(f'(mark: {v})\n', add_special_tokens=False)
                       for k, v in ((1, 'A'), (0, 'B'))}
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self._adapters = []
        decoder = model.get_decoder()
        for _, module in list(decoder.layers.named_modules()):
            for name, child in list(module.named_children()):
                if name in _TARGETS and isinstance(child, nn.Linear):
                    adapter = _Adapter(child, r, alpha)
                    setattr(module, name, adapter)
                    self._adapters.append(adapter)
        if stream:
            for adapter in self._adapters:
                adapter.add_stream(stream_rank)
        for layer in decoder.layers:
            if hasattr(layer, 'linear_attn'):
                layer.linear_attn = _ReplayLayer(layer.linear_attn)
        decoder.layers[read_layer - 1].register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self._hidden = output[0] if isinstance(output, tuple) else output

    def params(self, group='cue'):
        return [p for adapter in self._adapters for p in adapter.factors(group)]

    def mode(self, mode):
        mode = {True: 'cue', False: 'off'}.get(mode, mode)
        for adapter in self._adapters:
            adapter.select(mode)

    def mark_tokens(self, mark):
        return list(self._marks[mark])

    def state_dict(self):
        def pairs(group):
            return [adapter.export(group) for adapter in self._adapters]
        return {'lora': pairs('cue'), 'stream': pairs('stream') if self.has_stream else None}

    @torch.no_grad()
    def load_state_dict(self, state):
        if isinstance(state, list):
            state = {'lora': state}
        stream = state.get('stream')
        if (stream is not None) != self.has_stream:
            raise ValueError('checkpoint and encoder use different adapter groups')
        groups = [('cue', state['lora'])]
        if stream is not None:
            groups.append(('stream', stream))
        for group, pairs in groups:
            for adapter, saved in zip(self._adapters, pairs, strict=True):
                adapter.restore(group, saved)

    @torch.no_grad()
    def randomize(self, scale, generator=None):
        for adapter in self._adapters:
            adapter.randomize(scale, generator)

    @torch.no_grad()
    def total_size(self, group='cue'):
        """Return the joint Frobenius norm of the unscaled adapter products B @ A in the group."""
        return float(torch.sqrt(sum(adapter.size(group) ** 2 for adapter in self._adapters)))

    def sizes(self):
        result = {}
        with torch.no_grad():
            for group in ('cue', 'stream') if self.has_stream else ('cue',):
                values = []
                for adapter in self._adapters:
                    values.append(adapter.size(group))
                norms = torch.stack(values)
                result[group] = [round(float(norms.median()), 4), round(float(norms.max()), 4)]
        return result

    def _forward(self, ids, cache, mode):
        self.mode(mode)
        if cache is None:
            cache = _cache.create(self.model.config)
        try:
            return self.model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache,
                              use_cache=True, logits_to_keep=1).past_key_values
        finally:
            self.mode('off')

    @torch.no_grad()
    def extend(self, ids, cache, stream=False):
        return self._forward(ids, cache, 'stream' if stream else 'off')

    def branch_batch(self, items, adapter=True, leaves=None):
        cache, lengths, maximum = _cache.batch(items, self.dev, leaves)
        batch, count = len(items), self._cue.shape[1]
        mask = torch.ones(batch, maximum + count, dtype=torch.long, device=self.dev)
        for i, length in enumerate(lengths):
            mask[i, :maximum-length] = 0
        positions = torch.tensor(lengths, device=self.dev)[:, None] + torch.arange(count, device=self.dev)[None]
        self.mode(adapter)
        try:
            self.model(input_ids=self._cue.expand(batch, -1), attention_mask=mask, position_ids=positions,
                       past_key_values=cache, use_cache=True, logits_to_keep=1)
            hidden, self._hidden = self._hidden, None
            return hidden[:, -1].float()
        finally:
            self.mode('off')

    def branch(self, cache, adapter=True):
        fresh = _cache.rebuild(cache, _cache.snapshot(cache), self.dev)
        self.mode(adapter)
        try:
            self.model(input_ids=self._cue, past_key_values=fresh, use_cache=True, logits_to_keep=1)
            hidden, self._hidden = self._hidden, None
            return hidden[0, -1].float()
        finally:
            self.mode('off')

    @torch.no_grad()
    def read_alone(self, chunks, batch=32):
        """Return one adapter-off cue state per ordered token chunk, in input order. Each chunk starts with an
        empty cache at position zero, so its state encodes token order without the prompt or earlier response."""
        states = []
        for start in range(0, len(chunks), batch):
            caches = [(self.extend(chunk, None), None) for chunk in chunks[start:start + batch]]
            states.append(self.branch_batch(caches, adapter='off'))
        return torch.cat(states)

    def read(self, prompt, response, end, stream=False, stream_prompt=True, grad=False,
             reference=False, chunked=True, positions=None, snapshots=True):
        """Read through end response tokens. With snapshots enabled, save zero and interior multiples of 256 by default.
        Explicit positions select snapshots only when both chunking and streaming are off. For a cached cue read,
        pass a saved position or None for the retained endpoint. The reverse sweep for stream gradients needs snapshots.
        """
        return _ReadHandle(self, prompt, response, end, stream, stream_prompt, grad,
                           reference, chunked, positions, snapshots)

    def cue(self, items, adapter='cue', grad=False):
        """Return one float32 cue state per (handle, response position), in input order. None selects the try's end.
        In reference mode, call loss.backward() because replay accumulates gradients directly on parameters.
        For stream training, call each handle's backward() once after all its cue losses have supplied gradients."""
        reference = grad and any(handle._reference for handle, _ in items)
        sweep = grad and any(handle._sweep for handle, _ in items)
        leaves = [[] for _ in items] if sweep else None
        caches = [handle._cue_source(position, reference) for handle, position in items]
        with torch.set_grad_enabled(grad and not reference):
            states_BD = self.branch_batch(caches, adapter=adapter, leaves=leaves)
        for (handle, position), row in zip(items, leaves or []):
            handle._watch(position, row)
        if reference:
            with torch.enable_grad():
                states_BD = _Replay.apply(states_BD.detach().requires_grad_(), items, adapter)
        return states_BD

    def _chunk_grad(self, final, snap, ids, end_grad, buffers, start, end):
        leaves = []
        cache = None if snap is None else _cache.rebuild(final, snap, self.dev, leaves)
        with torch.enable_grad():
            cache = self._forward(ids, cache, 'stream')
        outputs, gradients = [], []
        for k, layer in enumerate(cache.layers):
            if hasattr(layer, 'recurrent_states'):
                outputs += [layer.conv_states[0], layer.recurrent_states[0]]
                gradients.append(end_grad[k][0].to(outputs[-2].dtype))
                gradients.append(end_grad[k][1].to(outputs[-1].dtype))
            else:
                outputs += [layer.keys[..., start:, :], layer.values[..., start:, :]]
                gradients += [buffers[k][0][..., start:end, :].to(layer.keys.dtype),
                              buffers[k][1][..., start:end, :].to(layer.values.dtype)]
        torch.autograd.backward(outputs, gradients)
        return {k: (cv.grad if cv.grad is not None else torch.zeros_like(cv),
                    rc.grad if rc.grad is not None else torch.zeros_like(rc)) for k, cv, rc in leaves}


class _ReadHandle:
    def __init__(self, encoder, prompt, response, end, stream, stream_prompt, grad,
                 reference, chunked, positions, snapshots):
        self._encoder = encoder
        self._prompt, self._response, self._end = list(prompt), list(response), end
        self._stream, self._stream_prompt = stream, stream_prompt
        self._reference, self._chunked = reference, chunked
        self._sweep = grad and stream and not reference
        self._cue_grads = {}
        cache = encoder.extend(prompt, None, stream=stream and stream_prompt)
        self._snapshots = {0: _cache.snapshot(cache, offload=True)} if snapshots else {}
        bounds = list(range(256, end, 256)) if chunked or positions is None or stream else sorted(positions)
        previous = 0
        for position in bounds:
            cache = encoder.extend(response[previous:position], cache, stream=stream)
            if snapshots:
                self._snapshots[position] = _cache.snapshot(cache, offload=True)
            previous = position
        if end > previous:
            cache = encoder.extend(response[previous:end], cache, stream=stream)
        self._final = cache
        self._buffers = _cache.leafify(cache) if self._sweep else {}

    def _cue_source(self, position, reference):
        if reference:
            return self._graph(position, False), None
        return self._final, None if position is None else self._snapshots[position]

    def _watch(self, position, leaves):
        """Collect cue gradients on cached recurrent states for the reverse sweep through the text."""
        for k, *pair in leaves:
            for slot, leaf in enumerate(pair):
                leaf.register_post_accumulate_grad_hook(partial(self._keep, position, k, slot))

    def _keep(self, position, k, slot, leaf):
        kept = self._cue_grads.setdefault(position, {}).setdefault(k, [None, None])
        gradient = leaf.grad if kept[slot] is None else leaf.grad + kept[slot].to(leaf.grad.device)
        kept[slot] = _cache.keep(gradient, offload=True)

    def snapshot_states(self, position=None):
        if torch.device(self._encoder.dev).type == 'cuda':
            torch.cuda.synchronize(self._encoder.dev)
        saved = _cache.snapshot(self._final) if position is None else self._snapshots[position]
        return [(kind, {k: v.clone() for k, v in rest[0].items()},
                 {k: v.clone() for k, v in rest[1].items()}) if kind == 'lin' else (kind, rest[0])
                for kind, *rest in saved]

    def _graph(self, position, grad):
        encoder = self._encoder
        end = self._end if position is None else position
        with torch.set_grad_enabled(grad and self._stream_prompt):
            cache = encoder._forward(self._prompt, None, 'stream' if self._stream and self._stream_prompt else 'off')
        # Chunked replay requires convolution history even when gradients are disabled.
        for layer in cache.layers:
            if hasattr(layer, 'recurrent_states'):
                layer.record_past = self._chunked
        step = 256 if self._chunked else end
        with torch.set_grad_enabled(grad):
            for start in range(0, end, step):
                cache = encoder._forward(self._response[start:min(start+step, end)], cache, 'stream' if self._stream else 'off')
        for layer in cache.layers:
            if hasattr(layer, 'recurrent_states'):
                layer.record_past = False
        return cache

    def _replay_cue(self, position, adapter, gradient_D):
        cache = self._graph(position, True)
        with torch.enable_grad():
            state_D = self._encoder.branch_batch([(cache, None)], adapter=adapter)[0]
            (state_D * gradient_D).sum().backward()

    def backward(self):
        """Replay one text chunk at a time from the end. Each chunk receives the gradients of its new attention
        keys and values and its outgoing recurrent states. Add each cue's recurrent gradient at its boundary
        before passing the result to the previous chunk. Include the prompt when its stream adapter is active."""
        if not self._sweep:
            return
        encoder, final = self._encoder, self._final
        gradient = {}
        for k, layer in enumerate(final.layers):
            if hasattr(layer, 'recurrent_states'):
                cv, rc = layer.conv_states[0], layer.recurrent_states[0]
                gradient[k] = (cv.grad if cv.grad is not None else torch.zeros_like(cv),
                               rc.grad if rc.grad is not None else torch.zeros_like(rc))
        bounds = sorted(self._snapshots)
        plen = len(self._prompt)
        for start, end in reversed(list(zip(bounds, bounds[1:] + [self._end]))):
            gradient = encoder._chunk_grad(final, self._snapshots[start], self._response[start:end],
                                           gradient, self._buffers, plen+start, plen+end)
            for k, kept in self._cue_grads.get(start, {}).items():
                gradient[k] = tuple(g if c is None else g + c.to(encoder.dev, non_blocking=True)
                                    for g, c in zip(gradient[k], kept))
        if self._stream_prompt:
            encoder._chunk_grad(final, None, self._prompt, gradient, self._buffers, 0, plen)


class _Replay(torch.autograd.Function):
    """Pass through cue states and rebuild one prefix graph at a time for rows with a nonzero gradient."""

    @staticmethod
    def forward(ctx, states_BD, items, adapter):
        ctx.items, ctx.adapter = items, adapter
        return states_BD.clone()

    @staticmethod
    def backward(ctx, grad_BD):
        for (handle, position), gradient_D in zip(ctx.items, grad_BD):
            if bool(gradient_D.any()):
                handle._replay_cue(position, ctx.adapter, gradient_D)
        return None, None, None
