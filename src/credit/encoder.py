"""Read a sampled response up to a token position and append a cue, a short answer prompt, to that prefix.
Return the cue's final hidden state with or without its low-rank adapter.

B batch size, L tokens, D hidden width, R adapter rank.
"""
import os

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
from . import kernels  # noqa: E402

kernels.setup()  # The model loader reads the kernel settings at import time.

import math

import torch
from torch import nn

from . import _cache, check_reader_args

MODEL = 'Qwen/Qwen3.5-4B'
CUE = '\n\nSo the final answer is \\boxed{'
_TARGETS = {'in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a', 'out_proj',
            'q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'}


class _Adapter(nn.Module):
    """Add (alpha / rank) B A to the frozen weight on cue tokens. B starts at zero."""
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base, self.scale, self.mode = base, alpha / rank, 'off'
        weight = base.weight
        a = nn.Parameter(torch.empty(rank, self.base.in_features, device=weight.device, dtype=torch.float32))
        b = nn.Parameter(torch.zeros(self.base.out_features, rank, device=weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(a, a=math.sqrt(5))
        self.cue = nn.ParameterList([a, b])

    def select(self, mode):
        self.mode = mode

    def export(self):
        return tuple(p.detach().cpu().clone() for p in self.cue)

    @torch.no_grad()
    def restore(self, saved):
        for target, value in zip(self.cue, saved, strict=True):
            target.copy_(value)

    def size(self):
        a, b = self.cue
        return torch.sqrt(torch.clamp(torch.trace((b.T @ b) @ (a @ a.T)), min=0))

    def forward(self, x_BLD):
        y_BLD = self.base(x_BLD)
        if self.mode == 'cue':
            a_RD, b_DR = self.cue
            y_BLD = y_BLD + ((x_BLD.float() @ a_RD.T) @ b_DR.T * self.scale).to(y_BLD.dtype)
        return y_BLD


class Encoder:
    def __init__(self, r=16, alpha=16, dtype=torch.bfloat16, dev='cuda',
                 model=None, tokenizer=None, read_layer=32, model_path=MODEL):
        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_path)
        if model is None:
            from shape_rl.hidden import load_model
            model = load_model(model_path, dtype=dtype).to(dev)
        self.dev, self._model = dev, model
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
        decoder.layers[read_layer - 1].register_forward_hook(self._capture)

    @property
    def width(self):
        return self._model.config.get_text_config().hidden_size

    @property
    def cue_length(self):
        return self._cue.shape[1]

    @property
    def head_params(self):
        return self._model.get_output_embeddings().weight.numel()

    def freeze(self):
        self._model.requires_grad_(False).eval()

    def use_float32(self):
        self._model.float()

    def _capture(self, module, inputs, output):
        self._hidden = output[0] if isinstance(output, tuple) else output

    def params(self):
        return [p for adapter in self._adapters for p in adapter.cue]

    def _set_mode(self, mode):
        if mode not in ('cue', 'off'):
            raise ValueError(f"unknown adapter mode {mode!r}, expected 'cue' or 'off'")
        for adapter in self._adapters:
            adapter.select(mode)

    def mark_tokens(self, mark):
        return list(self._marks[mark])

    def state_dict(self):
        return {'lora': [adapter.export() for adapter in self._adapters]}

    @torch.no_grad()
    def load_state_dict(self, state):
        check_reader_args(state.get('args', {}))
        if state.get('stream') is not None:
            raise ValueError('unsupported checkpoint option --stream')
        for adapter, saved in zip(self._adapters, state['lora'], strict=True):
            adapter.restore(saved)

    @torch.no_grad()
    def total_size(self):
        """Return the joint Frobenius norm of the unscaled adapter products B @ A."""
        return float(torch.sqrt(sum(adapter.size() ** 2 for adapter in self._adapters)))

    @torch.no_grad()
    def extend(self, ids, cache):
        self._set_mode('off')
        if cache is None:
            cache = _cache.create(self._model.config)
        return self._model(input_ids=torch.tensor([ids], device=self.dev), past_key_values=cache,
                           use_cache=True, logits_to_keep=1).past_key_values

    def _cue_forward(self, ids_BL, cache, adapter, **kwargs):
        self._set_mode(adapter)
        try:
            self._model(input_ids=ids_BL, past_key_values=cache, use_cache=True, logits_to_keep=1, **kwargs)
            hidden, self._hidden = self._hidden, None
            return hidden[:, -1].float()
        finally:
            self._set_mode('off')

    def branch_batch(self, items, adapter='cue'):
        cache, lengths, maximum = _cache.batch(items, self.dev)
        batch, count = len(items), self.cue_length
        mask = torch.ones(batch, maximum + count, dtype=torch.long, device=self.dev)
        for i, length in enumerate(lengths):
            mask[i, :maximum-length] = 0
        positions = torch.tensor(lengths, device=self.dev)[:, None] + torch.arange(count, device=self.dev)[None]
        return self._cue_forward(self._cue.expand(batch, -1), cache, adapter, attention_mask=mask, position_ids=positions)

    def branch(self, cache, adapter='cue'):
        fresh = _cache.rebuild(cache, _cache.snapshot(cache), self.dev)
        return self._cue_forward(self._cue, fresh, adapter)[0]

    def read(self, prompt, response, end, positions):
        """Cache the requested response positions and the endpoint."""
        return _ReadHandle(self, prompt, response, end, positions)

    def cue(self, items, adapter='cue', grad=False):
        """Return one float32 cue state per (handle, response position). None selects the try's end."""
        caches = [handle._cue_source(position) for handle, position in items]
        with torch.set_grad_enabled(grad):
            return self.branch_batch(caches, adapter=adapter)


def extraction_encoder(saved, device, **kwargs):
    """Build the extraction encoder and load the cue adapter if supplied. The caller selects the mode at read time."""
    if saved is None:
        return Encoder(dev=device, **kwargs)
    rank = saved["lora"][0][0].shape[0]
    encoder = Encoder(r=rank, alpha=rank, dev=device, **kwargs)
    encoder.load_state_dict(saved)
    return encoder


class _ReadHandle:
    def __init__(self, encoder, prompt, response, end, positions):
        cache = encoder.extend(prompt, None)
        self._snapshots = {0: _cache.snapshot(cache, offload=True)}
        previous = 0
        for position in sorted(positions):
            cache = encoder.extend(response[previous:position], cache)
            self._snapshots[position] = _cache.snapshot(cache, offload=True)
            previous = position
        if end > previous:
            cache = encoder.extend(response[previous:end], cache)
        self._final = cache

    def _cue_source(self, position):
        return self._final, None if position is None else self._snapshots[position]
