"""Branch a decoder cache at earlier token positions by saving recurrent states and reusing attention keys and values.

B batch size, H attention heads, L tokens, D head width.
"""
import copy

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicLayer, LinearAttentionLayer


class _RecurrentLayer(LinearAttentionLayer):
    def update_conv_state(self, conv_states, state_idx=0, conv_kernel_size=None, **kwargs):
        if not self.is_conv_states_initialized[state_idx]:
            self.lazy_initialization(conv_states=conv_states, state_idx=state_idx,
                                     conv_kernel_size=conv_kernel_size)
        if self.has_previous_state[state_idx]:
            full = torch.cat([self.conv_states[state_idx], conv_states], dim=-1)
        else:
            full = conv_states
            self.has_previous_state[state_idx] = True
            width = self.conv_kernel_size[state_idx]
            if full.shape[-1] < width:
                full = F.pad(full, (width - full.shape[-1], 0))
        tail = full[..., -self.conv_kernel_size[state_idx]:]
        self.conv_states[state_idx] = tail if torch.is_grad_enabled() else tail.clone()
        return full

    def update_recurrent_state(self, recurrent_states, state_idx=0, **kwargs):
        if not self.is_recurrent_states_initialized[state_idx]:
            self.lazy_initialization(recurrent_states=recurrent_states, state_idx=state_idx)
        self.recurrent_states[state_idx] = recurrent_states
        return recurrent_states


def create(config):
    return Cache(layers=[_RecurrentLayer() if kind == 'linear_attention' else DynamicLayer()
                         for kind in config.get_text_config().layer_types])


def keep(value, offload=True):
    if not offload or value.device.type == 'cpu':
        return value.clone()
    return torch.empty(value.shape, dtype=value.dtype, device='cpu', pin_memory=True).copy_(
        value, non_blocking=True)


def snapshot(cache, offload=False):
    """Save one entry per layer. Copy the convolution and recurrent tensors for a linear attention layer.
    For full attention, keep only the prefix length. Its keys and values remain a prefix of the final cache."""
    return [('lin', {k: keep(v, offload) for k, v in layer.conv_states.items()},
             {k: keep(v, offload) for k, v in layer.recurrent_states.items()})
            if isinstance(layer, LinearAttentionLayer) else ('att', int(layer.keys.shape[-2]))
            for layer in cache.layers]


def _copy_layer(layer):
    result = copy.copy(layer)
    if isinstance(layer, LinearAttentionLayer):
        for field in ('has_previous_state', 'is_conv_states_initialized',
                      'is_recurrent_states_initialized', 'conv_kernel_size'):
            setattr(result, field, dict(getattr(layer, field)))
    return result


def rebuild(final, snap, dev=None, leaves=None):
    """Restore a snapshot using slices of the final attention cache. If requested, collect recurrent gradient leaves."""
    layers = []
    for k, (layer, saved) in enumerate(zip(final.layers, snap)):
        result = _copy_layer(layer)
        if saved[0] == 'lin':
            result.conv_states = {i: v.to(dev, non_blocking=True) for i, v in saved[1].items()}
            result.recurrent_states = {i: v.to(dev, non_blocking=True) for i, v in saved[2].items()}
            if leaves is not None:
                cv = result.conv_states[0].detach().requires_grad_()
                rc = result.recurrent_states[0].detach().requires_grad_()
                result.conv_states, result.recurrent_states = {0: cv}, {0: rc}
                leaves.append((k, cv, rc))
        else:
            result.keys = layer.keys[..., :saved[1], :]
            result.values = layer.values[..., :saved[1], :]
        layers.append(result)
    return Cache(layers=layers)


def batch(items, dev, leaves=None):
    """Left-pad attention caches for a batch of branches. Return the cache, original lengths and padded length."""
    template = items[0][0]
    att = next(k for k, layer in enumerate(template.layers) if isinstance(layer, DynamicLayer))
    lengths = [int(f.layers[att].keys.shape[-2]) if s is None else s[att][1] for f, s in items]
    maximum = max(lengths)
    layers = []
    for k, layer in enumerate(template.layers):
        result = _copy_layer(layer)
        if isinstance(layer, LinearAttentionLayer):
            convs, recs = [], []
            for n, (final, saved) in enumerate(items):
                if saved is None:
                    cv, rc = final.layers[k].conv_states[0], final.layers[k].recurrent_states[0]
                else:
                    cv = saved[k][1][0].to(dev, non_blocking=True)
                    rc = saved[k][2][0].to(dev, non_blocking=True)
                    if leaves is not None:
                        cv, rc = cv.detach().requires_grad_(), rc.detach().requires_grad_()
                        leaves[n].append((k, cv, rc))
                convs.append(cv)
                recs.append(rc)
            result.conv_states, result.recurrent_states = {0: torch.cat(convs)}, {0: torch.cat(recs)}
        else:
            shape = (len(items), layer.keys.shape[1], maximum, layer.keys.shape[3])
            keys, values = layer.keys.new_zeros(shape), layer.values.new_zeros(shape)
            for n, ((final, _), length) in enumerate(zip(items, lengths)):
                keys[n, :, maximum-length:] = final.layers[k].keys[0, :, :length]
                values[n, :, maximum-length:] = final.layers[k].values[0, :, :length]
            result.keys, result.values = keys, values
        layers.append(result)
    return Cache(layers=layers), lengths, maximum


def leafify(final):
    """Detach the final cache for backpropagation and return float32 buffers that accumulate attention gradients."""
    buffers = {}
    for k, layer in enumerate(final.layers):
        if isinstance(layer, LinearAttentionLayer):
            layer.conv_states[0] = layer.conv_states[0].detach().requires_grad_()
            layer.recurrent_states[0] = layer.recurrent_states[0].detach().requires_grad_()
        else:
            pair = []
            for name in ('keys', 'values'):
                value = getattr(layer, name).detach().requires_grad_()
                buffer = torch.zeros(value.shape, dtype=torch.float32, device=value.device)
                def accumulate(tensor, buffer=buffer):
                    buffer.add_(tensor.grad)
                    tensor.grad = None
                value.register_post_accumulate_grad_hook(accumulate)
                setattr(layer, name, value)
                pair.append(buffer)
            buffers[k] = tuple(pair)
    return buffers
