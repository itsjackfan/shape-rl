"""Estimate one decoder forward pass as 2 P L + 2 F A L (L + 1) operations for L real tokens.
L includes the prompt and generated tokens, including tokens later masked out of the loss. P approximates the
active weights per token. Routed experts contribute the fraction selected per token, shared experts count in full,
and the output projection counts once even with tied embeddings. Embedding lookups and vision weights are excluded.
F counts full-attention layers. A is the number of query heads times the width of one head.
Each token attends to itself and all earlier tokens.
The second term counts both query-key scores and weighted values over those causal pairs.

Cached generation costs one forward over the combined length. Each scoring pass adds one, and a training pass
with backward costs three forward equivalents. The trainer adds the estimator's own operations separately.
The budget excludes offline dataset construction, checkpoint recomputation, and separate costs for normalization,
softmax, activations and linear-attention state updates."""
from contextlib import contextmanager

import torch
import transformers
from transformers import AutoConfig
from transformers.integrations import deepspeed as hf_deepspeed


@contextmanager
def _no_zero3():
    """Disable parameter partitioning while measuring shapes so numel counts full weights."""
    ref = hf_deepspeed._hf_deepspeed_config_weak_ref
    hf_deepspeed._hf_deepspeed_config_weak_ref = None
    try:
        yield
    finally:
        hf_deepspeed._hf_deepspeed_config_weak_ref = ref


class FlopModel:
    def __init__(self, model_path: str):
        config = AutoConfig.from_pretrained(model_path)
        with torch.device("meta"), _no_zero3():
            model = getattr(transformers, config.architectures[0])._from_config(config)
        tc = config.get_text_config()
        frac = (tc.num_experts_per_tok / tc.num_experts) if getattr(tc, "num_experts", None) else 1.0
        P = 0
        for name, p in model.named_parameters():
            if "visual" in name or "embed_tokens" in name:
                continue
            P += p.numel() * (frac if ".experts." in name and "shared" not in name else 1.0)
        # Count the output projection even when its weights are tied to the embeddings.
        if not any(n.startswith("lm_head") for n, _ in model.named_parameters()):
            P += tc.vocab_size * tc.hidden_size
        types = getattr(tc, "layer_types", None) or ["full_attention"] * tc.num_hidden_layers
        self.P, self.F = float(P), sum(t == "full_attention" for t in types)
        self.A = tc.num_attention_heads * (getattr(tc, "head_dim", None) or tc.hidden_size // tc.num_attention_heads)

    def forward(self, lengths: torch.Tensor) -> float:
        """Sum forward costs over unpadded lengths, including both prompt and completion tokens."""
        L = lengths.double()
        return float((2 * self.P * L + 2 * self.F * self.A * L * (L + 1)).sum())
