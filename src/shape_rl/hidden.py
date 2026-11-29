"""Extract final normalized decoder states at selected token positions without storing every layer's output.
B batch rows, L sequence tokens, D hidden features, P requested positions per row."""
import torch
import transformers
from transformers import AutoConfig


def load_model(path, dtype=torch.bfloat16, **kw):
    """Load the architecture declared by the checkpoint and switch to evaluation mode."""
    cls = getattr(transformers, AutoConfig.from_pretrained(path).architectures[0])
    return cls.from_pretrained(path, dtype=dtype, **kw).eval()


def final_norm(model) -> torch.nn.Module:
    """Return the text decoder's final normalization layer, whose output feeds the language-model head."""
    return model.get_decoder().norm


@torch.no_grad()
def states_at(model, input_ids_BL, attention_mask_BL, pos_BP) -> torch.Tensor:
    """Gather states at the requested positions into a (B, P, D) tensor while computing logits at only the last
    position."""
    cap = {}
    handle = final_norm(model).register_forward_hook(lambda m, i, o: cap.__setitem__("x_BLD", o))
    try:
        model(input_ids=input_ids_BL, attention_mask=attention_mask_BL, logits_to_keep=1, use_cache=False)
    finally:
        handle.remove()
    x_BLD = cap["x_BLD"]
    return torch.gather(x_BLD, 1, pos_BP[..., None].expand(-1, -1, x_BLD.shape[-1]))
