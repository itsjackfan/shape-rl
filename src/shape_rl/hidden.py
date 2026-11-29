"""Load the decoder architecture named by a checkpoint."""
import torch
import transformers
from transformers import AutoConfig


def load_model(path, dtype=torch.bfloat16, **kw):
    """Load the architecture declared by the checkpoint and switch to evaluation mode."""
    cls = getattr(transformers, AutoConfig.from_pretrained(path).architectures[0])
    return cls.from_pretrained(path, dtype=dtype, **kw).eval()
