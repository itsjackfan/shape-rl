"""Check precision in saved cue states, the hidden states at the end of a short answer prompt appended to a response."""

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from credit import encoder, evaluate, extract
from credit.data import PointTask, ReferenceTask


class ProjectionModel(nn.Module):
    """Pass each token through a scalar projection of weight one, independently of previous tokens."""

    def __init__(self):
        super().__init__()
        base = nn.Linear(1, 1, bias=False, dtype=torch.bfloat16)
        base.weight.fill_(1)
        self.layers = nn.Sequential(nn.Sequential(OrderedDict(q_proj=base)))
        self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(hidden_size=1, layer_types=[]))

    def get_decoder(self):
        return self

    def forward(self, input_ids, past_key_values, **kwargs):
        self.layers(input_ids[:, :, None].to(next(self.parameters()).dtype))
        return SimpleNamespace(past_key_values=past_key_values)


@pytest.mark.parametrize("mode", [True, "typo"])
@torch.no_grad()
def test_encoder_rejects_unknown_adapter_mode(mode):
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])
    reader = encoder.Encoder(dev="cpu", model=ProjectionModel(), tokenizer=tokenizer, read_layer=1)
    cache = reader.extend([1], None)
    with pytest.raises(ValueError, match="adapter mode"):
        reader.branch(cache, adapter=mode)


def test_forward_precision_in_saved_cues(tmp_path, monkeypatch):
    reader = encoder.Encoder
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])

    def cpu_reader(dev, **kwargs):
        return reader(dev="cpu", model=ProjectionModel(), tokenizer=tokenizer, read_layer=1, **kwargs)

    monkeypatch.setattr(encoder, "Encoder", cpu_reader)
    monkeypatch.setattr(extract.kernels, "FAST", False)
    monkeypatch.setattr(extract, "find_spec", lambda name: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setenv("WORLD_SIZE", "1")
    points = [PointTask("p-0", [1], [2], [1])]
    refs = [ReferenceTask(("p", 0), [1], [2], 1)]
    monkeypatch.setattr(extract, "tasks", lambda which: (points, refs))

    # Adding delta to 1 rounds back to 1 in bfloat16. Rounding delta itself also discards its low bit.
    delta = 2**-10 + 2**-19
    checkpoint = tmp_path / "reader.pt"
    torch.save({"lora": [(torch.ones(1, 1), torch.tensor([[delta]]))], "stream": None, "aux": None,
                "handle": None, "args": {"stream": False, "stream_rank": 16, "stream_prompt": 1}}, checkpoint)
    for name, flags in [("default", []), ("bfloat16", ["--precision", "bfloat16"]),
                        ("float32", ["--precision", "float32"])]:
        path = evaluate.main(["extract", "old", str(checkpoint), str(tmp_path / name), *flags])
        precision = "float32" if name == "float32" else "bfloat16"
        with np.load(path) as states:
            assert states["precision"] == precision
            assert states["kernels"] == "torch"
            for key in ("on", "aon", "off", "aoff"):
                adapted = key in ("on", "aon")
                expected = 1 + delta if adapted and precision == "float32" else 1
                np.testing.assert_array_equal(states[key], [[expected]])
