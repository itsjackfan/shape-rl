"""Check precision in saved cue states, the hidden states at the end of a short answer prompt appended to a response."""

from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from credit import encoder, evaluate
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


def test_forward_precision_in_saved_cues(tmp_path, monkeypatch):
    reader = encoder.Encoder
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1])

    def cpu_reader(dev, **kwargs):
        return reader(dev="cpu", model=ProjectionModel(), tokenizer=tokenizer, read_layer=1, **kwargs)

    monkeypatch.setattr(encoder, "Encoder", cpu_reader)
    monkeypatch.setattr(evaluate.kernels, "FAST", False)
    monkeypatch.setattr(evaluate, "find_spec", lambda name: None)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_device", lambda dev: None)
    monkeypatch.setenv("WORLD_SIZE", "1")
    points = [PointTask("p-0", [1], [2], [1])]
    refs = [ReferenceTask(("p", 0), [1], [2], 1)]
    monkeypatch.setattr(evaluate, "tasks", lambda which: (points, refs))

    # Adding delta to 1 rounds back to 1 in bfloat16. Rounding delta itself also discards its low bit.
    delta = 2**-10 + 2**-19
    checkpoint = tmp_path / "reader.pt"
    torch.save({"lora": [(torch.ones(1, 1), torch.tensor([[delta]]))]}, checkpoint)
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


def test_float32_refuses_pinned_kernels(monkeypatch):
    monkeypatch.setattr(evaluate.kernels, "FAST", True)
    with pytest.raises(ValueError, match="FLA_DIR"):
        evaluate.main(["extract", "old", "unused.pt", "unused", "--precision", "float32"])


def test_score_refuses_mixed_forward_precisions(tmp_path):
    checkpoint = tmp_path / "reader.pt"
    torch.save({}, checkpoint)
    # Scoring treats a shard with no precision field as bfloat16.
    np.savez(tmp_path / "states_old_0.npz", kernels="torch")
    np.savez(tmp_path / "states_old_1.npz", kernels="torch", precision="float32")
    with pytest.raises(ValueError, match="different precisions"):
        evaluate.score("old", tmp_path, checkpoint, checkpoint, tmp_path / "score.json")
