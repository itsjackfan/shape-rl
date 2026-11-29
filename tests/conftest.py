"""Provide temporary training configurations and a tokenizer for tests with explicit token boundaries."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

CONFIGS = str(Path(__file__).parents[1] / "configs")


@pytest.fixture
def cfg_factory(tmp_path, monkeypatch):
    """Return a config factory that writes outputs under tmp_path and disables remote tracking."""
    monkeypatch.setenv("WANDB_MODE", "disabled")

    def make(name="train", overrides=(), logged=True):
        log = tmp_path / "EXPERIMENT_LOG.md"
        overrides = ["exp=test-exp", "ablation=abl", f"output_root={tmp_path / 'outputs'}", f"log_path={log}", "wandb.mode=disabled", *overrides]
        with initialize_config_dir(config_dir=CONFIGS, version_base=None):
            cfg = compose(name, overrides=overrides)
        if logged:
            log.write_text(f"## {cfg.exp} (branch: {cfg.exp})\nq\n- 2026-10-31 12:00 EST — {cfg.ablation}: test\n")
        return cfg

    return make


@pytest.fixture
def byte_tokens():
    """Return a factory that maps each distinct ASCII piece to one byte-level token and preserves whitespace."""
    from tokenizers import Tokenizer, decoders, models
    from transformers import PreTrainedTokenizerFast

    def make(pieces):
        alphabet = str.maketrans({" ": "Ġ", "\n": "Ċ", "\r": "č", "\t": "ĉ"})
        tokens = [piece.translate(alphabet) for piece in pieces]
        vocab = {token: index for index, token in enumerate(dict.fromkeys(tokens))}
        backend = Tokenizer(models.BPE(vocab, []))
        backend.decoder = decoders.ByteLevel()
        return PreTrainedTokenizerFast(tokenizer_object=backend), [vocab[token] for token in tokens]

    return make
