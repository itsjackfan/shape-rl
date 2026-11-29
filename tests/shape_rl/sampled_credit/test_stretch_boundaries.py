"""Test where line, paragraph, and fixed-length rules cut byte-level token sequences. Each end offset is exclusive."""
import pytest
from tokenizers import Tokenizer, decoders, models
from transformers import PreTrainedTokenizerFast

from shape_rl.stretch_boundaries import stretch_boundaries


@pytest.fixture
def ends(byte_tokens):
    def scan(pieces, rule="paragraph", target=3, window=2, tok=None):
        if tok is None:
            tok, ids = byte_tokens(pieces)
        else:
            ids = pieces
        return list(stretch_boundaries(ids, tok, rule, target, window))
    return scan


def test_qwen_byte_decoder_with_split_unicode_and_escaped_display(ends):
    # UTF-8 bytes C3 A9 encode é across two tokens. The byte-level decoder maps Ċ to a newline.
    vocab = {v: i for i, v in enumerate(["Ã", "©Ċ", "Ċ", "Ċx", "\\\\[Ċ"])}
    backend = Tokenizer(models.BPE(vocab, []))
    backend.decoder = decoders.ByteLevel()
    tok = PreTrainedTokenizerFast(tokenizer_object=backend)
    assert tok.decode([0, 1, 2]) == "é\n\n"
    marks = ends([0, 1, 2, 3, 4], target=2, window=1, tok=tok)
    assert [(b.end, b.kind) for b in marks] == [(3, "paragraph"), (5, "fragment")]
    assert ends([3, 4], "line", 1, tok=tok)[0].end == 2
