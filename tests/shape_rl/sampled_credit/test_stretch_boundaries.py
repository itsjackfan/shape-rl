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


def test_forward_window_uses_no_later_text_to_accept_an_earlier_line(ends):
    prefix = ["a", "b", "\n", "c", "d"]
    for tail in (["\n", "\n"], ["e", "\n", "f"]):
        cuts = ends(prefix + tail)
        assert cuts[0].end == (6 if tail[0] == "\n" else 7)
        assert cuts[0].kind == "line"
        assert ends((prefix + tail)[:cuts[0].end])[0] == cuts[0]
    assert [(b.end, b.kind) for b in ends(prefix + ["e"])] == [(6, "fragment")]


@pytest.mark.parametrize("pieces, expected", [
    (["A", "B\n", "\n", "tail"], 3),
    (["A", "B", "C\r\n", " \t\r", "\n", "tail"], 5),
    (["A", "B", "\n\n  suffix", "next\n", "\n"], 5),
])
def test_blank_lines_cross_tokens_and_only_qualify_at_the_last_character(pieces, expected, ends):
    first = ends(pieces)[0]
    assert (first.end, first.kind, first.paragraph_end) == (expected, "paragraph", True)


def test_fixed_grid_keeps_the_remainder_and_line_rule_restarts_at_each_accepted_end(ends):
    ids = ["x", "x\nmore", "q\n", "z\n", "z", "z\n", "tail"]
    assert [(b.end, b.kind) for b in ends(ids, "line", 2)] == [(3, "line"), (6, "line"), (7, "fragment")]
    assert [(b.end, b.kind) for b in ends(ids, "fixed", 2)] == [
        (2, "fixed"), (4, "fixed"), (6, "fixed"), (7, "fragment")]
    assert ends([], "fixed") == []


@pytest.mark.parametrize("opening,closing", [(r"\[", r"\]"), ("$$", "$$"), (r"\begin{align*}", r"\end{align*}")])
def test_explicit_display_can_span_tokens_and_blank_lines(opening, closing, ends):
    ids = [opening[:1], opening[1:] + "\n", "\n", "math\n", closing + "\n", "\n"]
    assert ends(ids, "line", 2)[0].end == 5
    assert ends(ids, "paragraph", 2, 6)[0].end == 6
    assert ends(ids, "fixed", 2)[0].in_display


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


def test_paragraph_window_accepts_a_line_at_its_upper_limit(ends):
    cuts = ends(["a", "b", "c", "d", "e\n", "tail"], target=3, window=2)
    assert [(cut.end, cut.kind) for cut in cuts] == [(5, "line"), (6, "fragment")]


def test_unclosed_display_suppresses_later_lines_and_marks_final_fragment(ends):
    cuts = ends(["a", "b\n", "$$", "math\n", "\n", "tail\n"], "line", 2)
    assert [(cut.end, cut.kind, cut.in_display) for cut in cuts] == [
        (2, "line", False), (6, "fragment", True),
    ]
