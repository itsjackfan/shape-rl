"""Forward-only stretch ends on exclusive completion-token offsets."""
import re
from functools import lru_cache
from typing import NamedTuple


class Boundary(NamedTuple):
    end: int
    kind: str  # paragraph, line, fixed, or fragment
    paragraph_end: bool
    in_display: bool


# Explicit display syntax in model prose. Escaped dollars/backslashes are literals.
_ENV = r"(?:equation|align|alignat|flalign|gather|multline|displaymath|eqnarray)\*?"
_DELIMITER = re.compile(r"\\\\|\\\$|\$\$|\\\[|\\\]|\\(?:begin|end)\{" + _ENV + r"\}")
_BLANK = re.compile(r"\n[ \t]*\r?\n\Z")


def _display(text, closing):
    for match in _DELIMITER.finditer(text):
        mark = match[0]
        if closing:
            if mark == closing:
                closing = ""
        elif mark in ("$$", r"\["):
            closing = "$$" if mark == "$$" else r"\]"
        elif mark.startswith(r"\begin"):
            closing = mark.replace("begin", "end", 1)
    return closing


@lru_cache(maxsize=131072)
def _piece(tokenizer, token):
    # ByteLevel is byte-concatenative. UTF-8 replacement can affect non-ASCII
    # characters across tokens, but none of the syntax above uses those bytes.
    return tokenizer.decode([token], clean_up_tokenization_spaces=False)


def fixed_ends(before, spacing):
    """Positive fixed-grid prefix lengths strictly below the exclusive limit."""
    return range(spacing, before, spacing)


def _marks(ids, tokenizer, grid):
    """Inspect line ends, grid positions and EOF. Never read beyond the yielded end."""
    pending, closing, previous_break = [], "", ""
    grid_ends = fixed_ends(len(ids) + 1, grid) if grid else ()
    for end, token in enumerate(ids, 1):
        piece = _piece(tokenizer, int(token))
        pending.append(piece)
        line = piece.endswith("\n")
        if not (line or end == len(ids) or end in grid_ends):
            continue
        text = "".join(pending)
        state = _display(text, closing)
        paragraph = line and bool(_BLANK.search(previous_break + text))
        yield end, line, paragraph, bool(state)
        if line:
            pending.clear()
            closing, previous_break = state, "\n"


def _select(marks, rule, target, window):
    start = last = 0
    for last, line, paragraph, display in marks:
        width = last - start
        if width < target:
            continue
        if rule == "fixed":
            if width != target:
                continue
        elif display or not line or (rule == "paragraph" and not paragraph and width < target + window):
            continue
        kind = ("paragraph" if paragraph else "line") if rule == "paragraph" else rule
        yield Boundary(last, kind, paragraph, display)
        start = last
    if last > start:
        yield Boundary(last, "fragment", paragraph, display)


def validate_rule(rule, target, window):
    if rule not in {"paragraph", "line", "fixed"} or target <= 0 or window < 0:
        raise ValueError("expected paragraph, line or fixed, positive target and nonnegative window")


def stretch_boundaries(ids, tokenizer, rule="paragraph", target=1024, window=256):
    """Yield exclusive ends. Use ids[:end] for a read and consecutive ends for credit.

    Supply a ByteLevel tokenizer and completion content (strip a terminal stop ID). Only LF and CRLF
    terminate lines. A blank line may contain spaces/tabs. The paragraph
    window includes both limits. The last nonempty remainder is a fragment.
    Text-aligned cuts skip recognized open displays. Fixed cuts preserve the
    exact grid and flag open displays. This is a delimiter scan, not a TeX
    interpreter: custom macros, Markdown code and malformed markup can differ.
    """
    validate_rule(rule, target, window)
    return _select(_marks(ids, tokenizer, target if rule == "fixed" else 0), rule, target, window)
