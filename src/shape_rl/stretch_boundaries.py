"""Scan a sampled response from left to right and mark exclusive token offsets. Each pair of consecutive offsets
delimits a span that can be scored without reading later tokens."""
import re
from functools import lru_cache
from typing import NamedTuple


class Boundary(NamedTuple):
    end: int
    kind: str
    paragraph_end: bool
    in_display: bool


# Escaped dollars and backslashes are literal text inside the delimiter scan.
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
    # Decoding one token can split a UTF-8 character. The delimiter scan uses only ASCII punctuation.
    return tokenizer.decode([token], clean_up_tokenization_spaces=False)


def fixed_ends(before, spacing):
    """Return positive multiples of spacing strictly below the cut position."""
    return range(spacing, before, spacing)


def _marks(ids, tokenizer, grid):
    """Yield token offsets and line, paragraph and math-display flags using only tokens through each offset."""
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
    """Pass content tokens with the terminal stop removed and a ByteLevel tokenizer. Use ids[:end] for a prefix.
    Width counts tokens since the previous cut. Line mode takes the first line end at width >= target.
    Paragraph mode takes a blank line at width >= target or any line end at width >= target + window.
    A line ends in LF or CRLF at a token boundary. Spaces and tabs may separate the two breaks of a blank line.
    Both text rules skip open recognized math displays. Fixed cuts retain their grid and flag open displays.
    The scan recognizes literal delimiters without expanding TeX macros. Leftover tokens form a final fragment."""
    validate_rule(rule, target, window)
    return _select(_marks(ids, tokenizer, target if rule == "fixed" else 0), rule, target, window)
