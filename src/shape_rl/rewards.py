"""Grade responses against reference answers and locate boxed-answer tokens for the training loss. The last-box reward
requires a stop token, while the first-box reward can score a complete answer even at the token cap."""
import re
from functools import lru_cache

from math_verify import parse, verify


def _boxed_at(text: str, i: int) -> tuple[int, str] | None:
    """Return the exclusive character end and parsed argument. Braces may enclose an empty string.
    Return None when the argument syntax cannot be parsed.
    The caller places i at the start of the box command. A letter immediately after the command makes it part of
    another macro. Accept nested braces or a whitespace-separated argument ending at whitespace or a dollar sign.
    For the unbraced form, strip trailing periods, commas and semicolons before computing the end offset."""
    j = i + len("\\boxed")
    if text[j:j + 1].isalpha():
        return None
    k = j + len(text[j:]) - len(text[j:].lstrip())
    if text[k:k + 1] == "{":
        depth = 0
        for e in range(k, len(text)):
            depth += {"{": 1, "}": -1}.get(text[e], 0)
            if depth == 0:
                return e + 1, text[k + 1:e]
        return None
    if k == j:
        return None
    arg = re.match(r"[^\s$]*", text[k:]).group(0).rstrip(".,;")
    return (k + len(arg), arg) if arg else None


def last_boxed(text: str) -> str | None:
    """Parse the last literal occurrence of \\boxed. Return its argument, or None if the occurrence is absent,
    invalid or incomplete, even when an earlier box is valid.
    """
    i = text.rfind("\\boxed")
    b = _boxed_at(text, i) if i >= 0 else None
    return b[1] if b else None


@lru_cache(maxsize=1 << 16)
def _match(gold: str, pred: str) -> bool:
    return verify(parse(f"${gold}$"), parse(f"${pred}$"), allow_set_relation_comp=True)


def grade(text: str, finished: bool, gold: str) -> int:
    """Return -1 for an unfinished response. Otherwise return 1 if last_boxed yields a correct answer and 0 if
    it yields an incorrect or missing answer."""
    if not finished:
        return -1
    pred = last_boxed(text)
    return int(pred is not None and _match(gold, pred))


def stop_ids(tok, model_path) -> set:
    """Combine the tokenizer and generation end-of-sequence IDs. Fall back to the text configuration for generation
    IDs."""
    from transformers import AutoConfig, GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(model_path).eos_token_id
    except OSError:
        eos = AutoConfig.from_pretrained(model_path).get_text_config().eos_token_id
    return {tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}


class Correctness:
    """Award one if the response ends with a stop token and last_boxed yields a correct answer. Otherwise award zero."""

    __name__ = "correctness"

    def __init__(self, model_path: str):
        from transformers import AutoTokenizer

        self.stops = stop_ids(AutoTokenizer.from_pretrained(model_path), model_path)

    def __call__(self, completions, answer, completion_ids, **kwargs) -> list[float]:
        return [float(grade(c[-1]["content"], len(ids) > 0 and ids[-1] in self.stops, a) == 1)
                for c, a, ids in zip(completions, answer, completion_ids)]


def _first_box(tok, ids, stops):
    """Return the content tokens, decoded text and first nonempty box as (start character, exclusive end, argument)."""
    content = ids[:-1] if len(ids) and ids[-1] in stops else ids
    text = tok.decode(content, clean_up_tokenization_spaces=False)
    for match in re.finditer(r"\\boxed", text):
        box = _boxed_at(text, match.start())
        if box and box[1].strip():
            return content, text, (match.start(), *box)
    return content, text, None


def first_answer(tok, ids, stops):
    """Return (start token, exclusive end token, argument) for the first nonempty box.
    If the box is missing, both offsets equal the full response length and the argument is None."""
    from bisect import bisect_left

    content, text, box = _first_box(tok, ids, stops)
    if box is None:
        return len(ids), len(ids), None

    def token_end(char_end):
        # A partial UTF-8 character can decode to a replacement character of the same length.
        prefix = text[:char_end]
        return bisect_left(range(len(content) + 1), True,
                           key=lambda n: tok.decode(content[:n], clean_up_tokenization_spaces=False).startswith(prefix))

    start, end, argument = box
    return token_end(start + 1) - 1, token_end(end), argument


def _text(answer: str) -> str:
    text = re.sub(r"\\(?:text|mathrm|textbf)\{([^}]*)\}", r"\1", str(answer)).lower()
    text = re.sub(r"[^a-z0-9 ]+", " ", text)
    return " ".join(word for word in text.split() if word not in ("the", "a", "an"))


def text_matches(gold, argument) -> bool:
    """Worded answers: normalized equality, or near-equality for minor copying slips."""
    from difflib import SequenceMatcher

    gold_text, pred_text = _text(gold), _text(argument)
    if len(gold_text) < 4 or not re.search(r"[a-z]", gold_text):
        return False
    return gold_text == pred_text or SequenceMatcher(None, gold_text, pred_text).ratio() >= 0.9


def answer_matches(gold, argument):
    """Treat a parsing or verification exception as an incorrect answer."""
    try:
        return _match(str(gold), argument) or text_matches(gold, argument)
    except Exception:
        return text_matches(gold, argument)


def first_grade(gold, argument):
    return float(argument is not None and answer_matches(gold, argument))


class FirstBoxCorrectness:
    """Grade the first nonempty box and include tokens through its end in the loss. A missing box uses the full
    response."""
    __name__ = "correctness"

    def __init__(self, model_path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.stops = stop_ids(self.tokenizer, model_path)

    def boundaries(self, completion_ids):
        return [first_answer(self.tokenizer, ids, self.stops) for ids in completion_ids]

    def __call__(self, completion_ids, answer, first_box=None, **kwargs):
        boxes = self.boundaries(completion_ids) if first_box is None else first_box
        return [first_grade(gold, arg) for gold, (_, _, arg) in zip(answer, boxes)]

    def grade_ids(self, completion_ids, answer):
        """Grade token sequences without computing the offsets needed for the loss mask."""
        boxes = (_first_box(self.tokenizer, ids, self.stops)[2] for ids in completion_ids)
        return [first_grade(gold, box and box[2]) for gold, box in zip(answer, boxes)]

    @staticmethod
    def loss_mask(completion_ids, boxes):
        return [[1] * end + [0] * (len(ids) - end) for ids, (_, end, _) in zip(completion_ids, boxes)]
