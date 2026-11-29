"""Graders. `grade` outcome codes: 1 / 0 = finished response graded by its last \\boxed answer (no box = 0); -1 = truncated
(outcome unknown). The RL reward (`Correctness`) and the offline labels (rollout.py) both use `grade`."""
import re
from functools import lru_cache

from math_verify import parse, verify


def _boxed_at(text: str, i: int) -> tuple[int, str] | None:
    """(end index, argument) of the \\boxed that starts at text[i]: the brace-matched {...} group, or for `\\boxed 5` (no
    brace) the next run of characters up to white space or `$`, without trailing `.,;`. None if the group is not closed,
    there is no argument, or `\\boxed` is part of a longer macro name."""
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
    if k == j:  # `\boxed` followed by a non-space, non-brace character (for example `\boxed}`): no argument
        return None
    arg = re.match(r"[^\s$]*", text[k:]).group(0).rstrip(".,;")
    return (k + len(arg), arg) if arg else None


def last_boxed(text: str) -> str | None:
    """Argument of the last \\boxed (forms: see _boxed_at). None if there is no \\boxed or the last one has no argument."""
    i = text.rfind("\\boxed")
    b = _boxed_at(text, i) if i >= 0 else None
    return b[1] if b else None


def first_boxed(text: str) -> tuple[int, str] | None:
    """(end index, argument) of the first complete \\boxed answer in text, or None. The first-answer rule (project decision,
    2026-11-11): a response ends at its first boxed answer and that answer is graded, because the model often keeps
    writing after it and sometimes repeats the box up to the token cap."""
    i = text.find("\\boxed")
    while i >= 0:
        b = _boxed_at(text, i)
        if b:
            return b
        i = text.find("\\boxed", i + 1)
    return None


@lru_cache(maxsize=1 << 16)
def _match(gold: str, pred: str) -> bool:
    return verify(parse(f"${gold}$"), parse(f"${pred}$"))


def grade(text: str, finished: bool, gold: str) -> int:
    """1/0 for a finished response by its last \\boxed answer (no box = 0); -1 = truncated (outcome unknown)."""
    if not finished:
        return -1
    pred = last_boxed(text)
    return int(pred is not None and _match(gold, pred))


def stop_ids(tok, model_path) -> set:
    """Token ids that end a response, as TRL and vLLM use them: the tokenizer's eos + the eos ids of generation_config.json,
    or of the model config when that file is missing (Qwen3.5-4B: <|im_end|> + <|endoftext|>)."""
    from transformers import AutoConfig, GenerationConfig

    try:
        eos = GenerationConfig.from_pretrained(model_path).eos_token_id
    except OSError:  # no generation_config.json: transformers and vLLM fall back to the model config
        eos = AutoConfig.from_pretrained(model_path).get_text_config().eos_token_id
    return {tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}


class Correctness:
    """RL reward: 1 if `grade` = 1, else 0 (wrong, no box, or truncated = the completion does not end with a stop id).
    TRL passes the decoded completion (special tokens skipped) and its token ids."""

    __name__ = "correctness"

    def __init__(self, model_path: str):
        from transformers import AutoTokenizer

        self.stops = stop_ids(AutoTokenizer.from_pretrained(model_path), model_path)

    def __call__(self, completions, answer, completion_ids, **kwargs) -> list[float]:
        return [float(grade(c[-1]["content"], len(ids) > 0 and ids[-1] in self.stops, a) == 1)
                for c, a, ids in zip(completions, answer, completion_ids)]


def _first_box(tok, ids, stops):
    """(content tokens, their text, (box start char, box end char, argument) of the first nonempty box or None)."""
    content = ids[:-1] if len(ids) and ids[-1] in stops else ids
    text = tok.decode(content, clean_up_tokenization_spaces=False)
    for match in re.finditer(r"\\boxed", text):
        box = _boxed_at(text, match.start())
        if box and box[1].strip():
            return content, text, (match.start(), *box)
    return content, text, None


def first_answer(tok, ids, stops):
    """Token offsets (start, exclusive end) and argument of the first nonempty box."""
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


def answer_matches(gold, argument):
    """The historical first-answer grader counts a parser failure as a failed match."""
    try:
        return _match(str(gold), argument)
    except Exception:
        return False


def first_grade(gold, argument):
    return float(argument is not None and answer_matches(gold, argument))


class FirstBoxCorrectness:
    """Share the generation's token boundaries between the reward and the TRL loss."""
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
        """The same grade from one decode per try, without the token offsets that only the loss mask needs."""
        boxes = (_first_box(self.tokenizer, ids, self.stops)[2] for ids in completion_ids)
        return [first_grade(gold, box and box[2]) for gold, box in zip(answer, boxes)]

    @staticmethod
    def loss_mask(completion_ids, boxes):
        return [[1] * end + [0] * (len(ids) - end) for ids, (_, end, _) in zip(completion_ids, boxes)]
