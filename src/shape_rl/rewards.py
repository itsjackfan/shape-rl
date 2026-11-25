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
