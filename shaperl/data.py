"""SuperGPQA prompts, answer extraction, and paragraph chunks of a response."""
import hashlib
import json
import re
from bisect import bisect_left
from itertools import accumulate
from pathlib import Path

LETTERS = 'ABCDEFGHIJ'
INSTRUCTION = '\n\nPlease reason step by step, and put the letter of your final answer within \\boxed{}.'


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w') as f:
        f.writelines(json.dumps(row) + '\n' for row in rows)


def bucket(text):
    """A fixed pseudo-random number in [0, 1) for a string."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) / 2**32


def supergpqa(tokenizer, test_share=1 / 3, min_options=4):
    """SuperGPQA questions without calculation; whole fields are held out for testing."""
    from datasets import load_dataset
    rows = []
    for r in load_dataset('m-a-p/SuperGPQA', split='train'):
        if r['is_calculation'] or not min_options <= len(r['options']) <= len(LETTERS):
            continue
        options = '\n'.join(f'{LETTERS[i]}. {o}' for i, o in enumerate(r['options']))
        messages = [dict(role='user', content=r['question'] + '\n\n' + options + INSTRUCTION)]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        split = 'test' if bucket(r['field']) < test_share else 'train'
        rows.append(dict(id=r['uuid'], field=r['field'], split=split, prompt=prompt, options=len(r['options']), answer=r['answer_letter']))
    return rows


def last_boxed(text):
    start = text.rfind('\\boxed{')
    while start >= 0:
        depth = 0
        for i in range(start + 6, len(text)):
            depth += (text[i] == '{') - (text[i] == '}')
            if depth == 0:
                return text[start + 7:i]
        start = text.rfind('\\boxed{', 0, start)
    return None


def boxed_letter(text):
    """The option letter of the last complete \\boxed{...}, or '-' when there is none."""
    box = last_boxed(text)
    m = box and re.match(r'(?:\\text(?:bf|rm)?\{|\\mathrm\{|\(|\{|\s)*([A-J])(?![A-Za-z])', box)
    return m.group(1) if m else '-'


def paragraph_breaks(pieces, min_tokens=24):
    """Token offsets after each paragraph break before the first boxed answer, or None when nothing is boxed.
    pieces are the decoded tokens of a response."""
    text = ''.join(pieces)
    if '\\boxed' not in text:
        return None
    boxed = bisect_left(list(accumulate(map(len, pieces))), text.index('\\boxed') + len('\\boxed'))
    return [k + 1 for k, p in enumerate(pieces[:boxed]) if '\n\n' in p and k + 1 >= min_tokens]


def chunk_ends(pieces, max_chunks=8, min_tokens=24):
    """Paragraph breaks thinned to at most max_chunks chunks of similar length."""
    breaks = paragraph_breaks(pieces, min_tokens)
    if breaks is None or len(breaks) < 3:
        return None
    last, ends = breaks[-1], []
    for j in range(1, max_chunks):
        nearest = min(breaks[:-1], key=lambda b: abs(b - last * j / max_chunks))
        if (not ends or nearest - ends[-1] >= min_tokens) and last - nearest >= min_tokens:
            ends.append(nearest)
    return ends + [last] if len(ends) >= 2 else None
