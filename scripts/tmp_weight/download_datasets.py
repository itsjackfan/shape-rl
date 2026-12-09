"""Download SuperGPQA, PRM800K, HLE and AIME (1983-2025) into the repo's prompt/answer parquet format.

Each row: prompt_id, source, suite, messages (chat with the boxed-answer instruction), answer, meta (JSON).
Multiple-choice questions list lettered options and ask for the letter in the box.
PRM800K keeps one row per distinct MATH problem and stores the human step ratings in meta.

Usage: python scripts/tmp_weight/download_datasets.py OUTPUT_DIR [--hf-token TOKEN]
"""
import ast
import json
import sys
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from shape_rl.data import MATH_PROMPT, prompt_id

LETTERS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
MC_PROMPT = ("{q}\n\nOptions:\n{options}\nPlease reason step by step, and put the letter of your final answer "
             "within \\boxed{{}}.")
TEXT_PROMPT = ("{q}\n\nOptions:\n{options}\nPlease reason step by step, and put the full text of your final answer "
               "(not its letter) within \\boxed{{}}.")


def chat(text):
    return [{'role': 'user', 'content': text}]


def rows(source, suite, items):
    out = []
    for text, answer, meta in items:
        messages = chat(text)
        out.append(dict(prompt_id=prompt_id(messages), source=source, suite=suite, messages=messages,
                        answer=str(answer).strip(), meta=json.dumps(meta)))
    return pd.DataFrame(out).drop_duplicates('prompt_id')


def supergpqa(token, text=False):
    path = hf_hub_download('m-a-p/SuperGPQA', 'SuperGPQA-all.jsonl', repo_type='dataset', token=token)
    items = []
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        options = row['options'] if isinstance(row['options'], list) else ast.literal_eval(row['options'])
        listed = '\n'.join(f'{LETTERS[i]}. {option}' for i, option in enumerate(options))
        prompt = (TEXT_PROMPT if text else MC_PROMPT).format(q=row['question'], options=listed)
        items.append((prompt, row['answer'] if text else row['answer_letter'],
                      dict(discipline=row['discipline'], field=row['field'], difficulty=row['difficulty'],
                           is_calculation=row['is_calculation'])))
    return rows('supergpqa_text' if text else 'supergpqa', 'text' if text else 'mcq', items)


def hle(token):
    path = hf_hub_download('cais/hle', 'data/test-00000-of-00001.parquet', repo_type='dataset', token=token)
    df = pd.read_parquet(path)
    df = df[(df.image == '') | df.image.isna()]
    items = [(MATH_PROMPT.format(q=r.question) if r.answer_type == 'exactMatch' else
              f"{r.question}\nPlease reason step by step, and put the letter of your final answer within \\boxed{{}}.",
              r.answer, dict(answer_type=r.answer_type, category=r.category, subject=r.raw_subject))
             for r in df.itertuples()]
    return rows('hle', 'hle', items)


def prm800k(token):
    items = {}
    for name in ('phase2_train.jsonl', 'phase2_test.jsonl', 'phase1_train.jsonl', 'phase1_test.jsonl'):
        path = hf_hub_download('tasksource/PRM800K', name, repo_type='dataset', token=token)
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            question = row['question']
            if not question.get('ground_truth_answer'):
                continue
            steps = [[dict(text=c['text'], rating=c['rating']) for c in (step.get('completions') or [])]
                     for step in (row.get('label') or {}).get('steps') or []]
            items.setdefault(question['problem'], (MATH_PROMPT.format(q=question['problem']),
                                                   question['ground_truth_answer'],
                                                   dict(file=name, labeled_trajectories=[])))
            items[question['problem']][2]['labeled_trajectories'].append(steps)
    return rows('prm800k', 'math', list(items.values()))


def aime(token):
    path = hf_hub_download('gneubig/aime-1983-2024', 'AIME_Dataset_1983_2024.csv', repo_type='dataset', token=token)
    df = pd.read_csv(path)
    items = [(MATH_PROMPT.format(q=r.Question), r.Answer, dict(year=int(r.Year), number=int(r._3), part=str(r.Part)))
             for r in df.itertuples()]
    path = hf_hub_download('math-ai/aime25', 'test.jsonl', repo_type='dataset', token=token)
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        items.append((MATH_PROMPT.format(q=row['problem']), row['answer'], dict(year=2025, id=row['id'])))
    return rows('aime', 'math', items)


def main():
    output = Path(sys.argv[1])
    token = sys.argv[sys.argv.index('--hf-token') + 1] if '--hf-token' in sys.argv else None
    output.mkdir(parents=True, exist_ok=True)
    builders = (('aime', aime), ('supergpqa', supergpqa), ('supergpqa_text', lambda t: supergpqa(t, text=True)),
                ('prm800k', prm800k), ('hle', hle))
    for name, build in builders:
        if (output / f'{name}.parquet').exists():
            continue
        try:
            df = build(token)
        except Exception as error:
            print(f'{name}: FAILED {type(error).__name__}: {str(error)[:200]}', file=sys.stderr)
            continue
        df.to_parquet(output / f'{name}.parquet', index=False)
        print(f'{name}: {len(df)} questions -> {output / name}.parquet', file=sys.stderr)


if __name__ == '__main__':
    main()
