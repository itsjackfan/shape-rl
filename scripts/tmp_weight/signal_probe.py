"""Measure question diversity and paragraph-chunk credit diversity for a dataset parquet under the base policy.

Stage 1: 8 draws per question -> success-rate histogram (question diversity; mixed questions carry GRPO signal).
Stage 2: for mixed questions, take one correct and one incorrect draw, cut them at paragraph boundaries, sample
8 continuations per boundary -> per-chunk credit = success(after) - success(before) (chunk diversity).

Usage: python scripts/tmp_weight/signal_probe.py DATA.parquet OUTPUT_DIR [--questions N] [--chunk-questions M]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from transformers import AutoTokenizer

from shape_rl import paths
from shape_rl.data import chat_prompt_ids
from shape_rl.rewards import first_answer, first_grade, stop_ids
from shape_rl.rollout import Engine
from shape_rl.stretch_boundaries import stretch_boundaries

DRAWS = 8


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--questions', type=int, default=300)
    parser.add_argument('--chunk-questions', type=int, default=48)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    with initialize_config_dir(config_dir=str(paths.ROOT / 'configs'), version_base=None):
        cfg = compose('rollout', overrides=['model.max_new_tokens=16384'])
    cfg.seed = args.seed
    rows = pd.read_parquet(args.data).sample(frac=1.0, random_state=args.seed).head(args.questions)
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    stops = stop_ids(tok, cfg.model.path)
    engine = Engine(cfg, stops)
    cap = cfg.model.max_new_tokens
    args.output.mkdir(parents=True, exist_ok=True)

    keys = list(rows.prompt_id)
    prompts = dict(zip(keys, (chat_prompt_ids(tok, list(m), cfg.model.chat_template_kwargs) for m in rows.messages)))
    gold = dict(zip(keys, rows.answer))
    samples = {}
    engine.run([prompts[k] for k in keys], DRAWS, [cap] * len(keys), 1.0, keys,
               lambda key, outs: samples.__setitem__(key, outs), lambda: None)
    grade = lambda key, ids: first_grade(gold[key], first_answer(tok, ids, stops)[2])
    successes = {k: [grade(k, ids) for ids, _ in samples[k]] for k in keys}
    rates = {k: sum(v) / DRAWS for k, v in successes.items()}
    histogram = Counter(sum(successes[k]) for k in keys)
    mixed = [k for k in keys if 0 < sum(successes[k]) < DRAWS]
    stage1 = dict(questions=len(keys), draws=DRAWS, mean_success=sum(rates.values()) / len(keys),
                  successes_histogram={str(n): histogram.get(n, 0) for n in range(DRAWS + 1)},
                  mixed_fraction=len(mixed) / len(keys),
                  mean_length=sum(len(ids) for k in keys for ids, _ in samples[k]) / (DRAWS * len(keys)))
    (args.output / 'stage1.json').write_text(json.dumps(stage1, indent=1))
    print(json.dumps(stage1), flush=True)

    # Stage 2: branch from paragraph boundaries of one correct and one incorrect response per mixed question.
    points, point_keys, point_prompts = [], [], []
    for key in mixed[:args.chunk_questions]:
        for want in (1, 0):
            ids, _ = next((ids, s) for (ids, s), ok in zip(samples[key], successes[key]) if ok == want)
            content = ids[:-1] if ids[-1] in stops else ids
            start = first_answer(tok, ids, stops)[0]
            content = content[:start]
            ends = [0, *(mark.end for mark in stretch_boundaries(content, tok))]
            for end in ends:
                points.append((key, want, end, ends))
                point_keys.append(f'{key}/{want}/{end}')
                point_prompts.append(prompts[key] + content[:end])
    values = {}
    engine.run(point_prompts, DRAWS, [cap - (len(p) - len(prompts[k.split("/")[0]])) for p, k in
                                      zip(point_prompts, point_keys)], 1.0, point_keys,
               lambda pk, outs: values.__setitem__(pk, sum(grade(pk.split('/')[0], ids) for ids, _ in outs) / DRAWS),
               lambda: None)
    records, credits = [], []
    for key, want, end, ends in points:
        index = ends.index(end)
        if index == 0:
            continue
        before, after = values[f'{key}/{want}/{ends[index - 1]}'], values[f'{key}/{want}/{end}']
        credit = after - before
        credits.append(credit)
        records.append(dict(prompt_id=key, correct_response=want, chunk=index, start=ends[index - 1], end=end,
                            before=before, after=after, credit=credit, base_rate=rates[key]))
    pd.DataFrame(records).to_parquet(args.output / 'chunks.parquet', index=False)
    absolute = sorted(abs(c) for c in credits)
    stage2 = dict(mixed_questions=len(mixed[:args.chunk_questions]), chunks=len(credits),
                  chunks_per_response=len(credits) / max(1, 2 * len(mixed[:args.chunk_questions])),
                  mean_abs_credit=sum(absolute) / max(1, len(absolute)),
                  share_abs_credit_over_0_25=sum(c >= .25 for c in absolute) / max(1, len(absolute)),
                  share_abs_credit_over_0_5=sum(c >= .5 for c in absolute) / max(1, len(absolute)),
                  share_zero=sum(c == 0 for c in absolute) / max(1, len(absolute)))
    (args.output / 'stage2.json').write_text(json.dumps(stage2, indent=1))
    print(json.dumps(stage2), flush=True)


if __name__ == '__main__':
    main()
