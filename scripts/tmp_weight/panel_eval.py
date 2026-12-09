"""Answer-diverse validation panel and first-box checkpoint evaluation, following the archived +2.77 protocol.

select: sample 8 base-model draws over the hash-defined validation split; keep questions with mixed outcomes.
eval:   sample 4 draws per panel question from a checkpoint; score first-box success averaged over draws then questions.

Usage: python scripts/tmp_weight/panel_eval.py select --panel PANEL.json [--limit N]
       python scripts/tmp_weight/panel_eval.py eval --panel PANEL.json --pretrained CKPT --output DIR
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from hydra import compose, initialize_config_dir
from transformers import AutoTokenizer

from shape_rl import paths
from shape_rl.data import chat_prompt_ids, prompt_id, split_of
from shape_rl.rewards import first_answer, first_grade, stop_ids
from shape_rl.rollout import Engine, load_prompts


def draws(cfg, pretrained, rows, n, seed):
    tok = AutoTokenizer.from_pretrained(cfg.model.path)
    stops = stop_ids(tok, cfg.model.path)
    engine = Engine(cfg, stops, pretrained)
    keys = list(rows.prompt_id)
    prompts = [chat_prompt_ids(tok, m, cfg.model.chat_template_kwargs) for m in rows.messages]
    gold = dict(zip(keys, rows.answer))
    seeds = {key: seed ^ int(key[:8], 16) for key in keys}
    outcomes = {}

    def collect(key, samples):
        outcomes[key] = [dict(success=first_grade(gold[key], first_answer(tok, ids, stops)[2]),
                              length=len(ids), stopped=stopped) for ids, stopped in samples]

    engine.run(prompts, n, [cfg.model.max_new_tokens] * len(keys), 1.0, keys, collect, lambda: None, seeds=seeds)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['select', 'eval'])
    parser.add_argument('--panel', type=Path, required=True)
    parser.add_argument('--pretrained')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--limit', type=int, default=2000)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    with initialize_config_dir(config_dir=str(paths.ROOT / 'configs'), version_base=None):
        cfg = compose('rollout', overrides=['rollout.num_prompts=100000', 'model.max_new_tokens=16384'])
    cfg.seed = args.seed

    if args.command == 'select':
        rows = load_prompts(cfg)
        rows = rows[rows.split == 'val'].head(args.limit).reset_index(drop=True)
        outcomes = draws(cfg, None, rows, 8, args.seed)
        rows['successes'] = [sum(d['success'] for d in outcomes[k]) for k in rows.prompt_id]
        panel = rows[(rows.successes > 0) & (rows.successes < 8)]
        args.panel.write_text(json.dumps(dict(
            seed=args.seed, candidates=len(rows), questions=panel[['prompt_id', 'source', 'messages', 'answer',
                                                                   'successes']].to_dict('records')), indent=1))
        print(f'{len(panel)} answer-diverse questions out of {len(rows)} validation candidates', file=sys.stderr)
        return

    panel = json.loads(args.panel.read_text())
    rows = pd.DataFrame(panel['questions'])
    outcomes = draws(cfg, args.pretrained, rows, 4, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'outcomes.jsonl').open('w') as stream:
        for key in rows.prompt_id:
            stream.write(json.dumps(dict(prompt_id=key, draws=outcomes[key])) + '\n')
    rate = sum(sum(d['success'] for d in outcomes[k]) / 4 for k in rows.prompt_id) / len(rows)
    (args.output / 'results.json').write_text(json.dumps(dict(
        pretrained=args.pretrained, panel=str(args.panel), questions=len(rows), draws=4,
        first_answer_success=rate), indent=1))
    print(f'{args.pretrained}: first-box success {rate:.4f} on {len(rows)} questions', file=sys.stderr)


if __name__ == '__main__':
    main()
