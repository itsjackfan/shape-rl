"""Plan the measured data of the multiple-choice domain. T=response tokens of one rollout.

  screen  grade the 8 screening rollouts per question, keep questions with both outcomes among them, write requests for 64
          fresh rollouts from the question alone (fields round-robin, up to --fit and --held questions per side)
  paths   take the first two answered rollouts among fresh draws 0-7 of each question as measured paths, cut each at paragraph
          breaks into at most 8 chunks of similar length before its first boxed answer, and write requests for 64 endings from
          every chunk end
  grade   read the final letter of every sampled ending: one line per measured prefix with its 64 letters ('-' = no answer)
The grade of a rollout is whether its last complete boxed answer is the reference letter. The response limit of this domain is
LIMIT tokens (screening ran at 16,384: 10% of rollouts pass 7,200 tokens and 4% never end, and those carry most of the sampling
cost; screening rollouts are graded as if cut at LIMIT, and later stages sample with mcq_sample.py --cap LIMIT).
  mcq_plan.py screen --model POLICY --root DIR
  mcq_plan.py paths --model POLICY --root DIR
  mcq_plan.py grade --model POLICY --root DIR
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

CHUNKS, MIN_TOKENS, LIMIT = 8, 24, 4096


def last_boxed(text):
    """Content of the last complete \boxed{...}, or None."""
    i = text.rfind('\\boxed{')
    while i >= 0:
        depth = 0
        for j in range(i + 6, len(text)):
            depth += (text[j] == '{') - (text[j] == '}')
            if depth == 0:
                return text[i + 7:j]
        i = text.rfind('\\boxed{', 0, i)
    return None


def letter(text):
    """The option letter of a rollout's last boxed answer, or None."""
    box = last_boxed(text)
    if box is None:
        return None
    m = re.match(r'(?:\\text(?:bf|rm)?\{|\\mathrm\{|\(|\{|\s)*([A-J])(?![A-Za-z])', box)
    return m.group(1) if m else None


def read_parts(folder):
    return {r['rid']: r for f in sorted(folder.glob('part-*.jsonl')) for r in map(json.loads, f.open())}


def cut(tokens_T, tok):
    """Chunk ends of a rollout: paragraph breaks before its first boxed answer, thinned to at most CHUNKS chunks of similar
    length. None when the rollout has no boxed answer or fewer than three chunks."""
    pieces, text, box = [tok.decode([t]) for t in tokens_T], '', None
    for i, p in enumerate(pieces):
        text += p
        if '\\boxed' in text[-40:]:
            box = i
            break
    if box is None:
        return None
    breaks = [i + 1 for i, p in enumerate(pieces[:box]) if '\n\n' in p and i + 1 >= MIN_TOKENS]
    if len(breaks) < 3:
        return None
    end, ends = breaks[-1], []
    for j in range(1, CHUNKS):
        nearest = min(breaks[:-1], key=lambda b: abs(b - end * j / CHUNKS))
        if (not ends or nearest - ends[-1] >= MIN_TOKENS) and end - nearest >= MIN_TOKENS:
            ends.append(nearest)
    return ends + [end] if len(ends) >= 2 else None


def screen(args, tok):
    pool = [json.loads(l) for l in (args.root/'pool.jsonl').open()]
    drawn = read_parts(args.root/'screen')
    used = {json.loads(l)['qid'] for l in args.exclude.open()} if args.exclude else set()   # a later cohort takes unused questions
    out = args.out or args.root
    out.mkdir(parents=True, exist_ok=True)
    by_field, report = defaultdict(list), defaultdict(lambda: defaultdict(int))
    for q in pool:
        letters = [letter(tok.decode(d[:LIMIT])) for d in drawn[q['qid']]['draws']]
        right = sum(a == q['gold'] for a in letters)
        report[q['side']]['questions'] += 1
        report[q['side']]['right'] += right
        report[q['side']]['unanswered'] += sum(a is None for a in letters)
        report[q['side']]['rollouts'] += len(letters)
        if 0 < right < len(letters) and q['qid'] not in used:
            report[q['side']]['mixed'] += 1
            by_field[q['side'], q['field']].append(dict(q, screen_right=right))
    chosen = []
    for side, limit in (('fit', args.fit), ('held-out', args.held)):
        fields = sorted(f for s, f in by_field if s == side)
        picked = [by_field[side, f][k] for k in range(max((len(by_field[side, f]) for f in fields), default=0)) for f in fields if k < len(by_field[side, f])][:limit]
        report[side]['chosen'], report[side]['chosen_fields'] = len(picked), len({q['field'] for q in picked})
        chosen += picked
    (out/'questions.jsonl').write_text(''.join(json.dumps(q) + '\n' for q in chosen))
    (out/'root-requests.jsonl').write_text(''.join(json.dumps(dict(rid=q['qid'], prompt=q['prompt'], n=64, seed=args.seed + i * 1000)) + '\n'
                                                         for i, q in enumerate(chosen)))
    print(json.dumps(report, indent=1))


def paths(args, tok):
    questions = [json.loads(l) for l in (args.root/'questions.jsonl').open()]
    drawn = read_parts(args.root/'root')
    rows, requests, report = [], [], defaultdict(int)
    for q in questions:
        r, kept = drawn[q['qid']], 0
        for draw in range(8):
            ends = cut(r['draws'][draw], tok) if kept < 2 else None
            report['rollouts_looked_at'] += kept < 2
            if ends is None:
                continue
            kept += 1
            rows.append(dict(qid=q['qid'], draw=draw, ends=ends, tokens=len(r['draws'][draw])))
            for e in ends:
                requests.append(dict(rid=f"{q['qid']}:{draw}:{e}", prompt_ids=r['prompt_ids'] + r['draws'][draw][:e], used=e, n=64,
                                     seed=args.ending_seed + len(requests) * 1000))
        report['questions'] += 1
        report['questions_with_a_path'] += kept > 0
        report['paths'] += kept
    report['chunk_ends'], report['mean_chunks_per_path'] = len(requests), len(requests) / max(1, len(rows))
    report['mean_tokens_to_last_end'] = sum(p['ends'][-1] for p in rows) / max(1, len(rows))
    (args.root/'paths.jsonl').write_text(''.join(json.dumps(p) + '\n' for p in rows))
    (args.root/'ending-requests.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in requests))
    print(json.dumps(report, indent=1))


def grade(args, tok):
    """graded.jsonl: pid, letters (64 characters), tokens (mean new tokens per ending), cut (endings stopped by the length limit).
    The whole rollout of a measured path is one more prefix, with its own letter 64 times."""
    read = lambda draws: ''.join(letter(tok.decode(d)) or '-' for d in draws)
    out, drawn = [], read_parts(args.root/'root')
    for folder in ('root', 'endings'):
        for f in sorted((args.root/folder).glob('part-*.jsonl')):
            for r in map(json.loads, f.open()):
                out.append(dict(pid=r['rid'], letters=read(r['draws']), tokens=sum(map(len, r['draws'])) / len(r['draws']),
                                cut=sum(x == 'length' for x in r['finish'])))
    for p in map(json.loads, (args.root/'paths.jsonl').open()):
        own = read([drawn[p['qid']]['draws'][p['draw']]])
        out.append(dict(pid=f"{p['qid']}:{p['draw']}:final", letters=own * 64, tokens=0., cut=0))
    (args.root/'graded.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
    print(json.dumps(dict(prefixes=len(out), no_answer=sum(r['letters'].count('-') for r in out) / (64 * len(out)),
                          mean_tokens=sum(r['tokens'] for r in out) / len(out), cut=sum(r['cut'] for r in out))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=('screen', 'paths', 'grade'))
    parser.add_argument('--model', required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--fit', type=int, default=300)
    parser.add_argument('--held', type=int, default=150)
    parser.add_argument('--exclude', type=Path, help='screen: questions.jsonl of an earlier cohort, whose questions are left out')
    parser.add_argument('--out', type=Path, help='screen: folder of the new cohort (default: --root)')
    parser.add_argument('--seed', type=int, default=2026120900000)
    parser.add_argument('--ending-seed', type=int, default=2026121000000, help='paths: first seed of the ending requests')
    args = parser.parse_args()
    from transformers import AutoTokenizer
    dict(screen=screen, paths=paths, grade=grade)[args.stage](args, AutoTokenizer.from_pretrained(args.model, local_files_only=True))
