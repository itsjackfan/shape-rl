"""Audit old or competition copies using text and metadata only. N: positions; J: tries.

Usage: PYTHONPATH=src python old_set_duplicates.py --set comp OUT_JSON
OUT_JSON=- prints the report. Thresholds list candidates, not exclusions.
Development precedent: STATE.md, 2026-11-27 00:31. No scores or ranks are read.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from credit.data import A_ROOT, score_points

LISTED = {'as written': 0.3, 'numbers masked': 0.5}
EXCLUSION_RULE = (
    'Exclude exact reader-training IDs/groups and text-reviewed copies, near-copies '
    'of the same mathematical task, and number-only variants. Shared exercise type '
    'alone does not qualify. Held-out overlap is reported, not excluded. '
    'Thresholds list candidates only; all candidates require text review.'
)


def shingles(text, mask_numbers):
    words = re.findall(r'[a-z]+|\d+', text.lower())
    words = ['#' if mask_numbers and w.isdigit() else w for w in words]
    return {' '.join(words[k:k + 3]) for k in range(max(len(words) - 2, 1))}


def similar_pairs(table, old, problems, mask_numbers, listed):
    """(largest similarity per old-set problem, every pair above `listed`) against the given reader problems."""
    own = {p: shingles(table.text[p], mask_numbers) for p in old}
    best, pairs = dict.fromkeys(old, 0.), []
    for q in problems:
        other = shingles(table.text[q], mask_numbers)
        for p, mine in own.items():
            similarity = len(mine & other) / len(mine | other)
            best[p] = max(best[p], similarity)
            if similarity > listed:
                pairs.append({'similarity': round(similarity, 3), 'old-set id': p, 'reader id': q,
                              'old-set problem': table.text[p][:400], 'reader problem': table.text[q][:400]})
    return np.array(list(best.values())), sorted(pairs, key=lambda pair: -pair['similarity'])


def scoring_ids(which):
    """Project competition membership without reading its continuation outcomes."""
    if which == 'comp':
        files = sorted((A_ROOT / 'points256r').glob('points_*.parquet'))
        return sorted({str(p) for f in files for p in pd.read_parquet(f, columns=['prompt_id']).prompt_id})
    points, _ = score_points(which)
    return sorted(set(points.prompt_id.astype(str)))


def reader_ids(cache):
    """Reproduce pool problem eligibility without opening hidden-state arrays."""
    metas, indices = [], []
    offset = 0
    files = sorted(cache.glob('meta_*.parquet'), key=lambda f: int(f.stem.split('_')[1]))
    for file in files:
        shard = file.stem.split('_')[1]
        if not (cache / f'done_{shard}').exists():
            continue
        meta = pd.read_parquet(file, columns=['prompt_id', 'g', 'cat', 'T1', 'split'])
        index = pd.read_parquet(cache / f'index_{shard}.parquet', columns=['try', 't'])
        metas.append(meta)
        indices.append(index.assign(**{'try': index['try'] + offset}))
        offset += len(meta)
    meta = pd.concat(metas, ignore_index=True)
    index = pd.concat(indices, ignore_index=True)
    tri_N, tt_N = index['try'].values, index.t.values
    end_J = meta.T1.values
    is_end_N = tt_N == end_J[tri_N]
    kept_J = np.zeros(len(meta), dtype=bool)
    kept_J[tri_N[is_end_N]] = True
    kept_J &= meta.cat.values >= 0

    written = pd.read_parquet(A_ROOT / 'readout/written.parquet', columns=['prompt_id', 'g', 't_written'])
    keys = pd.MultiIndex.from_arrays([meta.prompt_id.values, meta.g.values])
    written_J = written.set_index(['prompt_id', 'g']).t_written.reindex(keys).values
    first_J = np.where(np.nan_to_num(written_J, nan=-1) >= 0, written_J, end_J).astype(np.int64)
    pcode_J, prompts = pd.factorize(meta.prompt_id.values)
    candidates_N = np.flatnonzero(~is_end_N & kept_J[tri_N] & (tt_N > 0))
    key_N = pcode_J[tri_N[candidates_N]].astype(np.int64) * 100000 + tt_N[candidates_N]
    _, inverse_N, counts_N = np.unique(key_N, return_inverse=True, return_counts=True)
    cen_N = candidates_N[counts_N[inverse_N] > 1]
    valid_N = cen_N[tt_N[cen_N] < first_J[tri_N[cen_N]]]
    eligible = set(pcode_J[tri_N[valid_N]])
    first_kept = meta.loc[kept_J].drop_duplicates('prompt_id')
    split_by_id = first_kept.set_index('prompt_id').split
    return {split: sorted(str(prompts[code]) for code in eligible if split_by_id[prompts[code]] == split)
            for split in ('train', 'val')}


def overlap_report(table, selected, problems, label):
    groups = table.group.reindex(selected)
    reader_groups = table.loc[problems].groupby('group').groups
    shared_groups = []
    for prompt in selected:
        group = groups[prompt]
        twins = list(reader_groups.get(group, []))
        if twins:
            shared_groups.append({'set id': prompt, 'group': int(group), 'reader ids': twins})
    query = 'an old-set problem' if label == 'old-set' else 'a competition problem'
    block = {'problems': len(problems), 'in the pool table': len(problems),
             'exact prompt ids': sorted(set(selected) & set(problems)),
             'shared group pairs': shared_groups,
             f'same prompt id as {query}': len(set(selected) & set(problems)),
             f'in a near-duplicate group of {query}':
                 len({q for pair in shared_groups for q in pair['reader ids']})}
    for kind, listed in LISTED.items():
        top_N, pairs = similar_pairs(table, selected, problems, kind == 'numbers masked', listed)
        if label != 'old-set':
            pairs = [{key.replace('old-set', label): value for key, value in pair.items()} for pair in pairs]
        block[f'3-gram similarity, {kind}'] = {
            'listing threshold': listed, 'largest per set problem': dict(zip(selected, top_N.tolist())),
            f'largest per {label} problem: median': round(float(np.median(top_N)), 3),
            '99th percentile': round(float(np.percentile(top_N, 99)), 3),
            'largest': round(float(top_N.max()), 3), f'pairs above {listed}': pairs}
    return block


def competition_review(report, table):
    """Pin the reviewed candidate inventory and full problem texts, not just excerpts."""
    inventory = []
    for split in ('train', 'val'):
        block = report[f'reader {split} problems']
        for kind, listed in LISTED.items():
            for pair in block[f'3-gram similarity, {kind}'][f'pairs above {listed}']:
                p, q = pair['competition id'], pair['reader id']
                inventory.append((split, kind, p, q, table.text[p], table.text[q]))
    digest = hashlib.sha256(json.dumps(sorted(inventory), ensure_ascii=True).encode()).hexdigest()
    expected = '867fdf2792d5171d847a510b5c9eef2d17d0c7c1be56107069848bad34ec479a'
    assert digest == expected, 'competition candidate inventory changed; text review required'
    copies = {
        '5eb619dc3a58b033': 'Same PRINCETON letter arrangement and adjacency conditions.',
        '9316212f3ef4a2cb': 'Same polynomial ideal and minimum total-degree question.',
        '744cde0014987e92': 'Same cubic equation, radical root, and requested integer sum.',
        '530bf25c5ac7129a': (
            'Near-copy of the rational polynomial derivative and minimum numerator-degree task; '
            'order 100 versus 1992, non-divisibility versus coprimality. This changes the '
            'constraint but retains the distinctive task, as in the development recurrence near-copy.'),
    }
    other = {
        '0bf02e16ed9c3f6f': 'Different mathematical tasks; common fraction-answer boilerplate.',
        'b6ac43f456f02d3c': 'Different rational equations; common answer-format boilerplate.',
        'c43ee916284b2751': 'Parabola tangency versus floor equation; common answer-format boilerplate.',
        '210850979b9263c7': 'Different remainder expressions and operations, not number-only variants.',
        'd93b34347c89c99d': 'Factors of 30 and a product inequality versus a factorial-product equation.',
    }
    pairs = sorted({(split, p, q) for split, _, p, q, _, _ in inventory})
    decisions = [{'split': split, 'set id': p, 'reader id': q,
                  'exclude': split == 'train' and p in copies,
                  'reason': copies[p] if p in copies else other[p]} for split, p, q in pairs]
    exact = report['reader train problems']['exact prompt ids']
    grouped = [pair['set id'] for pair in report['reader train problems']['shared group pairs']]
    excluded = sorted(set(exact + grouped + list(copies)))
    return {'candidate inventory sha256': digest, 'text review complete': True,
            'candidate adjudications': decisions, 'excluded prompt ids': excluded}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out_json')
    parser.add_argument('--set', choices=['old', 'comp'], default='old', dest='which')
    args = parser.parse_args()
    print(EXCLUSION_RULE, file=sys.stderr, flush=True)
    selected = scoring_ids(args.which)
    source = A_ROOT / 'cache/pool.parquet'
    table = pd.read_parquet(source, columns=['prompt_id', 'text', 'group', 'out']).set_index('prompt_id')
    cache = A_ROOT / 'cache_cue'
    reader = reader_ids(cache)
    needed = sorted(set(selected).union(*reader.values()))
    assert table.index.is_unique, 'text table has repeated prompt IDs'
    assert not set(needed) - set(table.index), 'text table is missing required IDs'
    metadata = table.loc[needed, ['text', 'group']]
    if metadata.isna().values.any():
        raise ValueError('Text or group metadata is missing.')
    marks = table.loc[selected, 'out'].fillna('unmarked')

    report = {'set': args.which, 'set problems': len(selected), 'text source': str(source),
              'reader source': str(cache),
              'exclusion rule': EXCLUSION_RULE, 'text review complete': False,
              'their "out" marks': marks.value_counts().to_dict()}
    label = 'old-set' if args.which == 'old' else 'competition'
    for split, problems in reader.items():
        report[f'reader {split} problems'] = overlap_report(table, selected, sorted(problems), label)
    if args.which == 'old':
        report.update({'old-set problems': len(selected), 'old-set problems in the pool table': len(selected)})
    else:
        report.update(competition_review(report, table))
    result = json.dumps(report, indent=1) + '\n'
    if args.out_json == '-':
        print(result)
    else:
        Path(args.out_json).write_text(result)


if __name__ == '__main__':
    main()
