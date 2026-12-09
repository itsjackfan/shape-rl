"""Cost frontier of chunk credit on the third set of new questions: share of true credit against inference cost.
Uniform plans cost k endings per chunk end; placed plans cost the tokens they read, in endings' worth; the reader's pass is added
where a reader is used. Bands and bars: 95% intervals, whole fields resampled.
  mcq_frontier_fig.py --blend DIR --reader-cost JSON --output STEM
"""
import argparse
import json
from pathlib import Path

from orx_figstyle import BASELINE, PALETTE, TEXT, figure, save, use_style


def main(args):
    b = args.blend
    by_k = json.loads((b/'frontier-tree.json').read_text())['by_k'] + json.loads((b/'frontier-tree-78.json').read_text())['by_k']
    stack = json.loads((b/'stack-fast.json').read_text())['arms']
    card = json.loads((b/'stack-fast/scorecard/scorecard.json').read_text())
    dense = card['share_of_dense_64_endings'][0]
    reader = json.loads(args.reader_cost.read_text())['reader_cost_in_endings_per_chunk_end_inside']
    pct = lambda endings: 100 * endings / 64
    with_reader = [(pct(r['k'] + reader), *r['filter']['held_out']) for r in by_k]
    none = {k: r[f'no reader, {k} endings']['held_out'] for r in by_k for k in (r['k'], r['k'] + 1)}
    no_reader = [(pct(k), *v) for k, v in sorted(none.items())]
    raw = [(pct(k), *card['predictors'][f'{k} sampled endings']['share']) for k in (1, 2, 4, 8)]
    placed = [(pct(a['spent']['held_out'] + reader * a['reader']), *a['held_out'], a['reader']) for a in stack if a['kind'] == 'placed']

    use_style()
    fig, ax = figure(width=TEXT, ratio=.62)

    def curve(rows, color, marker, label):
        x, y, lo, hi = zip(*rows)
        ax.fill_between(x, lo, hi, color=color, alpha=.15, linewidth=0)
        ax.plot(x, y, color=color, marker=marker, label=label)
    curve(raw, PALETTE['green'], '^', 'sampled endings alone, fitted shrink')
    curve(no_reader, PALETTE['orange'], 's', "filter on GRPO's grades and sampled endings, no reader")
    curve(with_reader, PALETTE['blue'], 'o', 'same filter with the hidden-state reader')
    for with_it, color, label in ((False, PALETTE['orange'], 'endings placed by the filter, no reader'), (True, PALETTE['blue'], 'endings placed by the filter, with the reader (locked test)')):
        x, y, lo, hi = zip(*[p[:4] for p in placed if p[4] == with_it])
        ax.errorbar(x, y, yerr=[[a - c for a, c in zip(y, lo)], [a - c for a, c in zip(hi, y)]], fmt='D', color=color, markerfacecolor='white',
                    markersize=5, elinewidth=.8, capsize=1.5, label=label, zorder=4)
    ax.axhline(dense, color=BASELINE, linestyle='--', linewidth=.8, label='dense sampling, 64 endings per chunk end')
    ax.axhline(.9 * dense, color=BASELINE, linestyle=':', linewidth=.9, label='goal: 90% of dense at one-eighth of its cost')
    ax.axvline(12.5, color=BASELINE, linestyle=':', linewidth=.9)
    ax.set(xlabel='Inference cost (% of dense sampling; lower is better)', ylabel='Share of true chunk credit (higher is better)', xlim=(-.4, 14.8), ylim=(0, 1))
    fig.legend(loc='outside lower center', ncols=2)
    print(json.dumps(dict(with_reader=with_reader, no_reader=no_reader, raw=raw, placed=placed, dense=dense, reader_cost=reader)))
    print(save(fig, str(args.output), formats=('pdf', 'png')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--blend', type=Path, required=True)
    parser.add_argument('--reader-cost', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
