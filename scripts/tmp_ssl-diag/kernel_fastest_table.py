"""A second fixed kernel table for the kernel replay (approved 2026-11-26): each kernel's fastest setting.

Usage: python kernel_fastest_table.py OUT_DIR

Before the pin, each job let the fla kernels pick their fastest setting by timing. The pinned table
(src/credit/kernel_table) keeps, per kernel and input shape, the setting closest to float32. This script writes the
same table with every entry's setting replaced by the fastest one in the H200 timing record of 2026-11-25
(anscat/adapter/diag/kernel_table_2026-11-25/families.json; triton's autotuner compares the whole timing vector
and keeps the first of exact ties). Training with CREDIT_KERNEL_TABLE=OUT_DIR then differs from
the pinned regime only in those settings. Prints every entry whose setting changes and whether the change crosses a
family of settings that round alike.
"""
import json
import sys
from pathlib import Path

PINNED = Path(__file__).resolve().parents[2] / 'src/credit/kernel_table'
RECORD = Path('/n/netscratch/kempner_krajan_lab/Lab/kzheng/shape-rl/outputs/ssl-diag/anscat/adapter/diag/'
              'kernel_table_2026-11-25/families.json')
FIXED = ('num_warps', 'num_ctas', 'num_stages', 'maxnreg')


def text(config):
    parts = [f'{k}: {v}' for k, v in config['kwargs'].items()] + [f'{k}: {config[k]}' for k in FIXED]
    return ', '.join(parts)


def parsed(setting):
    """The table's config dictionary from a record string such as 'BT: 8, num_warps: 4, num_ctas: 1, ...'."""
    values = {k: (None if v == 'None' else int(v)) for k, v in (part.split(': ') for part in setting.split(', '))}
    return {'kwargs': {k: v for k, v in values.items() if k not in FIXED}, **{k: values[k] for k in FIXED}}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    probes = {(e['kernel'], e['key']): e for e in json.loads(RECORD.read_text()) if 'groups' in e}
    for path in sorted(PINNED.glob('*.json')):
        table = json.loads(path.read_text())
        for entry in table['autotune_entries'].values():
            probe = probes[table['kernel_name'], str(tuple(entry['autotune_key']))]
            family = {setting: n for n, group in enumerate(probe['groups']) for setting, _ in group['members']}
            members = [(setting, timing) for group in probe['groups'] for setting, timing in group['members']]
            fastest, timing = min(members, key=lambda member: member[1])  # the first of exact ties, as triton keeps
            pinned = text(entry['config'])
            if fastest != pinned:
                crosses = 'another family' if family[fastest] != family[pinned] else 'the same family'
                print(f"{table['kernel_name']}: {pinned} -> {fastest} ({crosses})")
            entry['config'], entry['best_timing'] = parsed(fastest), timing
            assert text(entry['config']) == fastest
        (out / path.name).write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
