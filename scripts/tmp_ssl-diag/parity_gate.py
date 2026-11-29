"""Gate for a controlled replay: the first updates of two training logs must show the same losses, bit for bit.

Usage: python parity_gate.py LOG_JSON REFERENCE_LOG_JSON UPDATES

Exits with an error when any of the first UPDATES losses, point counts or token counts differ, so that a job chained
with afterok does not start.
"""
import json
import sys


def main():
    log, reference, updates = sys.argv[1], sys.argv[2], int(sys.argv[3])
    rows, wanted = (json.load(open(path))['updates'][:updates] for path in (log, reference))
    assert len(rows) == len(wanted) == updates, (len(rows), len(wanted))
    for row, want in zip(rows, wanted):
        same = all(row[key] == want[key] for key in ('on', 'points', 'tokens'))
        print(row['update'], repr(row['on']), repr(want['on']), 'same' if same else 'DIFFERENT', flush=True)
        assert same, f"update {row['update']} differs from the reference"


if __name__ == '__main__':
    main()
