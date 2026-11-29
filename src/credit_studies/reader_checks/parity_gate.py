"""Compare the first UPDATES entries of two training logs in order.
Fail if either log is too short or if the loss, point count, or token count differs for any pair.

Usage: python -m credit_studies.reader_checks.parity_gate LOG_JSON REFERENCE_LOG_JSON UPDATES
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
