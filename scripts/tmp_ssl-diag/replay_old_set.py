"""Do the scorers changed for the competition set still reproduce their saved old-set outputs? (CPU)

Usage: PYTHONPATH=<repo>/src python replay_old_set.py ARCHIVE_DIR

ARCHIVE_DIR holds the logs outcome_aware_v2.out and peer_box_check_v2.out of 2026-11-26/27, whose "=== " lines record
the exact command lines, and the outputs they wrote. Each command is run again with the scripts beside this file
(with --set old where the script now takes the set), into a temporary folder; every array of a regenerated .npz and
every field of a regenerated .json must equal the saved one, and the printed peer counts must be the same lines.
The yardstick is run on the regenerated peer values. (Codex's validation block of competition_plan.md, as a file.)
"""
import json
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

CASES = [('outcome_aware_v2.out', 'outcome_aware_credit.py'), ('peer_box_check_v2.out', 'peer_box_check.py'),
         ('peer_box_check_v2.out', 'yardstick.py')]
MARKER = 'valued points of answered tries before their own answer'


def main():
    archive, scripts = Path(sys.argv[1]), Path(__file__).parent
    with tempfile.TemporaryDirectory() as tmp:
        replaced = {}
        for log, script in CASES:
            lines = (archive / log).read_text().splitlines()
            commands = (shlex.split(line[4:]) for line in lines if line.startswith('=== '))
            _, golden, *args = next(c for c in commands if Path(c[0]).name == script)
            new = Path(tmp) / Path(golden).name
            for old_path, new_path in replaced.items():
                args = [arg.replace(old_path, new_path) for arg in args]
            options = [] if script == 'yardstick.py' else ['--set', 'old']
            output = subprocess.check_output([sys.executable, '-Bs', scripts / script, *options, new, *args], text=True)
            if new.suffix == '.npz':
                with np.load(golden, allow_pickle=True) as old, np.load(new, allow_pickle=True) as got:
                    assert set(old.files) == set(got.files)
                    for key in old.files:
                        np.testing.assert_array_equal(old[key], got[key])
                assert [s for s in output.splitlines() if MARKER in s] == [s for s in lines if MARKER in s]
            else:
                assert json.loads(new.read_text()) == json.loads(Path(golden).read_text())
            replaced[golden] = str(new)
            print('Matched', Path(golden).name, flush=True)


if __name__ == '__main__':
    main()
