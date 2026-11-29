#!/bin/bash
# Copy the pilot inputs into a new snapshot, verify their hashes and link the credentials file.
# Use a new path under /n/netscratch. frozen.json maps relative file names to SHA-256 digests.
# The credentials link is outside that manifest. Publish the copy only if the source still matches every digest.
# Usage: bash cluster/freeze_pilot.sh /absolute/new/snapshot
set -euo pipefail
source_dir=$(cd "$(dirname "$0")/.." && pwd)
freeze_python=${UV_PROJECT_ENVIRONMENT:+$UV_PROJECT_ENVIRONMENT/bin/python}
"${freeze_python:-python3}" - "$source_dir" "${1:?usage: bash cluster/freeze_pilot.sh /absolute/new/snapshot}" <<'PY'
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
destination = destination.expanduser().resolve()
if Path('/n/netscratch') not in destination.parents:
    raise ValueError('Frozen pilot snapshots must be on /n/netscratch')
if destination.exists():
    raise FileExistsError(destination)

def source_files():
    files = []
    for folder in ('src', 'configs', 'cluster', 'tests'):
        for path in (source / folder).rglob('*'):
            if any(part in ('__pycache__', 'outputs', '.env') for part in path.parts) or path.suffix == '.pyc':
                continue
            if path.is_symlink():
                raise ValueError(f'Freeze requires regular source files: {path}')
            if path.is_file():
                files.append(path)
    files += [source / name for name in ('pyproject.toml', 'uv.lock', 'EXPERIMENT_LOG.md')]
    files += [source / 'scripts/tmp_ssl-diag' / name for name in (
        'reader_training_list.py', 'pilot_overlap.py', 'old_set_duplicates.py',
    )]
    return sorted(files)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

files = source_files()
original = {str(path.relative_to(source)): digest(path) for path in files}

def git(*args):
    return subprocess.check_output(['git', *args], cwd=source, universal_newlines=True).strip()

branch = git('symbolic-ref', '--short', 'HEAD').replace('/', '-')
commit = git('rev-parse', 'HEAD')
destination.parent.mkdir(parents=True, exist_ok=True)
staging = Path(tempfile.mkdtemp(prefix=destination.name + ".", dir=destination.parent))
digests = {}
for path in sorted(files):
    relative = path.relative_to(source)
    target = staging / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, target)
    digests[str(relative)] = digest(target)

current = {str(path.relative_to(source)): digest(path) for path in source_files()}
if original != digests or original != current:
    raise RuntimeError(f'Source changed while freezing; unpublished copy retained at {staging}')

gitinfo = f'{branch} {commit}\n'
(staging / '.gitinfo').write_text(gitinfo)
digests['.gitinfo'] = hashlib.sha256(gitinfo.encode()).hexdigest()
snapshot_hash = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
manifest = dict(source=str(source), branch=branch, commit=commit,
                snapshot_sha256=snapshot_hash, files=digests)
(staging / 'frozen.json').write_text(json.dumps(manifest, indent=2) + '\n')
(staging / '.env').symlink_to(source / '.env')
if destination.exists():
    raise FileExistsError(destination)
staging.rename(destination)
print(f'Frozen pilot: {destination}\nSnapshot SHA256: {snapshot_hash}')
PY
