"""Enforce one compressed dataset budget across independent sampling shards."""
import fcntl
import os
import struct


class DatasetBudget:
    """Each selected problem owns one size entry. A reservation precedes atomic publication.

    A killed writer can leave a conservative reservation. The next publication
    of that problem reconciles it with the replacement. Temporary files used
    for atomic writes can occupy additional space while a write is in flight.
    """

    def __init__(self, root, ids, max_bytes):
        self._slots = {pid: i for i, pid in enumerate(ids)}
        self._ledger = root / ".record-sizes"
        self._limit = max_bytes - (root / "manifest.json").stat().st_size - 8 * len(ids)

    def publish(self, temporary, path):
        slot = self._slots[path.name.removesuffix(".json.gz")]
        size = temporary.stat().st_size
        fd = os.open(self._ledger, os.O_RDWR | os.O_CREAT, 0o660)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            data = os.pread(fd, 8 * len(self._slots), 0)
            sizes = [n for (n,) in struct.iter_unpack("<Q", data)]
            old = sizes[slot] if slot < len(sizes) else 0
            if sum(sizes) - old + size >= self._limit:
                raise ValueError("compressed dataset exceeds storage budget; the sample is incomplete")
            if size > old:
                os.pwrite(fd, struct.pack("<Q", size), 8 * slot)
            temporary.replace(path)
            if size < old:
                os.pwrite(fd, struct.pack("<Q", size), 8 * slot)
        finally:
            os.close(fd)
            temporary.unlink(missing_ok=True)
