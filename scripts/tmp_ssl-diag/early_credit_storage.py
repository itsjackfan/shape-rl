"""Limit the combined size of published compressed records across concurrent sampling shards."""
import fcntl
import os
import struct


class DatasetBudget:
    """Each problem owns one little-endian unsigned 8-byte size in .record-sizes, in manifest ID order.
    The budget includes the manifest, the size table and compressed records. Reserve growth under the shared lock
    before replacing a record, then release any excess. A retry for the same problem can reconcile a reservation
    left by an interrupted writer. Temporary copies can occupy additional space during publication.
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
