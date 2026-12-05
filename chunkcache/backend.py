"""Disk stand-ins used by the chunk cache.

Every backend must implement ``read(file_id, offset, length) -> bytes`` that
returns *exactly* that many bytes or raises ``BackendError``.  ``read_bytes``
counts the bytes actually fetched from the device; ``read_ops`` counts device
requests.  The cache books every fetched chunk against this number, so a
stream can be verified byte-for-byte at the end.
"""

from __future__ import annotations

import hashlib
import os
import random
import threading
import time


class BackendError(IOError):
    pass


class LocalFileDisk:
    """A real local-file backend: reads go through the OS file cache.

    ``files`` maps a logical ``file_id`` to a path.  Reads use ``os.pread`` so
    several streams can hammer the same disk concurrently.
    """

    def __init__(self, files: dict[str, str]):
        self.files = dict(files)
        self._lock = threading.Lock()
        self.read_bytes = 0
        self.read_ops = 0
        self.sizes = {fid: os.path.getsize(path) for fid, path in self.files.items()}
        for path in self.files.values():
            if not os.path.isfile(path):
                raise BackendError(f"missing backing file {path!r}")

    def file_size(self, file_id: str) -> int:
        try:
            return self.sizes[file_id]
        except KeyError:
            raise BackendError(f"unknown file {file_id!r}")

    def read(self, file_id: str, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0:
            raise BackendError("negative offset/length")
        size = self.file_size(file_id)
        if offset + length > size:
            raise BackendError(
                f"read past EOF: {file_id} offset={offset} len={length} size={size}"
            )
        path = self.files[file_id]
        with open(path, "rb") as fh:
            data = os.pread(fh.fileno(), length, offset)
        if len(data) != length:
            raise BackendError(
                f"short read: {file_id} offset={offset} wanted={length} got={len(data)}"
            )
        with self._lock:
            self.read_bytes += length
            self.read_ops += 1
        return data


class SpeedLimitedDisk:
    """Wrap a real local-file disk and charge it a seek + transfer delay.

    ``bandwidth_bytes_per_s`` and ``base_latency_s`` describe the *device*
    being simulated; the bytes themselves still come off the real file, so a
    test can checksum them.  ``jitter`` (fraction) randomises each operation
    slightly so tail latency is not a constant.  ``seed`` makes runs
    reproducible.
    """

    def __init__(
        self,
        inner: LocalFileDisk,
        base_latency_s: float = 0.004,
        bandwidth_bytes_per_s: float = 200 * 1024 * 1024,
        jitter: float = 0.0,
        seed: int = 0,
    ):
        if base_latency_s < 0 or bandwidth_bytes_per_s <= 0:
            raise ValueError("invalid speed parameters")
        self.inner = inner
        self.base_latency_s = base_latency_s
        self.bandwidth_bytes_per_s = bandwidth_bytes_per_s
        self.jitter = jitter
        self._rng = random.Random(seed)
        self._rng_lock = threading.Lock()
        self.read_bytes = 0
        self.read_ops = 0
        self._stats_lock = threading.Lock()

    def file_size(self, file_id: str) -> int:
        return self.inner.file_size(file_id)

    def _delay(self, length: int) -> float:
        transfer = length / self.bandwidth_bytes_per_s
        with self._rng_lock:
            if self.jitter:
                transfer *= 1.0 + self._rng.uniform(-self.jitter, self.jitter)
        return max(0.0, self.base_latency_s + transfer)

    def read(self, file_id: str, offset: int, length: int) -> bytes:
        data = self.inner.read(file_id, offset, length)
        time.sleep(self._delay(length))
        with self._stats_lock:
            self.read_bytes += length
            self.read_ops += 1
        return data


def make_zero_file(path: str, size: int, chunk_seed: int = 0) -> dict[str, str]:
    """Create a deterministic file whose content is keyed by absolute offset.

    Each 32-byte slice is ``SHA-256("seed:offset-index")``, so a stream can
    rebuild the expected bytes for any sub-range without loading the file.
    """
    with open(path, "wb") as fh:
        written = 0
        while written < size:
            n = min(4096, size - written)
            fh.write(_block_bytes(chunk_seed, written, n))
            written += n
    return {"file": path}


def _block_bytes(seed: int, offset: int, length: int) -> bytes:
    out = bytearray()
    # 32-byte digest per step, indexed by absolute offset, so any sub-range
    # can be regenerated independently of how the file was written.
    idx = offset // 32
    prefix = offset % 32
    while len(out) < length + prefix:
        out.extend(hashlib.sha256(f"{seed}:{idx}".encode()).digest())
        idx += 1
    return bytes(out[prefix : prefix + length])


def expected_bytes(seed: int, offset: int, length: int) -> bytes:
    return _block_bytes(seed, offset, length)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
