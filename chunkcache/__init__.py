"""Chunked file read cache.

Requirement trail (what each piece is for):

* 分块读缓存，服务随机读 / 顺序读 — ``Stream.read`` copies chunk by chunk from a
  cache of ``chunk_size`` byte chunks (``store.ChunkPool``).
* 预读连续块，但不挤走短请求正在用的块 — prefetch chunks are ``kind=prefetch``;
  ``ChunkPool`` never evicts a pinned chunk, and in ``shared_borrow`` mode a
  demand miss evicts prefetch before demand while a prefetch reservation may
  only evict unpinned *prefetch*.  ``per_stream`` mode gives each stream its
  own prefetch pool so readahead cannot touch the shared demand pool at all.
* 流取消后占住的页归还 — ``Stream.close`` stops the worker, releases its pin,
  and removes every prefetch chunk it owns; ``close`` asserts no pins remain.
* 独立预读池 vs 共享按需借额 — ``mode="per_stream"`` vs ``mode="shared_borrow"``.
"""

from .backend import (
    BackendError,
    LocalFileDisk,
    SpeedLimitedDisk,
    expected_bytes,
    make_zero_file,
    sha,
)
from .cache import CacheError, ChunkedFileCache, Stream, StreamClosedError
from .store import ChunkPool, StoreInvariantError

__all__ = [
    "BackendError",
    "LocalFileDisk",
    "SpeedLimitedDisk",
    "expected_bytes",
    "make_zero_file",
    "sha",
    "CacheError",
    "ChunkedFileCache",
    "Stream",
    "StreamClosedError",
    "ChunkPool",
    "StoreInvariantError",
]
