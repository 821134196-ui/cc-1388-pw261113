"""Chunk bookkeeping, pinning, and eviction.

Design notes
------------
* A ``Chunk`` is the unit of storage.  ``pins`` is the protection mechanism:
  a chunk with ``pins > 0`` is *in use* and is never chosen as a victim.
  A stream pins a chunk for the whole time it is copying its bytes, including
  while the backend fetch is still in flight, and a prefetch worker pins the
  chunk until its fetch completes.
* ``acquire`` does the lookup, pin increment, in-flight claim, and (for a
  miss) placeholder creation atomically under one lock.  Callers never observe
  a chunk that is unpinned between "found" and "pinned", and two readers that
  race for the same missing chunk get exactly one loader.
* ``kind`` is ``"demand"`` or ``"prefetch"``.  Two eviction orders:
    - ``lru``:    oldest unpinned chunk first (a stream's own prefetch pool).
    - ``borrow``: unpinned prefetch chunks are evicted before unpinned demand
      chunks.  Prefetch may use spare capacity, but may *not* evict demand.
  Pinned chunks of either kind are never evicted.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field


class StoreInvariantError(RuntimeError):
    pass


@dataclass
class Chunk:
    key: tuple[str, int]
    size: int
    kind: str
    owner: str | None = None      # stream that scheduled a prefetch
    data: bytes | None = None
    error: BaseException | None = None
    ready: threading.Event = field(default_factory=threading.Event)
    loading: bool = False         # a loader is in flight
    pins: int = 0
    alloc_seq: int = 0
    used_seq: int = 0


class ChunkPool:
    """Fixed-capacity, pin-aware chunk pool.

    ``evict_order``:
      ``"lru"``    oldest use first (both kinds together)
      ``"borrow"`` unpinned prefetch first (oldest), then unpinned demand
    """

    def __init__(
        self,
        capacity_bytes: int,
        chunk_size: int,
        evict_order: str = "lru",
        name: str = "pool",
    ):
        if capacity_bytes <= 0 or chunk_size <= 0:
            raise ValueError("capacity and chunk size must be positive")
        if evict_order not in ("lru", "borrow"):
            raise ValueError(f"bad evict_order {evict_order!r}")
        self.capacity_bytes = capacity_bytes
        self.chunk_size = chunk_size
        self.evict_order = evict_order
        self.name = name
        self._lock = threading.Lock()
        self._chunks: dict[tuple[str, int], Chunk] = {}
        self._alloc_seq = 0
        self._use_seq = 0
        self.bytes_used = 0
        self.peak_bytes = 0
        self.evictions = 0
        self.accesses = 0
        self.hits = 0
        self.misses = 0
        self.prefetch_evictions = 0
        self.resident_loads = 0

    # -- metrics ---------------------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            return {
                "pool": self.name,
                "capacity_bytes": self.capacity_bytes,
                "bytes_used": self.bytes_used,
                "peak_bytes": self.peak_bytes,
                "chunks": len(self._chunks),
                "accesses": self.accesses,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": (self.hits / self.accesses) if self.accesses else 0.0,
                "evictions": self.evictions,
                "prefetch_evictions": self.prefetch_evictions,
                "resident_loads": self.resident_loads,
            }

    def chunk_span(self, index: int, file_size: int) -> tuple[int, int]:
        start = index * self.chunk_size
        return start, min(start + self.chunk_size, file_size)

    # -- demand acquire --------------------------------------------------
    def acquire(self, key: tuple[str, int], size: int) -> tuple[Chunk, str]:
        """Pin a chunk for a demand read.

        Returns ``(chunk, status)`` where status is one of:
          ``"hit"``  bytes are ready, copy them.
          ``"wait"`` another loader has the fetch in flight, wait on ready.
          ``"load"`` this caller owns the fetch; it must refill() or fail().
        """
        with self._lock:
            chunk = self._chunks.get(key)
            if chunk is not None and chunk.ready.is_set() and chunk.error is None:
                chunk.pins += 1
                self._touch(chunk)
                self.accesses += 1
                self.hits += 1
                return chunk, "hit"
            if chunk is not None and chunk.ready.is_set() and chunk.error is not None:
                # A failed chunk is recycled in place: its waiters already hold
                # pins and will either observe the new result or wake at once
                # on the stale event.  Starting a fresh placeholder under the
                # same key is not an option while an old pin exists.
                chunk.data = None
                chunk.error = None
                chunk.ready.clear()
                chunk.loading = True
                chunk.kind = "demand"
                chunk.owner = None
                chunk.pins += 1
                self._touch(chunk)
                self.accesses += 1
                self.hits += 1
                self.resident_loads += 1
                return chunk, "load"
            if chunk is not None:
                chunk.pins += 1
                self._touch(chunk)
                self.accesses += 1
                self.hits += 1   # resident/in-flight counts as served from cache
                if chunk.loading:
                    return chunk, "wait"
                chunk.loading = True
                self.resident_loads += 1
                return chunk, "load"
            self.accesses += 1
            self.misses += 1
            self._make_room(size, allow_demand_eviction=True)
            self._alloc_seq += 1
            self._use_seq += 1
            chunk = Chunk(
                key=key,
                size=size,
                kind="demand",
                pins=1,
                loading=True,
                alloc_seq=self._alloc_seq,
                used_seq=self._use_seq,
            )
            self._insert_locked(chunk)
            self.resident_loads += 1
            return chunk, "load"

    # -- prefetch reservation -------------------------------------------
    def reserve_prefetch(
        self, key: tuple[str, int], size: int, owner: str
    ) -> Chunk | None:
        """Pin and reserve a chunk for readahead.

        Returns ``None`` if the chunk is already present/loading, or if there
        is no room without evicting an unpinned *demand* chunk.  Readahead is
        refused rather than allowed to push out data a short request is using;
        it may only recycle unpinned prefetch chunks (``borrow`` order) or its
        own pool's older entries (``lru``, a per-stream pool).
        """
        with self._lock:
            if key in self._chunks:
                return None
            self._make_room_prefetch_only(size)
            if self.bytes_used + size > self.capacity_bytes:
                return None
            self._alloc_seq += 1
            self._use_seq += 1
            chunk = Chunk(
                key=key,
                size=size,
                kind="prefetch",
                owner=owner,
                pins=1,
                loading=True,
                alloc_seq=self._alloc_seq,
                used_seq=self._use_seq,
            )
            self._insert_locked(chunk)
            return chunk

    # -- completion ------------------------------------------------------
    def refill(self, chunk: Chunk, data: bytes) -> None:
        if len(data) != chunk.size:
            raise StoreInvariantError(
                f"refill size mismatch for {chunk.key}: "
                f"wanted {chunk.size}, got {len(data)}"
            )
        chunk.data = data
        chunk.loading = False
        chunk.ready.set()

    def fail(self, chunk: Chunk, error: BaseException) -> None:
        chunk.error = error
        chunk.loading = False
        chunk.ready.set()

    def release(self, chunk: Chunk) -> None:
        with self._lock:
            if chunk.pins <= 0:
                raise StoreInvariantError(f"unpin of unpinned chunk {chunk.key}")
            chunk.pins -= 1

    def discard_unpinned(self, chunk: Chunk) -> None:
        """Remove a chunk that failed and is not pinned by anyone."""
        with self._lock:
            if chunk.pins == 0:
                self._remove_locked(chunk.key)
    def evict_owned_prefetch(self, owner: str) -> int:
        """Drop every unpinned prefetch chunk scheduled by ``owner``."""
        with self._lock:
            victims = [
                c
                for c in self._chunks.values()
                if c.kind == "prefetch" and c.owner == owner and c.pins == 0
            ]
            for c in victims:
                self._remove_locked(c.key)
            return len(victims)

    def clear_unpinned(self) -> int:
        with self._lock:
            victims = [c for c in self._chunks.values() if c.pins == 0]
            for c in victims:
                self._remove_locked(c.key)
            return len(victims)

    def owned_prefetch_bytes(self, owner: str) -> int:
        with self._lock:
            return sum(
                c.size for c in self._chunks.values()
                if c.kind == "prefetch" and c.owner == owner
            )

    # -- introspection ---------------------------------------------------
    def contains(self, key: tuple[str, int]) -> bool:
        with self._lock:
            return key in self._chunks

    def get_if_present(self, key: tuple[str, int]) -> Chunk | None:
        with self._lock:
            return self._chunks.get(key)

    def pinned_bytes(self) -> int:
        with self._lock:
            return sum(c.size for c in self._chunks.values() if c.pins > 0)

    def live_chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def all_unpinned(self) -> bool:
        with self._lock:
            return all(c.pins == 0 for c in self._chunks.values())

    # -- internals (lock held) -------------------------------------------
    def _make_room(self, needed: int, allow_demand_eviction: bool) -> None:
        while self.bytes_used + needed > self.capacity_bytes:
            victim = self._pick_victim(allow_demand_eviction)
            if victim is None:
                # everything usable is pinned; exceeding capacity is allowed
                # and shows up as a peak-occupancy overshoot.
                return
            self._remove_locked(victim.key)
            self.evictions += 1
            if victim.kind == "prefetch":
                self.prefetch_evictions += 1

    def _make_room_prefetch_only(self, needed: int) -> None:
        """Evict only unpinned *prefetch* chunks to fit a prefetch chunk."""
        while self.bytes_used + needed > self.capacity_bytes:
            candidates = [
                c
                for c in self._chunks.values()
                if c.pins == 0 and c.kind == "prefetch"
            ]
            if not candidates:
                return
            victim = min(candidates, key=lambda c: c.used_seq)
            self._remove_locked(victim.key)
            self.evictions += 1
            self.prefetch_evictions += 1

    def _pick_victim(self, allow_demand_eviction: bool = True) -> Chunk | None:
        candidates = [c for c in self._chunks.values() if c.pins == 0]
        if not allow_demand_eviction:
            candidates = [c for c in candidates if c.kind == "prefetch"]
        if not candidates:
            return None
        if self.evict_order == "borrow":
            prefetch = [c for c in candidates if c.kind == "prefetch"]
            if prefetch:
                candidates = prefetch
        return min(candidates, key=lambda c: c.used_seq)

    def _insert_locked(self, chunk: Chunk) -> None:
        self._chunks[chunk.key] = chunk
        self.bytes_used += chunk.size
        self.peak_bytes = max(self.peak_bytes, self.bytes_used)

    def _touch(self, chunk: Chunk) -> None:
        self._use_seq += 1
        chunk.used_seq = self._use_seq

    def _remove_locked(self, key: tuple[str, int]) -> Chunk | None:
        chunk = self._chunks.pop(key, None)
        if chunk is None:
            return None
        self.bytes_used -= chunk.size
        chunk.data = None
        return chunk
