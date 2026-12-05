"""Chunked file read cache: demand reads, sequential prefetch, cancellation.

Read path
---------
``Stream.read(offset, length)`` walks the chunk-aligned range; for each chunk
it gets a *pinned* ``Chunk`` from the nearest pool, copies the requested bytes
out, then unpins against the same pool.  Because the chunk stays pinned until
the copy is done, eviction or cancellation can never free the source bytes
mid-read.  Concurrent readers of the same missing chunk coalesce on one
backend fetch.

Prefetch path
-------------
After a read that continues a sequential scan, the stream queues the next
``readahead_chunks`` chunks beyond the read end.  One worker thread per stream
issues them in order; a reservation pins its chunk for the fetch.

Modes / where prefetch lives
----------------------------
``plain``          no prefetch at all.
``per_stream``     shared demand pool + an *independent* prefetch pool per
                   stream.  Readahead can only evict that stream's own
                   prefetched chunks, never demand bytes.
``shared_borrow``  one shared pool.  Prefetch borrows spare capacity; a demand
                   miss evicts unpinned prefetch before unpinned demand, and
                   prefetch is refused rather than evicting unpinned demand.

Cancellation
------------
``Stream.close()``: mark closed (no new jobs, no fresh prefetch starts),
drain the queue, join the worker (finishing at most one in-flight fetch),
then drop every prefetch chunk the stream still owns.  After ``close()``
returns the stream holds no pins and owns no resident prefetch bytes.
"""

from __future__ import annotations

import queue
import threading
import time

from .store import Chunk, ChunkPool


class CacheError(RuntimeError):
    pass


class StreamClosedError(CacheError):
    pass


MODES = ("plain", "per_stream", "shared_borrow")


class _StreamStats:
    __slots__ = (
        "reads", "bytes_served", "cold_reads", "demand_chunk_hits",
        "demand_chunk_loads", "prefetch_chunk_hits", "coalesced_waits",
        "latency_samples", "cold_latency_samples",
        "prefetch_scheduled", "prefetch_skipped", "prefetch_bytes",
    )

    def __init__(self) -> None:
        self.reads = 0
        self.bytes_served = 0
        self.cold_reads = 0
        self.demand_chunk_hits = 0
        self.demand_chunk_loads = 0
        self.prefetch_chunk_hits = 0
        self.coalesced_waits = 0
        self.latency_samples: list[float] = []
        self.cold_latency_samples: list[float] = []
        self.prefetch_scheduled = 0
        self.prefetch_skipped = 0
        self.prefetch_bytes = 0

    def summary(self) -> dict:
        return {slot: getattr(self, slot) for slot in self.__slots__}


class ChunkedFileCache:
    def __init__(
        self,
        backend,
        *,
        chunk_size: int = 64 * 1024,
        capacity_bytes: int = 8 * 1024 * 1024,
        mode: str = "shared_borrow",
        readahead_chunks: int = 8,
        prefetch_pool_capacity_bytes: int | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if chunk_size <= 0 or capacity_bytes <= 0:
            raise ValueError("chunk_size and capacity_bytes must be positive")
        if readahead_chunks < 0:
            raise ValueError("readahead_chunks must be >= 0")
        self.backend = backend
        self.chunk_size = chunk_size
        self.mode = mode
        self.readahead_chunks = readahead_chunks
        if prefetch_pool_capacity_bytes is None:
            # Two readahead windows: one being consumed while the next fills.
            prefetch_pool_capacity_bytes = max(
                chunk_size, readahead_chunks * chunk_size * 2
            )
        self.prefetch_pool_capacity_bytes = prefetch_pool_capacity_bytes
        self.shared_pool = ChunkPool(
            capacity_bytes=capacity_bytes,
            chunk_size=chunk_size,
            evict_order="borrow" if mode == "shared_borrow" else "lru",
            name="shared",
        )
        self._lock = threading.Lock()
        self._streams: dict[str, Stream] = {}
        self._next_id = 0
        self._closed = False
        self.prefetch_bytes = 0
        self.prefetch_loads = 0
        self.prefetch_skips = 0
        self.demand_loads = 0
        self.prefetch_bytes_returned_on_close = 0
        self.served_by_source = {
            "hit": 0, "prefetch": 0, "wait": 0, "coalesced": 0,
            "demand_load": 0, "prefetch_load": 0, "prefetch_wait": 0,
        }
        self._verify_fn = None
        self.verification = {
            "checked": 0, "failed": 0, "bytes_checked": 0, "failures": [],
        }

    def set_verifier(self, fn) -> None:
        """Register ``fn(file_id, offset, length) -> expected bytes``.

        Every read then compares the returned buffer against the generator and
        records the outcome in ``stats()['verification']``, so a caller can
        audit each request, not just the total byte count.
        """
        self._verify_fn = fn

    def _record_source(self, source: str, size: int) -> None:
        with self._lock:
            self.served_by_source[source] += size

    def _record_verification(self, file_id, offset, length, got) -> None:
        fn = self._verify_fn
        if fn is None:
            return
        want = fn(file_id, offset, length)
        ok = got == want
        with self._lock:
            self.verification["checked"] += 1
            self.verification["bytes_checked"] += length
            if not ok:
                self.verification["failed"] += 1
                if len(self.verification["failures"]) < 10:
                    self.verification["failures"].append(
                        f"{file_id} offset={offset} len={length} "
                        f"got={len(got)}b expected={len(want)}b"
                    )

    # -- lifecycle -------------------------------------------------------
    def open_stream(self) -> Stream:
        with self._lock:
            if self._closed:
                raise CacheError("cache is closed")
            self._next_id += 1
            sid = f"s{self._next_id}"
            stream = Stream(self, sid)
            self._streams[sid] = stream
            return stream

    def _forget_stream(self, stream: Stream) -> None:
        with self._lock:
            self._streams.pop(stream.stream_id, None)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            streams = list(self._streams.values())
        for stream in streams:
            stream.close()
        self.shared_pool.clear_unpinned()

    def __enter__(self) -> ChunkedFileCache:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # -- reporting -------------------------------------------------------
    def stats(self) -> dict:
        with self._lock:
            streams = list(self._streams.values())
            closed = self._closed
        return {
            "mode": self.mode,
            "chunk_size": self.chunk_size,
            "capacity_bytes": self.shared_pool.capacity_bytes,
            "shared_pool": self.shared_pool.stats(),
            "streams": [s.stats().summary() for s in streams],
            "prefetch_bytes": self.prefetch_bytes,
            "prefetch_loads": self.prefetch_loads,
            "prefetch_skips": self.prefetch_skips,
            "demand_loads": self.demand_loads,
            "prefetch_bytes_returned_on_close": self.prefetch_bytes_returned_on_close,
            "served_by_source": dict(self.served_by_source),
            "verification": {
                **self.verification,
                "failures": list(self.verification["failures"]),
            },
            "backend_read_bytes": getattr(self.backend, "read_bytes", None),
            "backend_read_ops": getattr(self.backend, "read_ops", None),
            "closed": closed,
        }


class Stream:
    def __init__(self, cache: ChunkedFileCache, stream_id: str):
        self._cache = cache
        self.stream_id = stream_id
        self._backend = cache.backend
        self._chunk_size = cache.chunk_size
        self._file_id: str | None = None
        self._file_size: int | None = None
        self._stats = _StreamStats()
        self._state = threading.Lock()
        self._closed = False
        self._gen = 0
        self._next_offset: int | None = None
        self._prefetch_pool: ChunkPool | None = None
        if cache.mode == "per_stream":
            self._prefetch_pool = ChunkPool(
                capacity_bytes=cache.prefetch_pool_capacity_bytes,
                chunk_size=cache.chunk_size,
                evict_order="lru",
                name=f"prefetch:{stream_id}",
            )
        self._q: queue.Queue = queue.Queue()
        self._queued: set[tuple[str, int]] = set()
        self._queued_lock = threading.Lock()
        self._worker: threading.Thread | None = None
        self._worker_lock = threading.Lock()

    # -- public ----------------------------------------------------------
    def bind(self, file_id: str) -> Stream:
        size = self._backend.file_size(file_id)
        with self._state:
            self._file_id = file_id
            self._file_size = size
            self._next_offset = None
        return self

    def read(self, offset: int, length: int) -> bytes:
        """Return exactly ``length`` bytes at ``offset`` from the bound file."""
        if length < 0:
            raise ValueError("length must be >= 0")
        with self._state:
            if self._closed:
                raise StreamClosedError("stream is closed")
            file_id = self._file_id
            file_size = self._file_size
        if file_id is None:
            raise CacheError("bind() the stream before reading")
        if offset < 0 or offset + length > file_size:
            raise CacheError(
                f"read outside file: offset={offset} len={length} size={file_size}"
            )
        if length == 0:
            return b""

        t0 = time.perf_counter()
        out = bytearray()
        pos = offset
        end = offset + length
        cold = False
        while pos < end:
            index = pos // self._chunk_size
            c_start, c_end = self._span(index, file_size)
            chunk, pool, how = self._get_for_read(file_id, index, c_end - c_start)
            if how in ("demand_load", "prefetch_load"):
                cold = True
            self._cache._record_source(how, c_end - c_start)
            try:
                data = chunk.data
                if data is None:
                    raise CacheError(f"chunk {chunk.key} ready but has no bytes")
                out.extend(data[pos - c_start : min(end, c_end) - c_start])
            finally:
                pool.release(chunk)
            pos = c_end

        result = bytes(out)
        elapsed = time.perf_counter() - t0
        with self._state:
            st = self._stats
            st.reads += 1
            st.bytes_served += length
            st.latency_samples.append(elapsed)
            if cold:
                st.cold_reads += 1
                st.cold_latency_samples.append(elapsed)
        self._cache._record_verification(file_id, offset, length, result)
        self._maybe_prefetch(file_id, offset, end, file_size)
        return result

    def close(self) -> None:
        with self._state:
            if self._closed:
                return
            self._closed = True
            self._gen += 1
        # 1. Drop queued work so the worker can reach the sentinel.
        while True:
            try:
                item = self._q.get_nowait()
            except queue.Empty:
                break
            with self._queued_lock:
                self._queued.discard(item[1])
        # 2. Join the worker: it finishes at most the one fetch already in
        #    flight, releasing that reservation's pin before it exits.
        worker = self._worker
        if worker is not None:
            self._q.put(None)
            worker.join()
        # 3. Return every prefetched page this stream still owns.
        #    The worker has exited, so every prefetch reservation it held has
        #    been released; any remaining owned prefetch chunk is unpinned.
        if self._prefetch_pool is not None:
            returned = self._prefetch_pool.clear_unpinned()
        else:
            returned = self._cache.shared_pool.evict_owned_prefetch(self.stream_id)
        with self._cache._lock:
            self._cache.prefetch_bytes_returned_on_close += returned * self._chunk_size
        self._cache._forget_stream(self)

    def stats(self) -> _StreamStats:
        with self._state:
            return self._stats

    def prefetch_pool_stats(self) -> dict | None:
        if self._prefetch_pool is None:
            return None
        return self._prefetch_pool.stats()

    def owned_prefetch_bytes(self) -> int:
        if self._prefetch_pool is not None:
            return self._prefetch_pool.bytes_used
        return self._cache.shared_pool.owned_prefetch_bytes(self.stream_id)

    # -- demand path -----------------------------------------------------
    def _get_for_read(
        self, file_id: str, index: int, size: int
    ) -> tuple[Chunk, ChunkPool, str]:
        key = (file_id, index)
        own = self._prefetch_pool
        if own is not None and own.contains(key):
            chunk, status = own.acquire(key, size)
            if status == "hit":
                self._count("prefetch_hit")
                return chunk, own, "hit"
            if status == "wait":
                self._count("coalesced")
                self._wait(chunk)
                return chunk, own, "prefetch_wait"
            # "load": reserved but its fetch had not started.
            return self._load(own, chunk, file_id, index, size, "prefetch")

        pool = self._cache.shared_pool
        chunk, status = pool.acquire(key, size)
        if status == "hit":
            if chunk.kind == "prefetch":
                self._count("prefetch_hit")
                return chunk, pool, "prefetch"
            self._count("demand_hit")
            return chunk, pool, "hit"
        if status == "wait":
            self._count("coalesced")
            self._wait(chunk)
            return chunk, pool, "wait"
        return self._load(pool, chunk, file_id, index, size, "demand")

    def _load(
        self, pool: ChunkPool, chunk: Chunk, file_id: str, index: int,
        size: int, kind: str
    ) -> tuple[Chunk, ChunkPool, str]:
        try:
            data = self._backend.read(file_id, index * self._chunk_size, size)
        except BaseException as exc:  # noqa: BLE001
            pool.fail(chunk, exc)
            pool.release(chunk)
            pool.discard_unpinned(chunk)
            raise CacheError(f"backend read failed for {chunk.key}") from exc
        pool.refill(chunk, data)
        with self._cache._lock:
            self._cache.demand_loads += 1
        self._count("demand_load")
        return chunk, pool, ("demand_load" if kind == "demand" else "prefetch_load")

    def _wait(self, chunk: Chunk) -> None:
        chunk.ready.wait()
        if chunk.error is not None:
            raise CacheError(f"chunk load failed for {chunk.key}") from chunk.error

    def _count(self, name: str) -> None:
        with self._state:
            st = self._stats
            if name == "demand_hit":
                st.demand_chunk_hits += 1
            elif name == "prefetch_hit":
                st.prefetch_chunk_hits += 1
            elif name == "demand_load":
                st.demand_chunk_loads += 1
            elif name == "coalesced":
                st.coalesced_waits += 1

    # -- prefetch --------------------------------------------------------
    def _maybe_prefetch(
        self, file_id: str, offset: int, end: int, file_size: int
    ) -> None:
        depth = self._cache.readahead_chunks
        if depth <= 0 or self._cache.mode == "plain":
            return
        with self._state:
            if self._closed:
                return
            sequential = self._next_offset is not None and offset == self._next_offset
            self._next_offset = end
            gen = self._gen
        if not sequential:
            return
        last = (end - 1) // self._chunk_size
        for i in range(last + 1, last + 1 + depth):
            span_start, span_end = self._span(i, file_size)
            if span_start >= file_size:
                break
            self._enqueue(file_id, i, span_end - span_start, gen)

    def _enqueue(self, file_id: str, index: int, size: int, gen: int) -> None:
        key = (file_id, index)
        if self._already_available(key):
            return
        with self._queued_lock:
            if key in self._queued:
                return
            self._queued.add(key)
        with self._state:
            if self._closed or gen != self._gen:
                with self._queued_lock:
                    self._queued.discard(key)
                return
            self._stats.prefetch_scheduled += 1
        self._q.put(("load", key, size, gen))
        self._ensure_worker()

    def _already_available(self, key: tuple[str, int]) -> bool:
        own = self._prefetch_pool
        if own is not None:
            chunk = own.get_if_present(key)
            if chunk is not None:
                return True
        chunk = self._cache.shared_pool.get_if_present(key)
        return chunk is not None

    def _ensure_worker(self) -> None:
        if self._worker is not None:
            return
        with self._worker_lock:
            if self._worker is not None:
                return
            t = threading.Thread(
                target=self._worker_loop,
                name=f"prefetch-{self.stream_id}",
                daemon=True,
            )
            self._worker = t
            t.start()

    def _worker_loop(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            _, key, size, gen = item
            with self._queued_lock:
                self._queued.discard(key)
            try:
                self._do_prefetch(key, size, gen)
            except CacheError:
                # A failed readahead must not take the stream down; a later
                # demand read surfaces the error when it asks for that chunk.
                pass

    def _do_prefetch(self, key: tuple[str, int], size: int, gen: int) -> None:
        with self._state:
            if self._closed or gen != self._gen:
                return
        file_id, index = key
        own = self._prefetch_pool
        pool = own if own is not None else self._cache.shared_pool
        if self._cache.mode == "plain":
            return None
        chunk = pool.reserve_prefetch(key, size, owner=self.stream_id)
        if chunk is None:
            with self._cache._lock:
                self._cache.prefetch_skips += 1
            with self._state:
                self._stats.prefetch_skipped += 1
            return
        try:
            with self._state:
                if self._closed or gen != self._gen:
                    return
            try:
                data = self._backend.read(file_id, index * self._chunk_size, size)
            except BaseException as exc:  # noqa: BLE001
                pool.fail(chunk, exc)
                return
            pool.refill(chunk, data)
            with self._cache._lock:
                self._cache.prefetch_bytes += size
                self._cache.prefetch_loads += 1
            with self._state:
                self._stats.prefetch_bytes += size
        finally:
            # The pin covered only the fetch. A demand reader that raced in
            # holds its own pin, so the chunk survives the release.
            pool.release(chunk)

    # -- helpers ---------------------------------------------------------
    def _span(self, index: int, file_size: int) -> tuple[int, int]:
        start = index * self._chunk_size
        return start, min(start + self._chunk_size, file_size)
