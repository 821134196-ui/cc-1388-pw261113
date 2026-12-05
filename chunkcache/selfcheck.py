"""Concurrent stress check, runnable without pytest.

Usage: python3 -m chunkcache.selfcheck  (from the repo root)
"""

from __future__ import annotations

import os
import random
import tempfile
import threading
import traceback

from .backend import LocalFileDisk, SpeedLimitedDisk, expected_bytes, make_zero_file, sha


def _worker(cache, file_id, file_size, chunk_size, seed, errors, samples, n_reads):
    rng = random.Random(seed)
    stream = cache.open_stream().bind(file_id)
    try:
        for _ in range(n_reads):
            kind = rng.random()
            if kind < 0.6:
                length = rng.randint(1, chunk_size * 3)
                offset = stream._last_end if getattr(stream, "_last_end", 0) else 0
                offset = min(offset, file_size - 1)
                length = min(length, file_size - offset)
                if rng.random() < 0.2:
                    offset = rng.randint(0, file_size - 1)
                    length = min(length, file_size - offset)
            else:
                offset = rng.randint(0, max(0, file_size - 1))
                length = min(rng.randint(1, chunk_size * 2), file_size - offset)
            want = expected_bytes(seed, offset, length)
            got = stream.read(offset, length)
            if got != want:
                errors.append(
                    f"mismatch offset={offset} len={length} got={len(got)} "
                    f"want={len(want)}"
                )
            stream._last_end = offset + length
            samples.append(got)
    except BaseException:
        errors.append(traceback.format_exc())
    finally:
        stream.close()


def run(trials: int = 20, chunk_size: int = 64 * 1024) -> None:
    failures = 0
    for trial in range(trials):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "data")
            size = chunk_size * 64 + 1234
            make_zero_file(path, size, chunk_seed=11)
            disk = SpeedLimitedDisk(
                LocalFileDisk({"f": path}),
                base_latency_s=0.0,
                bandwidth_bytes_per_s=64 * 1024 * 1024,
                jitter=0.25,
                seed=trial,
            )
            mode = ["plain", "per_stream", "shared_borrow"][trial % 3]
            cache = cache_mod().ChunkedFileCache(
                disk,
                chunk_size=chunk_size,
                capacity_bytes=chunk_size * 12,
                mode=mode,
                readahead_chunks=4,
            )
            errors: list[str] = []
            threads = []
            for i in range(6):
                t = threading.Thread(
                    target=_worker,
                    args=(cache, "f", size, chunk_size, 11, errors, [], 40),
                    name=f"reader{i}",
                )
                threads.append(t)
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            cache.close()
            assert cache.shared_pool.all_unpinned(), "pins leaked after close"
            assert cache.shared_pool.bytes_used == 0, (
                f"bytes left after close: {cache.shared_pool.bytes_used}"
            )
            if errors:
                failures += 1
                print(f"TRIAL {trial} mode={mode} FAILED")
                for e in errors[:3]:
                    print(e)
    if failures:
        raise SystemExit(f"{failures}/{trials} trials failed")
    print(f"selfcheck OK: {trials} trials")


def cache_mod():
    from . import cache
    return cache


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    run()
