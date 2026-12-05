"""Compare prefetch-placement policies against a speed-limited local disk.

Run:  python3 -m bench.compare  [--files N] [--size MB] [--mbps R] ...

For each mode (``plain``, ``per_stream``, ``shared_borrow``) several streams
read real local files concurrently through ``SpeedLimitedDisk``.  The workload
mixes sequential scans (which trigger readahead) with random short reads
(which must not be starved by readahead).  We report:

* cold-read tail latency (p50/p95/p99 over reads that had to touch the device)
* chunk hit ratio and prefetch usefulness (prefetched chunks actually consumed)
* peak cached-occupancy bytes (demand + prefetch) against the configured bound
* a byte-for-byte check of every request's range

The same backing files and seeds are reused across modes so results differ
only in cache policy.
"""

from __future__ import annotations

import argparse
import os
import random
import statistics
import tempfile
import threading
import time

from chunkcache import ChunkedFileCache, LocalFileDisk, SpeedLimitedDisk
from chunkcache.backend import expected_bytes, make_zero_file


def percentile(samples, q):
    if not samples:
        return float("nan")
    ordered = sorted(samples)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def build_files(tmp, file_count, file_size, chunk_size, seed):
    files = []
    for i in range(file_count):
        path = os.path.join(tmp, f"file{i}.bin")
        make_zero_file(path, file_size, chunk_seed=seed + i)
        files.append(
            {
                "file_id": f"f{i}",
                "path": path,
                "seed": seed + i,
                "size": file_size,
                "disk_bytes": os.path.getsize(path),
            }
        )
    return files


def run_reader(
    stream, file_id, seed, file_size, chunk_size, rng_seed, n_requests, errors,
    random_into=None, seq_into=None, sequential_fraction=0.55,
):
    """Mixed workload: alternating sequential scan bursts and random reads.

    Every returned buffer is checked against the generator's expected bytes
    for that exact range.  ``random_into`` / ``seq_into`` collect wall time
    per request class so a slowdown of short random reads can be spotted even
    while scans dominate the aggregate.
    """
    rng = random.Random(rng_seed)
    pos = rng.randint(0, chunk_size)
    for _ in range(n_requests):
        sequential = rng.random() < sequential_fraction and pos + 1 < file_size
        if sequential:
            length = min(rng.randint(chunk_size // 4, chunk_size), file_size - pos)
            offset = pos
            pos = min(file_size, offset + length)
        else:
            offset = rng.randint(0, file_size - 1)
            length = min(rng.randint(1, chunk_size // 2), file_size - offset)
            pos = offset + length
        want = expected_bytes(seed, offset, length)
        t0 = time.perf_counter()
        got = stream.read(offset, length)
        dt = time.perf_counter() - t0
        if sequential and seq_into is not None:
            seq_into.append(dt)
        elif not sequential and random_into is not None:
            random_into.append(dt)
        if got != want:
            errors.append(f"{file_id}: offset={offset} len={length} mismatched")


def one_mode(
    mode, files, *, chunk_size, capacity_bytes, readahead, requests, readers,
    base_latency_s, mbps, jitter, seed, sequential_fraction=0.55,
):
    disk = SpeedLimitedDisk(
        LocalFileDisk({f["file_id"]: f["path"] for f in files}),
        base_latency_s=base_latency_s,
        bandwidth_bytes_per_s=mbps * 1024 * 1024,
        jitter=jitter,
        seed=seed,
    )
    cache = ChunkedFileCache(
        disk,
        chunk_size=chunk_size,
        capacity_bytes=capacity_bytes,
        mode=mode,
        readahead_chunks=readahead,
    )
    # Audit every request's bytes against the file generator, not just totals.
    seeds = {f["file_id"]: f["seed"] for f in files}
    cache.set_verifier(lambda fid, off, ln: expected_bytes(seeds[fid], off, ln))
    errors: list[str] = []
    latencies: list[float] = []
    cold_latencies: list[float] = []
    random_latencies: list[float] = []
    seq_latencies: list[float] = []
    prefetch_consumed = [0]
    demand_served = [0]
    verify_lock = threading.Lock()
    streams = []

    def worker(idx, f):
        stream = cache.open_stream().bind(f["file_id"])
        try:
            run_reader(
                stream, f["file_id"], f["seed"], f["size"],
                chunk_size, seed + idx, requests, errors,
                random_into=random_latencies, seq_into=seq_latencies,
                sequential_fraction=sequential_fraction,
            )
            st = stream.stats()
            with verify_lock:
                prefetch_consumed[0] += st.prefetch_chunk_hits
                demand_served[0] += st.demand_chunk_hits
        finally:
            streams.append(stream)

    threads = []
    for i in range(readers):
        f = files[i % len(files)]
        t = threading.Thread(target=worker, args=(i, f))
        threads.append(t)
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    # collect per-stream latency lists then close (close returns prefetched)
    for s in streams:
        st = s.stats()
        latencies.extend(st.latency_samples)
        cold_latencies.extend(st.cold_latency_samples)
    bytes_before_close = cache.shared_pool.bytes_used
    owned_before_close = sum(
        s.owned_prefetch_bytes() for s in streams
    ) if cache.mode != "plain" else 0
    for s in streams:
        s.close()
    leftover = cache.shared_pool.bytes_used
    pinned_after_close = cache.shared_pool.pinned_bytes()
    owned_prefetch_after_close = 0
    if cache.mode != "plain":
        # every stream is closed: each must have returned its readahead pages
        owned_prefetch_after_close = sum(
            s.owned_prefetch_bytes() for s in streams
        )
    leaked_pins = pinned_after_close > 0
    stats = cache.stats()
    live_served = sum(s.stats().bytes_served for s in streams)
    cache.close()
    expected_pages = (
        stats["prefetch_loads"] + stats["demand_loads"]
        + prefetch_consumed[0] + demand_served[0]
    )
    # Every demand chunk load is billed at its real chunk size; prefetched
    # chunks are always full chunks.  backend_read_bytes is ground truth.
    accounted = stats["backend_read_bytes"] - stats["prefetch_bytes"]
    return {
        "mode": mode,
        "wall_s": wall,
        "errors": errors,
        "lat_p50_ms": percentile(latencies, 0.5) * 1e3,
        "lat_p95_ms": percentile(latencies, 0.95) * 1e3,
        "lat_p99_ms": percentile(latencies, 0.99) * 1e3,
        "cold_p50_ms": percentile(cold_latencies, 0.5) * 1e3,
        "cold_p95_ms": percentile(cold_latencies, 0.95) * 1e3,
        "cold_p99_ms": percentile(cold_latencies, 0.99) * 1e3,
        "rand_p50_ms": percentile(random_latencies, 0.5) * 1e3,
        "rand_p95_ms": percentile(random_latencies, 0.95) * 1e3,
        "rand_p99_ms": percentile(random_latencies, 0.99) * 1e3,
        "seq_p50_ms": percentile(seq_latencies, 0.5) * 1e3,
        "seq_p99_ms": percentile(seq_latencies, 0.99) * 1e3,
        "cold_reads": len(cold_latencies),
        "reads": stats["shared_pool"]["accesses"],
        "hits": stats["shared_pool"]["hits"],
        "hit_rate": stats["shared_pool"]["hit_rate"],
        "peak_bytes": stats["shared_pool"]["peak_bytes"],
        "capacity_bytes": capacity_bytes,
        "prefetch_bytes": stats["prefetch_bytes"],
        "prefetch_loads": stats["prefetch_loads"],
        "prefetch_skips": stats["prefetch_skips"],
        "demand_loads": stats["demand_loads"],
        "backend_read_bytes": stats["backend_read_bytes"],
        "backend_read_ops": stats["backend_read_ops"],
        "served_by_source": stats["served_by_source"],
        "prefetch_consumed": prefetch_consumed[0],
        "demand_served": demand_served[0],
        "bytes_served": live_served,
        "leftover_bytes": leftover,
        "pinned_after_close": pinned_after_close,
        "owned_prefetch_after_close": owned_prefetch_after_close,
        "bytes_before_close": bytes_before_close,
        "owned_prefetch_before_close": owned_before_close,
        "verification": stats["verification"],
        "leaked_pins": leaked_pins,
        "errors_count": len(errors),
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", type=int, default=4)
    ap.add_argument("--size-mb", type=int, default=8)
    ap.add_argument("--chunk-kb", type=int, default=64)
    ap.add_argument("--cache-mb", type=int, default=8)
    ap.add_argument("--readahead", type=int, default=8)
    ap.add_argument("--requests", type=int, default=400)
    ap.add_argument("--readers", type=int, default=4)
    ap.add_argument("--latency-ms", type=float, default=3.0)
    ap.add_argument("--mbps", type=float, default=300.0)
    ap.add_argument("--jitter", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument(
        "--sequential", type=float, default=0.55,
        help="fraction of reads that continue a sequential scan (rest random)",
    )
    args = ap.parse_args(argv)

    chunk_size = args.chunk_kb * 1024
    capacity = args.cache_mb * 1024 * 1024
    with tempfile.TemporaryDirectory() as tmp:
        files = build_files(
            tmp, args.files, args.size_mb * 1024 * 1024, chunk_size, args.seed
        )
        results = []
        for mode in ("plain", "per_stream", "shared_borrow"):
            results.append(
                one_mode(
                    mode, files,
                    chunk_size=chunk_size,
                    capacity_bytes=capacity,
                    readahead=args.readahead,
                    requests=args.requests,
                    readers=args.readers,
                    base_latency_s=args.latency_ms / 1000.0,
                    mbps=args.mbps,
                    jitter=args.jitter,
                    seed=args.seed,
                    sequential_fraction=args.sequential,
                )
            )
    print_table(results)
    return results


def print_table(results):
    cols = [
        ("mode", "%s", lambda r: r["mode"]),
        ("wall s", "%.2f", lambda r: r["wall_s"]),
        ("hit%", "%.1f", lambda r: r["hit_rate"] * 100),
        ("cold n", "%d", lambda r: r["cold_reads"]),
        ("cold p50 ms", "%.2f", lambda r: r["cold_p50_ms"]),
        ("cold p95 ms", "%.2f", lambda r: r["cold_p95_ms"]),
        ("cold p99 ms", "%.2f", lambda r: r["cold_p99_ms"]),
        ("rand p50", "%.2f", lambda r: r["rand_p50_ms"]),
        ("rand p99", "%.2f", lambda r: r["rand_p99_ms"]),
        ("seq p99", "%.2f", lambda r: r["seq_p99_ms"]),
        ("peak/cap", "%s", lambda r: f'{r["peak_bytes"]/r["capacity_bytes"]:.2f}'),
        ("pref MB", "%.1f", lambda r: r["prefetch_bytes"] / 2**20),
        ("pref hit", "%d", lambda r: r["prefetch_consumed"]),
        ("served MB", "%.1f", lambda r: r["bytes_served"] / 2**20),
        ("bytes ok", "%s", lambda r: "yes" if r["verification"]["failed"] == 0 else f"NO({r['verification']['failed']})"),
        ("leftover", "%d", lambda r: r["leftover_bytes"]),
        ("own pref", "%d", lambda r: r["owned_prefetch_after_close"]),
        ("pins ok", "%s", lambda r: "yes" if not r["leaked_pins"] else "NO"),
    ]
    header = "  ".join(name for name, _, _ in cols)
    print(header)
    print("-" * len(header))
    for r in results:
        print("  ".join(fmt % fn(r) for _, fmt, fn in cols))
    print()
    print("legend: rand/seq are per-request wall time by read class;")
    print("        leftover = shared-pool bytes after every stream closed;")
    print("        own pref = readahead bytes still owned after close (must be 0).")


if __name__ == "__main__":
    main()
