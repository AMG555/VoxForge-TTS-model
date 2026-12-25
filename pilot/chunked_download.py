#!/usr/bin/env python3
"""Chunked parallel range downloader with per-chunk retries and SHA verification."""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

EXPECTED_SIZE = 1_402_789_408
EXPECTED_SHA256 = "ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c"
REV = "2e5d2a01831de19cad0255fb4ce89e0fcd2c377e"
URLS = [
    f"https://hf-mirror.com/Aditya02/IndicF5/resolve/{REV}/model.safetensors",
    f"https://huggingface.co/Aditya02/IndicF5/resolve/{REV}/model.safetensors",
]
CHUNK = 4 * 1024 * 1024


def fetch_chunk(index: int, start: int, end: int, parts_dir: Path) -> tuple[int, int, int]:
    expected = end - start + 1
    out = parts_dir / f"c_{index:05d}_{start}.bin"
    if out.exists() and out.stat().st_size == expected:
        return index, expected, 0
    tmp = out.with_suffix(".tmp")
    last_err = ""
    for attempt in range(1, 9):
        url = URLS[(attempt + index) % len(URLS)]
        if tmp.exists():
            tmp.unlink()
        cmd = [
            "curl.exe",
            "--http1.1",
            "-L",
            "--fail",
            "--max-time",
            "75",
            "--range",
            f"{start}-{end}",
            "-sS",
            "-o",
            str(tmp),
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0 and tmp.exists() and tmp.stat().st_size == expected:
            tmp.replace(out)
            return index, expected, attempt - 1
        size = tmp.stat().st_size if tmp.exists() else 0
        last_err = f"rc={proc.returncode} size={size}/{expected} {proc.stderr.strip()[:120]}"
        time.sleep(min(4.0, 0.5 * attempt))
    raise RuntimeError(f"chunk {index} range {start}-{end} failed after 8 attempts: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix_size = out.stat().st_size if out.exists() else 0
    if prefix_size > EXPECTED_SIZE:
        raise SystemExit(f"existing file larger than expected: {prefix_size}")
    print(f"prefix={prefix_size} remaining={EXPECTED_SIZE - prefix_size}", flush=True)

    parts_dir = out.parent / ".chunk_parts"
    parts_dir.mkdir(exist_ok=True)

    chunks: list[tuple[int, int, int]] = []
    start = prefix_size
    index = 0
    while start < EXPECTED_SIZE:
        end = min(EXPECTED_SIZE - 1, start + CHUNK - 1)
        chunks.append((index, start, end))
        start = end + 1
        index += 1
    total_chunks = len(chunks)
    total_bytes = EXPECTED_SIZE - prefix_size
    started = time.perf_counter()
    retried = 0
    done_bytes = 0
    errors: list[str] = []

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(fetch_chunk, idx, s, e, parts_dir): (idx, s, e)
            for idx, s, e in chunks
        }
        completed = 0
        for fut in as_completed(futures):
            idx, s, e = futures[fut]
            try:
                _idx, nbytes, retries = fut.result()
                retried += retries
                done_bytes += nbytes
                completed += 1
                if completed % 20 == 0 or completed == total_chunks:
                    elapsed = time.perf_counter() - started
                    rate = done_bytes / 1e6 / max(elapsed, 1e-9)
                    pct = 100.0 * (prefix_size + done_bytes) / EXPECTED_SIZE
                    print(
                        f"chunks {completed}/{total_chunks} pct={pct:.1f}% "
                        f"rate={rate:.2f}MB/s retries={retried} elapsed={elapsed:.0f}s",
                        flush=True,
                    )
            except Exception as exc:
                errors.append(str(exc))
                print(f"ERROR chunk {idx}: {exc}", flush=True)

    if errors:
        print(f"{len(errors)} chunk failures; rerun to resume", file=sys.stderr)
        return 1

    print("all chunks complete; assembling", flush=True)
    assembled = out.with_suffix(out.suffix + ".assembled")
    hasher = hashlib.sha256()
    with assembled.open("wb") as dst:
        if prefix_size:
            with out.open("rb") as src:
                left = prefix_size
                while left:
                    block = src.read(8 * 1024 * 1024)
                    if not block:
                        raise RuntimeError("prefix ended unexpectedly")
                    dst.write(block)
                    hasher.update(block)
                    left -= len(block)
        for _idx, s, e in chunks:
            part = next(iter(parts_dir.glob(f"c_{_idx:05d}_{s}.bin")))
            with part.open("rb") as src:
                for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    dst.write(block)
                    hasher.update(block)
    digest = hasher.hexdigest()
    size = assembled.stat().st_size
    print(f"assembled size={size} sha256={digest} elapsed={time.perf_counter() - started:.0f}s", flush=True)
    if size != EXPECTED_SIZE or digest != EXPECTED_SHA256:
        print(
            f"verification failed: expected size={EXPECTED_SIZE} sha={EXPECTED_SHA256}",
            file=sys.stderr,
        )
        return 2
    assembled.replace(out)
    shutil.rmtree(parts_dir, ignore_errors=True)
    for stale in out.parent.glob(".parallel_parts"):
        shutil.rmtree(stale, ignore_errors=True)
    print("VERIFIED_OK model.safetensors", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
