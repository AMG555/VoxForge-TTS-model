#!/usr/bin/env python3
"""Resume a large HTTP file download with parallel byte-range curl workers.

Reuses an existing contiguous prefix at `out_path` (if present), downloads the
remaining byte ranges concurrently, concatenates, verifies the expected SHA-256,
and atomically replaces the output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

EXPECTED_SIZE = 1_402_789_408
EXPECTED_SHA256 = "ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c"
URL = (
    "https://huggingface.co/Aditya02/IndicF5/resolve/"
    "2e5d2a01831de19cad0255fb4ce89e0fcd2c377e/model.safetensors"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_range(url: str, start: int, end: int, out: Path) -> None:
    expected = end - start + 1
    cmd = [
        "curl.exe",
        "-L",
        "--fail",
        "--retry",
        "4",
        "--retry-delay",
        "2",
        "--range",
        f"{start}-{end}",
        "-sS",
        "-o",
        str(out),
        url,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"curl range {start}-{end} failed rc={proc.returncode}: {proc.stderr.strip()}")
    size = out.stat().st_size if out.exists() else 0
    if size != expected:
        raise RuntimeError(f"range {start}-{end} size mismatch: got {size}, expected {expected}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()

    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    prefix_size = out.stat().st_size if out.exists() else 0
    if prefix_size > EXPECTED_SIZE:
        raise SystemExit(f"existing file larger than expected: {prefix_size}")
    print(f"prefix={prefix_size} remaining={EXPECTED_SIZE - prefix_size}", flush=True)

    parts_dir = out.parent / ".parallel_parts"
    if parts_dir.exists():
        shutil.rmtree(parts_dir)
    parts_dir.mkdir(parents=True)

    remaining = EXPECTED_SIZE - prefix_size
    chunk = (remaining + args.jobs - 1) // args.jobs
    ranges: list[tuple[int, int, Path]] = []
    for i in range(args.jobs):
        start = prefix_size + i * chunk
        if start >= EXPECTED_SIZE:
            break
        end = min(EXPECTED_SIZE - 1, start + chunk - 1)
        ranges.append((start, end, parts_dir / f"part_{i:02d}"))

    started = time.perf_counter()
    errors: list[str] = []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {
            pool.submit(download_range, URL, start, end, part): (start, end, part)
            for start, end, part in ranges
        }
        for fut in as_completed(futures):
            start, end, part = futures[fut]
            try:
                fut.result()
                print(
                    f"done {part.name} {start}-{end} ({part.stat().st_size / 1e6:.1f} MB) "
                    f"elapsed={time.perf_counter() - started:.0f}s",
                    flush=True,
                )
            except Exception as exc:
                errors.append(str(exc))
                print(f"ERROR {part.name}: {exc}", flush=True)
    if errors:
        print(json.dumps({"errors": errors}), file=sys.stderr)
        return 1

    assembled = out.with_suffix(out.suffix + ".assembled")
    hasher = hashlib.sha256()
    with assembled.open("wb") as dst:
        if prefix_size:
            with out.open("rb") as src:
                left = prefix_size
                while left:
                    block = src.read(min(4 * 1024 * 1024, left))
                    if not block:
                        raise RuntimeError("prefix ended unexpectedly")
                    dst.write(block)
                    hasher.update(block)
                    left -= len(block)
        for _start, _end, part in ranges:
            with part.open("rb") as src:
                for block in iter(lambda: src.read(4 * 1024 * 1024), b""):
                    dst.write(block)
                    hasher.update(block)
    digest = hasher.hexdigest()
    size = assembled.stat().st_size
    print(f"assembled size={size} sha256={digest} elapsed={time.perf_counter() - started:.0f}s", flush=True)
    if size != EXPECTED_SIZE or digest != EXPECTED_SHA256:
        print(f"verification failed: expected size={EXPECTED_SIZE} sha={EXPECTED_SHA256}", file=sys.stderr)
        return 2
    assembled.replace(out)
    print("verified and replaced model.safetensors", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
