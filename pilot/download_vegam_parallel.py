#!/usr/bin/env python3
"""Parallel ranged download for the Vegam Malayalam ASR model."""

from __future__ import annotations

import concurrent.futures
import os
import sys
import time
from pathlib import Path

import requests

BASE = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model")
DEST = BASE / "models" / "vegam-whisper-medium-ml-int8" / "model.bin"
URL = "https://huggingface.co/smcproject/vegam-whisper-medium-ml-int8/resolve/main/model.bin"
TOTAL = 784900980
CHUNK = 64 * 1024 * 1024


def token() -> str:
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    token_path = Path.home() / ".cache" / "huggingface" / "token"
    if not token_path.exists():
        raise RuntimeError(
            f"Missing Hugging Face token: set HF_TOKEN env var or create {token_path}"
        )
    return token_path.read_text(encoding="utf-8").strip()


def fetch_range(idx: int, start: int, end: int, tok: str) -> int:
    part = DEST.with_suffix(f".part{idx:02d}")
    expected = end - start + 1
    for attempt in range(1, 9):
        have = part.stat().st_size if part.exists() else 0
        if have == expected:
            return expected
        headers = {"Authorization": f"Bearer {tok}", "Range": f"bytes={start + have}-{end}"}
        try:
            with requests.get(URL, headers=headers, stream=True, timeout=(20, 120)) as resp:
                if resp.status_code != 206:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                with part.open("ab") as fh:
                    for block in resp.iter_content(chunk_size=1024 * 1024):
                        if block:
                            fh.write(block)
            if part.stat().st_size != expected:
                raise RuntimeError(f"short part {part.stat().st_size}/{expected}")
            return expected
        except Exception as exc:
            print(f"chunk {idx} attempt {attempt} failed: {exc}", flush=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"chunk {idx} failed")


def main() -> int:
    tok = token()
    ranges = []
    start = 0
    idx = 0
    while start < TOTAL:
        end = min(TOTAL - 1, start + CHUNK - 1)
        ranges.append((idx, start, end))
        idx += 1
        start = end + 1
    t0 = time.perf_counter()
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(fetch_range, i, s, e, tok): i for i, s, e in ranges}
        for fut in concurrent.futures.as_completed(futs):
            n = fut.result()
            done += n
            print(f"done chunk {futs[fut]} total={done}/{TOTAL} ({done/TOTAL*100:.1f}%) in {time.perf_counter()-t0:.0f}s", flush=True)
    with DEST.open("wb") as out:
        for i, _s, _e in ranges:
            part = DEST.with_suffix(f".part{i:02d}")
            with part.open("rb") as fh:
                while True:
                    block = fh.read(8 * 1024 * 1024)
                    if not block:
                        break
                    out.write(block)
            part.unlink()
    print(f"final size={DEST.stat().st_size} elapsed={time.perf_counter()-t0:.0f}s")
    return 0 if DEST.stat().st_size == TOTAL else 1


if __name__ == "__main__":
    raise SystemExit(main())
