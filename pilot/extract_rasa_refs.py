#!/usr/bin/env python3
"""Extract short Rasa prompt clips + transcripts from a local parquet slice."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
import soundfile as sf

PARQUET = Path(
    r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model\data\rasa\Malayalam\test-00000-of-00007.parquet"
)
OUT_DIR = Path(
    r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model\pilot\refs"
)
TARGET_STYLES = ["HAPPY", "SAD", "ANGER", "FEAR", "SURPRISE", "DISGUST", "WIKI", "CONV"]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pf = pq.ParquetFile(PARQUET)
    meta = pf.read(columns=["filename", "text", "language", "gender", "style", "duration"])
    rows = meta.num_rows
    print("rows", rows, "styles", dict(Counter(meta.column("style").to_pylist())), flush=True)

    # Pick the shortest 3.0-10.5 s clip per target style.
    selected: dict[str, dict] = {}
    for i in range(rows):
        style = meta.column("style")[i].as_py()
        if style not in TARGET_STYLES or style in selected:
            continue
        duration = float(meta.column("duration")[i].as_py())
        if 3.0 <= duration <= 10.5:
            selected[style] = {
                "row": i,
                "filename": meta.column("filename")[i].as_py(),
                "text": meta.column("text")[i].as_py(),
                "language": meta.column("language")[i].as_py(),
                "gender": meta.column("gender")[i].as_py(),
                "style": style,
                "duration": duration,
            }
    for style in TARGET_STYLES:
        if style not in selected:
            print(f"WARN no short candidate for {style}")
    print("selected:", {k: (v["filename"], round(v["duration"], 2)) for k, v in selected.items()}, flush=True)

    # Map global row index -> (row_group, local offset).
    row_groups = []
    offset = 0
    for rg in range(pf.num_row_groups):
        n = pf.metadata.row_group(rg).num_rows
        row_groups.append((rg, offset, offset + n))
        offset += n

    def locate(global_idx: int) -> tuple[int, int]:
        for rg, start, end in row_groups:
            if start <= global_idx < end:
                return rg, global_idx - start
        raise IndexError(global_idx)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for style, info in selected.items():
        rg, local = locate(info["row"])
        table = pf.read_row_group(rg, columns=["audio"])
        audio = table.column("audio")[local].as_py()
        wav_bytes = audio.get("bytes") if isinstance(audio, dict) else None
        if not wav_bytes:
            raise RuntimeError(f"no inline audio bytes for {info['filename']}")
        safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", info["filename"])
        wav_path = OUT_DIR / f"ml_{style.lower()}_{safe_name}.wav"
        wav_path.write_bytes(wav_bytes)
        sf_info = sf.info(str(wav_path))
        entry = {
            **info,
            "parquet": str(PARQUET),
            "wav_path": str(wav_path),
            "sample_rate": sf_info.samplerate,
            "channels": sf_info.channels,
            "wav_duration": round(sf_info.duration, 3),
        }
        manifest.append(entry)
        print(f"{style}: {wav_path.name} sr={sf_info.samplerate} dur={sf_info.duration:.2f}s text={info['text'][:70]}", flush=True)

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("manifest:", manifest_path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
