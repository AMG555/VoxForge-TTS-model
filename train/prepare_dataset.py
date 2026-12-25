#!/usr/bin/env python3
"""Build an F5-TTS / IndicF5 compatible dataset directory from a fetched slice.

Input: a slice directory containing `metadata.jsonl` with 24 kHz mono WAV paths.
Output:
  <out>/raw/            # datasets.save_to_disk, columns: audio_path, text, duration
  <out>/duration.json   # {"duration": [...]} required by CustomDatasetPath
  <out>/metadata.jsonl  # final validated rows (used by train/indicf5_finetune.py)
  <out>/stats.json

Also enforces held-out hygiene: rows whose transcript hash or (optionally)
speaker_id overlap an `--exclude-metadata` file are dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import soundfile as sf


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        raise FileNotFoundError(f"metadata not found: {path}")
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def resolve_wav(record: dict[str, Any], input_dir: Path) -> Path:
    wav = record.get("wav_path")
    if wav and Path(wav).exists():
        return Path(wav)
    rel = record.get("wav_rel")
    if rel and (input_dir / rel).exists():
        return input_dir / rel
    if wav and (input_dir / wav).exists():
        return input_dir / wav
    raise FileNotFoundError(f"wav missing for row {record.get('sample_id')}: {wav or rel}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Fetched slice directory containing metadata.jsonl")
    parser.add_argument("--out", required=True, help="Output F5 dataset directory")
    parser.add_argument("--exclude-metadata", default=None, help="Another metadata.jsonl for leak/overlap checks")
    parser.add_argument("--exclude-speaker-overlap", action="store_true", help="Also drop overlapping speaker_id values")
    parser.add_argument("--min-duration", type=float, default=1.0)
    parser.add_argument("--max-duration", type=float, default=12.0)
    parser.add_argument("--max-chars", type=int, default=1000)
    parser.add_argument("--no-dedup-text", action="store_true")
    parser.add_argument("--allow-non-24k", action="store_true")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    input_dir = Path(args.input).resolve()
    out_dir = Path(args.out).resolve()
    rows = load_jsonl(input_dir / "metadata.jsonl")

    exclude_hashes: set[str] = set()
    exclude_speakers: set[str] = set()
    if args.exclude_metadata:
        excluded = load_jsonl(Path(args.exclude_metadata))
        for row in excluded:
            if row.get("text_sha256"):
                exclude_hashes.add(row["text_sha256"])
            elif row.get("text"):
                exclude_hashes.add(hashlib.sha256(" ".join(row["text"].split()).encode("utf-8")).hexdigest())
            if row.get("speaker_id"):
                exclude_speakers.add(str(row["speaker_id"]))

    final: list[dict[str, Any]] = []
    reasons: Counter[str] = Counter()
    seen_hashes: set[str] = set()
    for record in rows:
        text = " ".join(str(record.get("text") or "").split())
        if not text:
            reasons["empty_text"] += 1
            continue
        if len(text) > args.max_chars:
            reasons["text_too_long"] += 1
            continue
        thash = record.get("text_sha256") or hashlib.sha256(text.encode("utf-8")).hexdigest()
        if thash in exclude_hashes:
            reasons["excluded_text_hash"] += 1
            continue
        speaker = str(record.get("speaker_id") or "")
        if args.exclude_speaker_overlap and speaker and speaker in exclude_speakers:
            reasons["excluded_speaker"] += 1
            continue
        if not args.no_dedup_text and thash in seen_hashes:
            reasons["duplicate_text"] += 1
            continue
        try:
            wav_path = resolve_wav(record, input_dir)
        except FileNotFoundError:
            reasons["missing_wav"] += 1
            continue
        try:
            info = sf.info(str(wav_path))
        except Exception as exc:
            reasons["unreadable_wav"] += 1
            print(f"WARN unreadable wav {wav_path}: {exc}", flush=True)
            continue
        if info.channels != 1 and not args.allow_non_24k:
            reasons["not_mono"] += 1
            continue
        if info.samplerate != 24000 and not args.allow_non_24k:
            reasons["not_24k"] += 1
            continue
        duration = round(info.frames / info.samplerate, 3)
        if not (args.min_duration <= duration <= args.max_duration):
            reasons["duration"] += 1
            continue
        seen_hashes.add(thash)
        row = dict(record)
        row.update(
            {
                "wav_path": str(wav_path),
                "wav_sha256": sha256_file(wav_path),
                "text": text,
                "text_sha256": thash,
                "duration": duration,
                "sample_rate": info.samplerate,
            }
        )
        final.append(row)

    if not final:
        raise SystemExit(f"ERROR: no usable rows after preparation (reasons={dict(reasons)})")

    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)

    from datasets import Dataset

    f5_rows = [
        {"audio_path": row["wav_path"], "text": row["text"], "duration": float(row["duration"])}
        for row in final
    ]
    Dataset.from_list(f5_rows).save_to_disk(str(raw_dir))
    durations = [float(row["duration"]) for row in final]
    (out_dir / "duration.json").write_text(json.dumps({"duration": durations}, ensure_ascii=False) + "\n", encoding="utf-8")
    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for row in final:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    text_lengths = [len(row["text"]) for row in final]
    stats = {
        "input_dir": str(input_dir),
        "out_dir": str(out_dir),
        "input_rows": len(rows),
        "rows": len(final),
        "dropped": dict(reasons),
        "exclusion_filter": {
            "exclude_metadata": args.exclude_metadata,
            "exclude_text_hashes": len(exclude_hashes),
            "exclude_speaker_overlap": args.exclude_speaker_overlap,
            "exclude_speakers": len(exclude_speakers),
        },
        "total_seconds": round(sum(durations), 2),
        "total_hours": round(sum(durations) / 3600, 4),
        "duration_s": {"min": min(durations), "max": max(durations), "mean": round(sum(durations) / len(durations), 3)},
        "unique_texts": len({row["text_sha256"] for row in final}),
        "unique_speakers": len({row["speaker_id"] for row in final if row.get("speaker_id")}),
        "unique_districts": len({row["district"] for row in final if row.get("district")}),
        "unique_states": len({row["state"] for row in final if row.get("state")}),
        "styles": dict(Counter(row.get("style") or "" for row in final if row.get("style"))),
        "genders": dict(Counter(row.get("gender") or "" for row in final if row.get("gender"))),
        "languages": dict(Counter(row.get("language") or "" for row in final if row.get("language"))),
        "text_chars": {"min": min(text_lengths), "max": max(text_lengths), "mean": round(sum(text_lengths) / len(text_lengths), 1)},
        "source_datasets": sorted({str(row.get("source_dataset") or "") for row in final if row.get("source_dataset")}),
        "source_shards": sorted({str(row.get("source_shard") or "") for row in final if row.get("source_shard")}),
        "sample_rate": 24000,
        "channels": 1,
        "f5_layout": {
            "raw_dir": str(raw_dir),
            "duration_json": str(out_dir / "duration.json"),
            "columns": ["audio_path", "text", "duration"],
        },
        "metadata_sha256": hashlib.sha256(
            "\n".join(json.dumps([row["wav_sha256"], row["text_sha256"], row["duration"]]) for row in final).encode("utf-8")
        ).hexdigest(),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Prepared {len(final)} rows ({stats['total_hours']} h, {stats['unique_speakers']} speakers, "
        f"styles={list(stats['styles'])}) -> {out_dir} (dropped={dict(reasons)})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
