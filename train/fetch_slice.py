#!/usr/bin/env python3
"""Fetch a bounded, filtered, 24 kHz mono slice for IndicF5 training/eval.

Modes:
  * rasa-rows / hf-rows : authenticated HuggingFace datasets-server `/rows` API.
    Downloads only the selected clip WAVs (no parquet shards).
  * parquet             : read a local parquet shard or download one shard from
    `--hf-repo` on demand, then extract only the filtered rows.

Writes:
  <out>/wavs/*.wav
  <out>/metadata.jsonl
  <out>/fetch_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

ROWS_URL = "https://datasets-server.huggingface.co/rows"
TARGET_SR = 24000
AUDIO_FIELDS = ("audio", "audio_filepath")
TEXT_FIELDS = ("text", "normalized", "verbatim", "transcript")


def require_token(cli_token_env: str) -> str:
    token = os.environ.get(cli_token_env) or os.environ.get("HF_TOKEN")
    if not token:
        try:
            from huggingface_hub import get_token

            token = get_token()
        except Exception:
            token = None
    if not token:
        raise SystemExit(
            f"ERROR: HF token missing. Set {cli_token_env} or HF_TOKEN. Gated datasets also need browser terms acceptance."
        )
    return token


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(val) or math.isinf(val):
        return None
    return val


def truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def get_first(row: dict[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in row and row[name] not in (None, ""):
            return row[name]
    return None


def extract_audio_source(row: dict[str, Any], mode: str) -> tuple[str, Any] | None:
    """Return ('url', url) for rows API or ('bytes', binary) for parquet rows."""
    # Some datasets-server audio features arrive as a list of {src: ...}.
    for field in AUDIO_FIELDS:
        val = row.get(field)
        if val in (None, "", []):
            continue
        if mode == "rows":
            if isinstance(val, list) and val:
                first = val[0]
                if isinstance(first, dict) and first.get("src"):
                    return "url", first["src"]
                if isinstance(first, str):
                    return "url", first
            if isinstance(val, dict):
                if val.get("src"):
                    return "url", val["src"]
                if val.get("url"):
                    return "url", val["url"]
                if val.get("bytes") is not None:
                    return "bytes", val["bytes"]
            if isinstance(val, str) and val.startswith("http"):
                return "url", val
        else:
            if isinstance(val, dict):
                if val.get("bytes") is not None:
                    return "bytes", val["bytes"]
                if val.get("path") and os.path.exists(str(val["path"])):
                    with open(val["path"], "rb") as fh:
                        return "bytes", fh.read()
            if isinstance(val, (bytes, bytearray)):
                return "bytes", bytes(val)
    return None


def load_exclude_hashes(path: str | None) -> set[str]:
    if not path:
        return set()
    p = Path(path)
    hashes: set[str] = set()
    if p.suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("text_sha256"):
                hashes.add(row["text_sha256"])
            elif row.get("text"):
                hashes.add(text_hash(row["text"]))
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            for item in data:
                if isinstance(item, str):
                    hashes.add(item)
        elif isinstance(data, dict):
            hashes.update(data.get("text_sha256", []))
    return hashes


def load_exclude_speakers(path: str | None) -> set[str]:
    if not path:
        return set()
    p = Path(path)
    speakers: set[str] = set()
    if p.suffix == ".jsonl":
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                if row.get("speaker_id"):
                    speakers.add(str(row["speaker_id"]))
    else:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            speakers.update(str(x) for x in data)
        elif isinstance(data, dict):
            speakers.update(str(x) for x in data.get("speaker_ids", []))
    return speakers


def normalize_row(
    row: dict[str, Any],
    *,
    mode: str,
    kind: str,
    dataset: str,
    config: str,
    split: str,
    shard: str,
    row_index: int,
) -> dict[str, Any] | None:
    text = norm_text(str(get_first(row, TEXT_FIELDS) or ""))
    if not text:
        return None
    duration = as_float(row.get("duration"))
    style = row.get("style") or row.get("scenario") or row.get("task_name")
    speaker = row.get("speaker_id") or row.get("speakerID") or row.get("speaker") or ""
    gender = str(row.get("gender") or "")
    if not speaker and kind == "rasa":
        # Rasa has one voice per language/gender; this proxy is not a true speaker id.
        speaker = f"rasa_{gender.lower() or 'unknown'}"
    district = row.get("district") or ""
    state = row.get("state") or ""
    meta = {
        "dataset": dataset,
        "config": config,
        "split": split,
        "shard": shard,
        "row_index": row_index,
        "text": text,
        "text_sha256": text_hash(text),
        "duration_meta": duration,
        "language": row.get("language") or row.get("lang") or config,
        "speaker_id": str(speaker) if speaker not in (None, "") else "",
        "style": str(style) if style not in (None, "") else "",
        "gender": gender,
        "speaker_id_proxy": kind == "rasa" and not (row.get("speaker_id") or row.get("speakerID") or row.get("speaker")),
        "district": str(district),
        "state": str(state),
        "scenario": str(row.get("scenario") or ""),
        "snr": as_float(row.get("snr")),
        "cer": as_float(row.get("cer")),
        "speaking_rate": as_float(row.get("speaking_rate")),
        "is_transcription_available": row.get("isTranscriptionAvailable"),
    }
    audio = extract_audio_source(row, mode)
    if audio is None:
        return None
    meta["_audio_mode"], meta["_audio_payload"] = audio
    return meta


def pass_filters(meta: dict[str, Any], args: argparse.Namespace, exclude_hashes: set[str], exclude_speakers: set[str]) -> tuple[bool, str]:
    text = meta["text"]
    if len(text) < args.min_chars:
        return False, "text_too_short"
    if meta["text_sha256"] in exclude_hashes:
        return False, "excluded_text"
    if meta["speaker_id"] and meta["speaker_id"] in exclude_speakers:
        return False, "excluded_speaker"
    duration = meta["duration_meta"]
    if duration is not None and not (args.min_duration - 0.05 <= duration <= args.max_duration + 0.05):
        return False, "duration_meta"
    if args.styles:
        allowed = {s.strip().upper() for s in args.styles.split(",") if s.strip()}
        if meta["style"].upper() not in allowed:
            return False, "style"
    if args.kind == "vaani" and not truthy(meta["is_transcription_available"]):
        return False, "not_transcribed"
    if args.require_nonempty_any:
        fields = [f.strip() for f in args.require_nonempty_any.split(",") if f.strip()]
        if not any(str(meta.get(f) or "").strip() for f in fields):
            return False, "missing_required_metadata"
    if args.min_snr is not None and meta["snr"] is not None and meta["snr"] < args.min_snr:
        return False, "snr"
    if args.max_cer is not None and meta["cer"] is not None and meta["cer"] > args.max_cer:
        return False, "cer"
    return True, ""


def iter_rows_api(args: argparse.Namespace, token: str, header: dict[str, str]) -> Iterable[tuple[dict[str, Any], str, int]]:
    dataset = args.dataset
    for page in range(args.scan_pages):
        offset = page * args.page_size
        params = {
            "dataset": dataset,
            "config": args.config,
            "split": args.split,
            "offset": offset,
            "length": args.page_size,
        }
        resp = requests.get(ROWS_URL, params=params, headers=header, timeout=60)
        if resp.status_code == 404:
            raise RuntimeError(
                f"datasets-server rows HTTP 404 for {dataset} {args.config}/{args.split}: "
                "gated dataset terms not accepted for this token, or dataset-server index not ready. "
                f"Response: {resp.text[:200]}"
            )
        if resp.status_code != 200:
            raise RuntimeError(f"datasets-server rows HTTP {resp.status_code}: {resp.text[:200]}")
        payload = resp.json()
        rows = payload.get("rows", [])
        if not rows:
            break
        for entry in rows:
            yield entry["row"], "rows-api", int(entry.get("row_idx", offset))
        if len(rows) < args.page_size:
            break
        time.sleep(args.page_delay_s)


def iter_parquet(args: argparse.Namespace, token: str) -> Iterable[tuple[dict[str, Any], str, int]]:
    import pyarrow.parquet as pq

    parquet_path = Path(args.parquet)
    if not parquet_path.exists():
        if not args.hf_repo:
            raise RuntimeError(f"Parquet not found: {parquet_path}. Pass --hf-repo and a repo-relative --parquet path.")
        os.environ.setdefault("HF_TOKEN", token)
        from huggingface_hub import hf_hub_download

        print(f"Downloading one bounded shard {args.hf_repo}/{args.parquet} ...", flush=True)
        downloaded = hf_hub_download(
            repo_id=args.hf_repo,
            repo_type="dataset",
            filename=args.parquet,
            token=token,
        )
        parquet_path = Path(downloaded)
        print(f"  cached at {parquet_path}", flush=True)

    pf = pq.ParquetFile(parquet_path)
    scanned = 0
    shard_name = parquet_path.name
    for batch in pf.iter_batches(batch_size=64):
        rows = batch.to_pylist()
        for row in rows:
            if args.max_scan_rows and scanned >= args.max_scan_rows:
                return
            yield row, shard_name, scanned
            scanned += 1
        if args.max_scan_rows and scanned >= args.max_scan_rows:
            return


def select_candidates(candidates: list[dict[str, Any]], kind: str, max_clips: int, max_per_speaker: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    if kind == "rasa":
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for cand in candidates:
            groups[cand["style"].upper() or "UNKNOWN"].append(cand)
        for style in groups:
            rng.shuffle(groups[style])
            # Interleave genders so each style stays balanced.
            by_gender: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for item in groups[style]:
                by_gender[item["gender"].lower() or "unknown"].append(item)
            ordered: list[dict[str, Any]] = []
            keys = sorted(by_gender)
            while any(by_gender[k] for k in keys):
                for key in keys:
                    if by_gender[key]:
                        ordered.append(by_gender[key].pop())
            groups[style] = ordered
        style_names = sorted(groups)
        selected: list[dict[str, Any]] = []
        while len(selected) < max_clips and any(groups[s] for s in style_names):
            for style in style_names:
                if groups[style] and len(selected) < max_clips:
                    selected.append(groups[style].pop())
        return selected

    shuffled = list(candidates)
    rng.shuffle(shuffled)
    if kind in {"indicvoices_r", "indicvoices", "vaani"}:
        # Prefer unseen speakers first, then allow up to max_per_speaker clips.
        per_speaker: Counter[str] = Counter()
        selected = []
        used_speakers: set[str] = set()
        remaining = []
        for cand in shuffled:
            spk = cand["speaker_id"] or f"__nospeaker_{cand['row_index']}"
            cand["_speaker_key"] = spk
            if spk not in used_speakers:
                used_speakers.add(spk)
                per_speaker[spk] += 1
                selected.append(cand)
                if len(selected) >= max_clips:
                    return selected
            else:
                remaining.append(cand)
        cap = max_per_speaker if max_per_speaker > 0 else 10**9
        for cand in remaining:
            spk = cand["_speaker_key"]
            if per_speaker[spk] < cap:
                per_speaker[spk] += 1
                selected.append(cand)
                if len(selected) >= max_clips:
                    return selected
        return selected
    return shuffled[:max_clips]


def decode_audio(meta: dict[str, Any], token: str, timeout: int) -> tuple[np.ndarray, int] | None:
    mode = meta["_audio_mode"]
    payload = meta["_audio_payload"]
    if mode == "url":
        headers = {}
        # Signed datasets-server URLs do not need auth; HF resolve URLs might.
        if "huggingface.co" in payload and "datasets-server.huggingface.co/cached-assets" not in payload:
            headers["Authorization"] = f"Bearer {token}"
        resp = requests.get(payload, headers=headers, timeout=timeout)
        if resp.status_code != 200:
            raise RuntimeError(f"audio download HTTP {resp.status_code}: {resp.text[:120]}")
        data = resp.content
    else:
        data = payload
    try:
        with sf.SoundFile(io.BytesIO(data)) as handle:
            sr = handle.samplerate
            audio = handle.read(dtype="float32", always_2d=True)
    except Exception as exc:
        raise RuntimeError(f"audio decode failed: {exc}") from exc
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    if mono.size == 0 or peak < 1e-4 or rms < 1e-4:
        raise RuntimeError("decoded audio is empty or silent")
    return mono, TARGET_SR


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["rasa-rows", "hf-rows", "parquet"], default="rasa-rows")
    parser.add_argument("--out", required=True)
    parser.add_argument("--kind", choices=["rasa", "indicvoices_r", "indicvoices", "vaani"], default="rasa")
    parser.add_argument("--dataset", default="ai4bharat/Rasa")
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--hf-repo", default=None, help="HF dataset repo for on-demand parquet shard download")
    parser.add_argument("--parquet", default=None, help="Local parquet path or repo-relative path with --hf-repo")
    parser.add_argument("--language", default=None)
    parser.add_argument("--max-clips", type=int, default=12)
    parser.add_argument("--scan-pages", type=int, default=4)
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--page-delay-s", type=float, default=0.3)
    parser.add_argument("--max-scan-rows", type=int, default=5000)
    parser.add_argument("--min-duration", type=float, default=2.0)
    parser.add_argument("--max-duration", type=float, default=8.0)
    parser.add_argument("--min-chars", type=int, default=5)
    parser.add_argument("--styles", default=None)
    parser.add_argument("--min-snr", type=float, default=None)
    parser.add_argument("--max-cer", type=float, default=None)
    parser.add_argument("--require-nonempty-any", default=None)
    parser.add_argument("--max-per-speaker", type=int, default=4)
    parser.add_argument("--min-distinct-speakers", type=int, default=0, help="Fail if fewer distinct speaker_id values are saved")
    parser.add_argument("--exclude-text-hashes", default=None)
    parser.add_argument("--exclude-speakers", default=None)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument("--token-env", default="HF_TOKEN")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--require-full", action="store_true")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if args.source == "parquet" and not args.parquet:
        raise SystemExit("ERROR: --parquet required for --source parquet")
    if args.source in {"rasa-rows", "hf-rows"} and args.kind == "rasa":
        args.source = "rasa-rows"

    out_dir = Path(args.out)
    wav_dir = out_dir / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("metadata.jsonl", "fetch_report.json"):
        p = out_dir / stale
        if p.exists():
            p.unlink()

    token = require_token(args.token_env) if args.source in {"rasa-rows", "hf-rows"} or (args.source == "parquet" and not Path(args.parquet).exists()) else os.environ.get(args.token_env) or os.environ.get("HF_TOKEN") or ""
    exclude_hashes = load_exclude_hashes(args.exclude_text_hashes)
    exclude_speakers = load_exclude_speakers(args.exclude_speakers)
    header = {"Authorization": f"Bearer {token}"}

    iterator = (
        iter_rows_api(args, token, header)
        if args.source in {"rasa-rows", "hf-rows"}
        else iter_parquet(args, token)
    )

    candidates: list[dict[str, Any]] = []
    scan_counts: Counter[str] = Counter()
    scanned = 0
    for row, shard, row_index in iterator:
        scanned += 1
        if scanned > args.max_scan_rows:
            break
        meta = normalize_row(
            row,
            mode="rows" if args.source in {"rasa-rows", "hf-rows"} else "parquet",
            kind=args.kind,
            dataset=args.dataset if args.source != "parquet" else (args.hf_repo or args.dataset),
            config=args.config,
            split=args.split,
            shard=shard,
            row_index=row_index,
        )
        if meta is None:
            scan_counts["missing_text_or_audio"] += 1
            continue
        ok, reason = pass_filters(meta, args, exclude_hashes, exclude_speakers)
        if not ok:
            scan_counts[reason] += 1
            continue
        candidates.append(meta)

    selected = select_candidates(candidates, args.kind, args.max_clips, args.max_per_speaker, args.seed)
    saved: list[dict[str, Any]] = []
    failures: Counter[str] = Counter()
    lang_short = (args.language or args.config).lower().replace(" ", "_")
    for meta in selected:
        if len(saved) >= args.max_clips:
            break
        try:
            decoded = decode_audio(meta, token, args.timeout)
            if decoded is None:
                failures["decode_none"] += 1
                continue
            mono, sr = decoded
            duration = round(len(mono) / sr, 3)
            if not (args.min_duration <= duration <= args.max_duration):
                failures["duration_actual"] += 1
                continue
            file_name = f"{lang_short}_{args.split}_{meta['row_index']}_{meta['text_sha256'][:8]}.wav"
            wav_path = wav_dir / file_name
            # PCM16 keeps the slice compact; downmix/resample already applied.
            sf.write(str(wav_path), mono, sr, subtype="PCM_16")
            record = {k: v for k, v in meta.items() if not k.startswith("_")}
            record.pop("duration_meta", None)
            record.update(
                {
                    "sample_id": wav_path.stem,
                    "wav_path": str(wav_path.resolve()),
                    "wav_rel": f"wavs/{file_name}",
                    "duration": duration,
                    "sample_rate": sr,
                    "source_dataset": meta["dataset"],
                    "source_config": meta["config"],
                    "source_split": meta["split"],
                    "source_shard": meta["shard"],
                    "source_row_index": meta["row_index"],
                }
            )
            saved.append(record)
            print(f"  saved {len(saved):03d}/{args.max_clips}: {file_name} dur={duration:.2f}s style={record['style'] or '-'} spk={record['speaker_id'] or '-'}", flush=True)
        except Exception as exc:  # keep going but report every failure
            failures[type(exc).__name__] += 1
            print(f"  WARN row {meta['row_index']}: {exc}", flush=True)

    with (out_dir / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for record in saved:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")

    durations = [r["duration"] for r in saved]
    unique_speakers = {r["speaker_id"] for r in saved if r["speaker_id"]}
    report = {
        "args": vars(args),
        "scanned_rows": scanned,
        "filtered_out": dict(scan_counts),
        "candidates": len(candidates),
        "requested_clips": args.max_clips,
        "saved_clips": len(saved),
        "shortfall": max(0, args.max_clips - len(saved)),
        "total_seconds": round(sum(durations), 2),
        "total_hours": round(sum(durations) / 3600, 4),
        "duration_s": {
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
            "mean": round(sum(durations) / len(durations), 3) if durations else None,
        },
        "unique_speakers": len(unique_speakers),
        "min_distinct_speakers_required": args.min_distinct_speakers,
        "meets_min_distinct_speakers": len(unique_speakers) >= args.min_distinct_speakers,
        "styles": dict(Counter(r["style"] for r in saved if r["style"])),
        "genders": dict(Counter(r["gender"] for r in saved if r["gender"])),
        "districts": len({r["district"] for r in saved if r["district"]}),
        "states": len({r["state"] for r in saved if r["state"]}),
        "decode_failures": dict(failures),
        "target_sample_rate": TARGET_SR,
        "target_channels": 1,
    }
    (out_dir / "fetch_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Done: saved {len(saved)}/{args.max_clips} clips ({report['total_seconds']}s, "
        f"{report['unique_speakers']} speakers) -> {out_dir}",
        flush=True,
    )
    if len(saved) == 0:
        raise SystemExit("ERROR: no clips saved")
    if args.require_full and len(saved) < args.max_clips:
        raise SystemExit(f"ERROR: saved {len(saved)} < requested {args.max_clips}")
    if len(unique_speakers) < args.min_distinct_speakers:
        raise SystemExit(
            f"ERROR: saved {len(unique_speakers)} distinct speakers < required {args.min_distinct_speakers}; "
            "scan more rows or raise --max-clips"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
