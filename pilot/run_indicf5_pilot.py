#!/usr/bin/env python3
"""Smoke-test VoxForge neural sidecar IndicF5 with reference-conditioned cloning.

Saves generated WAV, response metadata, acoustic stats, and optional ASR
round-trip transcript. No external API calls except the local sidecar; ASR runs
locally through faster-whisper if available.
"""

from __future__ import annotations

import argparse
import base64
import difflib
import json
import math
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def acoustic_stats(wav_path: Path) -> dict[str, Any]:
    import numpy as np
    import soundfile as sf

    data, sr = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    duration = len(mono) / float(sr) if sr else 0.0
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0

    # 20 ms frame energy to estimate silence fraction.
    frame = max(1, int(sr * 0.02))
    usable = (len(mono) // frame) * frame
    if usable:
        frames = mono[:usable].reshape(-1, frame)
        frame_rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
        active = frame_rms > max(1e-4, rms * 0.1)
        speech_ratio = float(np.mean(active))
    else:
        speech_ratio = 0.0

    return {
        "sample_rate": int(sr),
        "channels": int(data.shape[1]),
        "duration_seconds": round(duration, 3),
        "peak": round(peak, 5),
        "peak_dbfs": round(20 * math.log10(max(peak, 1e-9)), 2),
        "rms": round(rms, 5),
        "rms_dbfs": round(20 * math.log10(max(rms, 1e-9)), 2),
        "speech_frame_ratio": round(speech_ratio, 3),
        "clipped_samples": int(np.sum(np.abs(mono) >= 0.999)),
    }


def transcribe_and_score(wav_path: Path, expected_text: str, model_name: str) -> dict[str, Any] | None:
    try:
        from faster_whisper import WhisperModel
    except Exception as exc:  # pragma: no cover - optional check
        return {"error": f"faster-whisper unavailable: {exc}"}
    try:
        model = WhisperModel(model_name, device="cpu", compute_type="int8")
        segments, info = model.transcribe(str(wav_path), beam_size=5, vad_filter=True)
        transcript = "".join(seg.text for seg in segments).strip()
        norm = lambda s: " ".join(s.split()).strip()
        similarity = difflib.SequenceMatcher(None, norm(expected_text), norm(transcript)).ratio()
        return {
            "model": model_name,
            "detected_language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "transcript": transcript,
            "char_similarity_to_expected": round(float(similarity), 3),
        }
    except Exception as exc:
        return {"error": f"ASR failed: {exc}"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9000")
    parser.add_argument("--ref-audio", type=Path, required=True)
    parser.add_argument("--ref-transcript", required=True)
    parser.add_argument("--text", required=True)
    parser.add_argument("--language", default="hi")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--asr-model", default="")
    parser.add_argument("--result-json", type=Path, default=None)
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    ref_bytes = args.ref_audio.read_bytes()
    payload = {
        "text": args.text,
        "language": args.language,
        "reference_audio": base64.b64encode(ref_bytes).decode("ascii"),
        "reference_transcript": args.ref_transcript,
        "num_step": args.steps,
    }
    req = urllib.request.Request(
        f"{args.url.rstrip('/')}/synthesize",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            status = resp.status
            headers = {k: v for k, v in resp.headers.items() if k.lower().startswith("x-") or k.lower() == "content-type"}
            body = resp.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {detail}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        return 3
    elapsed = time.perf_counter() - started

    if "audio" not in headers.get("Content-Type", ""):
        print(f"Unexpected non-audio response: {body[:1000]!r}", file=sys.stderr)
        return 4

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(body)

    result: dict[str, Any] = {
        "status": status,
        "elapsed_seconds": round(elapsed, 2),
        "output": str(args.out),
        "output_bytes": len(body),
        "headers": headers,
        "reference_audio": str(args.ref_audio),
        "language": args.language,
        "text": args.text,
        "acoustic": acoustic_stats(args.out),
    }
    if args.asr_model:
        result["asr"] = transcribe_and_score(args.out, args.text, args.asr_model)

    serialized = json.dumps(result, ensure_ascii=False, indent=2)
    print(serialized)
    if args.result_json:
        args.result_json.parent.mkdir(parents=True, exist_ok=True)
        args.result_json.write_text(serialized + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
