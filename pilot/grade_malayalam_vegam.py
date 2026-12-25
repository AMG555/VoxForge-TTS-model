#!/usr/bin/env python3
"""Regrade Malayalam pilot outputs with VoxForge's fine-tuned Malayalam ASR.

Whisper small frequently writes Malayalam in Devanagari or hallucinates on
short clips. VoxForge's own Malayalam path uses
smcproject/vegam-whisper-medium-ml-int8; this script applies that model to the
four Malayalam pilot outputs and records it alongside the Whisper small runs.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

BASE = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model")
PILOT = BASE / "pilot"
OUT = PILOT / "out"
REPORT = OUT / "grade_report.json"
VEGAM_DIR = BASE / "models" / "vegam-whisper-medium-ml-int8"

sys.path.insert(0, str(PILOT))
from grade_pilot import load_mono, score_transcript  # noqa: E402

ML_IDS = {"cov_malayalam", "style_ml_happy", "style_ml_anger", "style_ml_sad"}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if not (VEGAM_DIR / "model.bin").is_file():
        print(f"missing {VEGAM_DIR / 'model.bin'}", file=sys.stderr)
        return 2
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(str(VEGAM_DIR), device="cpu", compute_type="int8", cpu_threads=6)
    print(f"loaded vegam Malayalam ASR in {time.perf_counter() - t0:.1f}s", flush=True)
    results = json.loads(REPORT.read_text(encoding="utf-8"))
    updated = 0
    for entry in results:
        if entry["id"] not in ML_IDS:
            continue
        y, _ = load_mono(entry["out_wav"], 16000)
        t1 = time.perf_counter()
        segs, info = model.transcribe(y, language="ml", beam_size=5, vad_filter=False)
        transcript = "".join(seg.text for seg in segs).strip()
        scored = score_transcript(entry["expected_text"], transcript, "ml")
        vegam = {
            "model": "smcproject/vegam-whisper-medium-ml-int8",
            "forced_language": "ml",
            "detected_language": info.language,
            "language_probability": round(float(info.language_probability), 3),
            "transcript": transcript,
            "elapsed_seconds": round(time.perf_counter() - t1, 1),
            **scored,
        }
        # Preserve the Whisper-small comparison before replacing the headline.
        entry.setdefault("asr_small_forced", entry.get("asr_for_lang"))
        entry.setdefault("asr_small_auto", entry.get("asr_auto"))
        entry["asr_vegam"] = vegam
        entry["asr_best"] = {
            "source": "vegam",
            "headline_score": vegam["headline_score"],
            "headline_cer": vegam["headline_cer"],
            "headline_kind": vegam["headline_kind"],
            "transcript": transcript,
            "language": "ml",
            "language_probability": vegam["language_probability"],
        }
        updated += 1
        print(
            f"{entry['id']}: score={vegam['headline_score']} ({vegam['headline_kind']}) "
            f"cer={vegam['headline_cer']} lang_p={vegam['language_probability']} "
            f"transcript={transcript}",
            flush=True,
        )
    REPORT.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"updated {updated} Malayalam entries in {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
