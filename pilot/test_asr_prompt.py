#!/usr/bin/env python3
"""Debug ASR script mismatch: compare forced/auto/prompted transcriptions."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import soundfile as sf
from scipy.signal import resample_poly

BASE = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model")
WAV = BASE / "pilot" / "out" / "cov_assamese.wav"

PROMPTS = {
    "native_script": "অসমীয়া ভাষাত লিখা।",
    "as_short": "মই অসমীয়া ভাষাত কথা পাতোঁ।",
}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from faster_whisper import WhisperModel

    data, sr = sf.read(str(WAV), dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != 16000:
        import math

        g = math.gcd(int(sr), 16000)
        data = resample_poly(data, 16000 // g, sr // g).astype("float32")
    model = WhisperModel("small", device="cpu", compute_type="int8")
    for name, prompt in {"none": None, **PROMPTS}.items():
        kwargs = {"beam_size": 5, "vad_filter": False, "language": "as"}
        if prompt:
            kwargs["initial_prompt"] = prompt
        segs, info = model.transcribe(data, **kwargs)
        text = "".join(s.text for s in segs).strip()
        print(name, "->", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
