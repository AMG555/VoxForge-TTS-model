#!/usr/bin/env python3
"""Directional ASR intelligibility check for Indic-Mio's 22-language + English spot-check.

Uses faster-whisper `medium` (CUDA int8) for Whisper-supported languages and marks
unsupported low-resource languages explicitly instead of faking scores.
For Malayalam (`ml`), Vegam ASR remains authoritative (see grade_shootout.py).
"""
from __future__ import annotations

import argparse
import difflib
import json
import math
import pathlib
import unicodedata

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

# Languages supported by Whisper `medium` tokenizer.
WHISPER_LANG_MAP = {
    "as": "as",
    "bn": "bn",
    "en": "en",
    "gu": "gu",
    "hi": "hi",
    "kn": "kn",
    "ml": "ml",
    "mr": "mr",
    "ne": "ne",
    "pa": "pa",
    "sa": "sa",
    "sd": "sd",
    "ta": "ta",
    "te": "te",
    "ur": "ur",
}


def load_mono_16k(path: pathlib.Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        g = math.gcd(int(sr), 16000)
        mono = resample_poly(mono, 16000 // g, int(sr) // g).astype("float32")
    return mono.astype("float32")


def norm_text(text: str | None) -> str:
    text = unicodedata.normalize("NFC", text or "")
    drop = set(" \t\r\n.,!?;:|।॥،؟\"'“”‘’()-–—[]{}")
    return "".join(ch for ch in text if ch not in drop and ch not in "\u200c\u200d\ufeff")


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spot-dir", required=True, help="Directory holding spot22_summary.json and outputs/spot22/")
    ap.add_argument("--model-size", default="medium")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    spot_dir = pathlib.Path(args.spot_dir)
    summary_path = spot_dir / "spot22_summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"ERROR: missing {summary_path}")
    spot = json.loads(summary_path.read_text(encoding="utf-8"))

    from faster_whisper import WhisperModel

    asr = WhisperModel(args.model_size, device="cuda", compute_type="int8")
    graded = []
    for row in spot["rows"]:
        code = row["code"]
        wpath = spot_dir / "outputs" / "spot22" / f"{code}.wav"
        rec = {
            "code": code,
            "language": row["language"],
            "expected": row["text"],
            "ok": bool(row.get("ok")),
            "duration_s": row.get("duration_s"),
            "rtf": row.get("rtf"),
            "whisper_supported": code in WHISPER_LANG_MAP,
        }
        if not row.get("ok") or not wpath.is_file():
            rec["status"] = "synth_missing"
            graded.append(rec)
            continue
        if code not in WHISPER_LANG_MAP:
            rec["status"] = "unsupported_by_whisper"
            rec["hypothesis"] = None
            rec["cer"] = None
            rec["char_sim"] = None
            graded.append(rec)
            continue
        y16 = load_mono_16k(wpath)
        segs, _info = asr.transcribe(y16, language=WHISPER_LANG_MAP[code], beam_size=5, vad_filter=False)
        hyp = "".join(s.text for s in segs).strip()
        en = norm_text(row["text"])
        hn = norm_text(hyp)
        rec.update({
            "status": "graded",
            "hypothesis": hyp,
            "cer": round(levenshtein(en, hn) / max(1, len(en)), 4),
            "char_sim": round(difflib.SequenceMatcher(None, en, hn).ratio(), 4),
        })
        graded.append(rec)
        print(f"  [{code}] {row['language']:10s} CER={rec['cer']:.3f} sim={rec['char_sim']:.3f} hyp={hyp[:60]}", flush=True)

    out_path = pathlib.Path(args.out) if args.out else spot_dir / "spot22_asr.json"
    out_path.write_text(json.dumps({"model": f"faster-whisper-{args.model_size}-cuda-int8", "rows": graded}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
