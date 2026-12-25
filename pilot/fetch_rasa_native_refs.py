#!/usr/bin/env python3
"""Fetch short Rasa reference clips + held-out target texts for IndicF5 languages.

Uses the authenticated HuggingFace datasets-server rows API, so only a handful
of short WAV clips are downloaded instead of multi-hundred-MB parquet shards.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import requests
import soundfile as sf
from huggingface_hub import get_token

OUT_DIR = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model\pilot\refs\native")
ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET = "ai4bharat/Rasa"

# IndicF5 supported languages -> Rasa config names.
LANGUAGES = [
    "Assamese",
    "Bengali",
    "Gujarati",
    "Hindi",
    "Kannada",
    "Malayalam",
    "Marathi",
    "Odia",
    "Punjabi",
    "Tamil",
    "Telugu",
]

PREFERRED_STYLES = ["HAPPY", "CONV", "WIKI", "NEWS", "BOOK", "SURPRISE", "ANGER", "SAD"]


def fetch_rows(config: str, token: str, pages: int = 6) -> list[dict]:
    rows: list[dict] = []
    for page in range(pages):
        params = {
            "dataset": DATASET,
            "config": config,
            "split": "test",
            "offset": page * 100,
            "length": 100,
        }
        resp = requests.get(
            ROWS_URL,
            params=params,
            headers={"Authorization": f"Bearer {token}"},
            timeout=60,
        )
        if resp.status_code != 200:
            print(f"WARN {config} page {page} status {resp.status_code}: {resp.text[:160]}", flush=True)
            break
        data = resp.json()
        batch = [entry["row"] for entry in data.get("rows", [])]
        rows.extend(batch)
        if len(batch) < 100:
            break
    return rows


def pick_candidates(rows: list[dict]) -> tuple[dict, str] | None:
    def dur(row: dict) -> float:
        try:
            return float(row.get("duration") or 0)
        except (TypeError, ValueError):
            return 0.0

    refs = []
    for row in rows:
        d = dur(row)
        style = row.get("style") or ""
        text = (row.get("text") or "").strip()
        if 3.2 <= d <= 6.5 and style in PREFERRED_STYLES and 35 <= len(text) <= 140:
            refs.append(row)
    if not refs:
        return None
    style_rank = {s: i for i, s in enumerate(PREFERRED_STYLES)}
    refs.sort(key=lambda r: (0 if r["style"] == "HAPPY" else 1, style_rank.get(r["style"], 99), dur(r)))
    ref = refs[0]

    targets: list[tuple[int, str]] = []
    ref_style = ref.get("style")
    seen = {(ref.get("filename"), ref.get("text"))}
    for row in rows:
        style = row.get("style") or ""
        if style not in PREFERRED_STYLES:
            continue
        text = (row.get("text") or "").strip()
        if (row.get("filename"), text) in seen:
            continue
        if not (22 <= len(text) <= 75):
            continue
        if text == (ref.get("text") or "").strip():
            continue
        score = 0 if style == ref_style else 1 + style_rank.get(style, 99)
        targets.append((score, text))
    if not targets:
        return None
    targets.sort(key=lambda item: (item[0], len(item[1])))
    return ref, targets[0][1]


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    token = get_token()
    if not token:
        print("missing HF token; run hf auth login", file=sys.stderr)
        return 2
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest: list[dict] = []
    for language in LANGUAGES:
        rows = fetch_rows(language, token)
        print(f"{language}: scanned {len(rows)} rows", flush=True)
        picked = pick_candidates(rows)
        if not picked:
            print(f"WARN no candidate for {language}", flush=True)
            continue
        ref, target_text = picked
        audio_field = ref.get("audio") or []
        src = None
        if isinstance(audio_field, list) and audio_field:
            src = audio_field[0].get("src")
        elif isinstance(audio_field, dict):
            src = audio_field.get("src")
        if not src:
            print(f"WARN no audio src for {language}", flush=True)
            continue
        wav_path = OUT_DIR / f"{language.lower()}_ref.wav"
        try:
            resp = requests.get(src, timeout=120)
            resp.raise_for_status()
            wav_path.write_bytes(resp.content)
            info = sf.info(str(wav_path))
        except Exception as exc:
            print(f"ERROR {language} audio fetch failed: {exc}", flush=True)
            continue
        entry = {
            "language": language,
            "ref_wav": str(wav_path),
            "ref_filename": ref.get("filename"),
            "ref_text": (ref.get("text") or "").strip(),
            "ref_style": ref.get("style"),
            "ref_gender": ref.get("gender"),
            "ref_duration": round(float(info.duration), 3),
            "ref_sample_rate": int(info.samplerate),
            "target_text": target_text,
            "target_source": "held_out_rasa_row",
        }
        manifest.append(entry)
        print(
            f"{language}: ref={entry['ref_filename']} style={entry['ref_style']} "
            f"dur={entry['ref_duration']}s target_chars={len(target_text)}",
            flush=True,
        )
        for row in rows:
            if (row.get("text") or "").strip() == target_text:
                entry["target_filename"] = row.get("filename")
                entry["target_style"] = row.get("style")
                entry["target_duration"] = row.get("duration")
                break
        time.sleep(0.1)
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {manifest_path} entries={len(manifest)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
