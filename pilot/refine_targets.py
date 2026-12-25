#!/usr/bin/env python3
"""Re-select held-out Rasa target sentences (28-55 chars) for native refs manifest."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from huggingface_hub import get_token

from fetch_rasa_native_refs import PREFERRED_STYLES, fetch_rows

MANIFEST = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model\pilot\refs\native\manifest.json")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    token = get_token()
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    style_rank = {s: i for i, s in enumerate(PREFERRED_STYLES)}
    for entry in manifest:
        language = entry["language"]
        rows = fetch_rows(language, token, pages=3)
        ref_text = entry["ref_text"].strip()
        ref_style = entry.get("ref_style")
        ref_name = entry.get("ref_filename")
        candidates: list[tuple] = []
        for row in rows:
            style = row.get("style") or ""
            if style not in PREFERRED_STYLES:
                continue
            text = (row.get("text") or "").strip()
            if not (28 <= len(text) <= 55):
                continue
            if text == ref_text or row.get("filename") == ref_name:
                continue
            score = (
                0 if style == ref_style else 1 + style_rank.get(style, 99),
                abs(len(text) - 42),
            )
            candidates.append((score, row.get("filename"), style, row.get("duration"), text))
        candidates.sort(key=lambda item: item[0])
        if not candidates:
            print(f"WARN no refined target for {language}; keeping old")
            continue
        _score, fname, style, duration, text = candidates[0]
        old = entry["target_text"]
        entry["target_text"] = text
        entry["target_filename"] = fname
        entry["target_style"] = style
        entry["target_duration"] = duration
        print(f"{language}: {style} {fname} dur={duration} chars={len(text)} text={text[:36]}", flush=True)
        if old == text:
            print("  (unchanged)")
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("manifest updated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
