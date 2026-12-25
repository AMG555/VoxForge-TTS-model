#!/usr/bin/env python3
"""Run the IndicF5 pilot batch through the local VoxForge sidecar.

Jobs:
  - 11-language coverage: one native Rasa reference clip per IndicF5 language,
    each synthesizing a held-out Rasa sentence in that language.
  - Malayalam style probe: HAPPY/ANGER/SAD Rasa references against the same
    held-out Malayalam target text (CONV coverage sample is the fourth style).
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(r"D:\PROJECTS\AI_BASED_PROJECTS\VoxForge-FineTuned-Model")
PILOT = BASE / "pilot"
OUT = PILOT / "out"
URL = "http://127.0.0.1:9011"
RUNNER = PILOT / "run_indicf5_pilot.py"

LANG_CODES = {
    "Assamese": "as",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Hindi": "hi",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Odia": "or",
    "Punjabi": "pa",
    "Tamil": "ta",
    "Telugu": "te",
}


def load_jobs() -> list[dict]:
    native = json.loads((PILOT / "refs" / "native" / "manifest.json").read_text(encoding="utf-8"))
    ml = next(e for e in native if e["language"] == "Malayalam")
    jobs: list[dict] = []
    for entry in native:
        lang = entry["language"]
        jobs.append(
            {
                "id": f"cov_{lang.lower()}",
                "kind": "coverage",
                "language": lang,
                "code": LANG_CODES[lang],
                "ref_audio": entry["ref_wav"],
                "ref_transcript": entry["ref_text"],
                "ref_style": entry["ref_style"],
                "text": entry["target_text"],
                "out_wav": str(OUT / f"cov_{lang.lower()}.wav"),
                "out_json": str(OUT / f"cov_{lang.lower()}.json"),
            }
        )
    ml_manifest = json.loads((PILOT / "refs" / "manifest.json").read_text(encoding="utf-8"))
    by_style = {e["style"]: e for e in ml_manifest}
    for style in ("HAPPY", "ANGER", "SAD"):
        entry = by_style[style]
        jobs.append(
            {
                "id": f"style_ml_{style.lower()}",
                "kind": "style",
                "language": "Malayalam",
                "code": "ml",
                "ref_audio": entry["wav_path"],
                "ref_transcript": entry["text"],
                "ref_style": style,
                "text": ml["target_text"],
                "out_wav": str(OUT / f"style_ml_{style.lower()}.wav"),
                "out_json": str(OUT / f"style_ml_{style.lower()}.json"),
            }
        )
    return jobs


def is_done(job: dict) -> bool:
    try:
        wav = Path(job["out_wav"])
        meta = json.loads(Path(job["out_json"]).read_text(encoding="utf-8"))
        return meta.get("status") == 200 and wav.exists() and wav.stat().st_size > 1000
    except Exception:
        return False


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = load_jobs()
    state_path = OUT / "batch_state.json"
    state = {
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "url": URL,
        "total": len(jobs),
        "results": {},
    }
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    for idx, job in enumerate(jobs, 1):
        if is_done(job):
            print(f"[{idx}/{len(jobs)}] SKIP done {job['id']}", flush=True)
            state["results"][job["id"]] = {"status": "skipped_done"}
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        cmd = [
            sys.executable,
            str(RUNNER),
            "--url",
            URL,
            "--ref-audio",
            job["ref_audio"],
            "--ref-transcript",
            job["ref_transcript"],
            "--text",
            job["text"],
            "--language",
            job["code"],
            "--out",
            job["out_wav"],
            "--result-json",
            job["out_json"],
            "--steps",
            "32",
            "--timeout",
            "1500",
        ]
        print(
            f"[{idx}/{len(jobs)}] RUN {job['id']} ref_style={job['ref_style']} "
            f"text_chars={len(job['text'])} start={time.strftime('%H:%M:%S')}",
            flush=True,
        )
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = round(time.perf_counter() - t0, 1)
        ok = proc.returncode == 0 and is_done(job)
        if ok:
            meta = json.loads(Path(job["out_json"]).read_text(encoding="utf-8"))
            ac = meta.get("acoustic", {})
            entry = {
                "status": "ok",
                "elapsed_seconds": elapsed,
                "audio_seconds": ac.get("duration_seconds"),
                "sample_rate": ac.get("sample_rate"),
                "rms_dbfs": ac.get("rms_dbfs"),
            }
            print(f"[{idx}/{len(jobs)}] OK {job['id']} elapsed={elapsed}s audio={ac.get('duration_seconds')}s", flush=True)
        else:
            entry = {
                "status": "failed",
                "elapsed_seconds": elapsed,
                "returncode": proc.returncode,
                "stderr_tail": (proc.stderr or "")[-500:],
            }
            print(f"[{idx}/{len(jobs)}] FAIL {job['id']} rc={proc.returncode} {entry['stderr_tail'][:200]}", flush=True)
        state["results"][job["id"]] = entry
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    ok_count = sum(1 for v in state["results"].values() if v.get("status") in ("ok", "skipped_done"))
    print(f"BATCH_COMPLETE ok={ok_count}/{len(jobs)}", flush=True)
    return 0 if ok_count == len(jobs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
