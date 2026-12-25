#!/usr/bin/env python3
"""Run a subset of pilot batch jobs (for a second sidecar / resume)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

PILOT = Path(__file__).resolve().parent
OUT = PILOT / "out"
RUNNER = PILOT / "run_indicf5_pilot.py"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:9012")
    parser.add_argument("--ids", required=True, help="comma-separated job ids")
    parser.add_argument("--state", default="subset_state.json")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(PILOT))
    from run_pilot_batch import is_done, load_jobs

    ids = [x.strip() for x in args.ids.split(",") if x.strip()]
    jobs_by_id = {j["id"]: j for j in load_jobs()}
    jobs = [jobs_by_id[i] for i in ids if i in jobs_by_id]
    state_path = OUT / args.state
    state = {"started": time.strftime("%Y-%m-%dT%H:%M:%S"), "url": args.url, "results": {}}
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    for idx, job in enumerate(jobs, 1):
        if is_done(job):
            print(f"[B {idx}/{len(jobs)}] SKIP done {job['id']}", flush=True)
            state["results"][job["id"]] = {"status": "skipped_done"}
            state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        cmd = [
            sys.executable,
            str(RUNNER),
            "--url",
            args.url,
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
        print(f"[B {idx}/{len(jobs)}] RUN {job['id']} start={time.strftime('%H:%M:%S')}", flush=True)
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        elapsed = round(time.perf_counter() - t0, 1)
        ok = proc.returncode == 0 and is_done(job)
        if ok:
            meta = json.loads(Path(job["out_json"]).read_text(encoding="utf-8"))
            entry = {
                "status": "ok",
                "elapsed_seconds": elapsed,
                "audio_seconds": meta.get("acoustic", {}).get("duration_seconds"),
            }
            print(f"[B {idx}/{len(jobs)}] OK {job['id']} elapsed={elapsed}s audio={entry['audio_seconds']}s", flush=True)
        else:
            entry = {
                "status": "failed",
                "elapsed_seconds": elapsed,
                "returncode": proc.returncode,
                "stderr_tail": (proc.stderr or "")[-500:],
            }
            print(f"[B {idx}/{len(jobs)}] FAIL {job['id']} rc={proc.returncode} {entry['stderr_tail'][:200]}", flush=True)
        state["results"][job["id"]] = entry
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    print("SUBSET_COMPLETE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
