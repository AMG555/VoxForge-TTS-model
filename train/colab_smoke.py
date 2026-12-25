#!/usr/bin/env python3
"""Colab T4 10-minute IndicF5 fine-tune smoke driver.

Runs the full bounded pipeline:
  1. clone pinned ai4bharat/IndicF5 training source (commit 13f7c4d...)
  2. resolve official gated base model files (config, vocab, safetensors)
  3. fetch a tiny Malayalam Rasa slice via datasets-server rows API
  4. prepare F5 layout + held-out check
  5. train phase 1 (fresh) then phase 2 (--resume) with AMP + grad checkpointing
  6. export model_last.pt back to IndicF5/VoxForge safetensors layout
  7. write smoke_report.json with VRAM/time/resume evidence

No uploads are performed. Token is read from --token, HF_TOKEN, or Colab
userdata secret HF_TOKEN and is never printed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PINNED_REPO = "https://github.com/ai4bharat/IndicF5.git"
PINNED_COMMIT = "13f7c4d627cc10111aea8fe9c0039462cacacdc7"
KNOWN_BASE_SHA256 = "ba7f3671180fb7784e24bd1dafc96e729a38ce02e7f6d3877cdef32525a1865c"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], env: dict[str, str] | None = None) -> dict:
    print("\n$ " + " ".join(str(x) for x in cmd), flush=True)
    started = time.monotonic()
    result = subprocess.run([str(x) for x in cmd], env=env)
    elapsed = time.monotonic() - started
    print(f"[exit={result.returncode} elapsed={elapsed:.1f}s]", flush=True)
    if result.returncode != 0:
        raise SystemExit(f"ERROR: command failed ({result.returncode}): {' '.join(str(x) for x in cmd)}")
    return {"cmd": [str(x) for x in cmd], "returncode": result.returncode, "elapsed_s": round(elapsed, 2)}


def resolve_token(cli_token: str | None) -> str | None:
    token = cli_token or os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if token:
        os.environ["HF_TOKEN"] = token
    return token


def ensure_repo(train_dir: Path, repo_dir: Path) -> dict:
    if not repo_dir.exists():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        print(f"Cloning {PINNED_REPO} ...", flush=True)
        subprocess.run(["git", "clone", "--quiet", PINNED_REPO, str(repo_dir)], check=True)
    head = subprocess.run(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    if head != PINNED_COMMIT:
        subprocess.run(["git", "-C", str(repo_dir), "checkout", "--quiet", PINNED_COMMIT], check=True)
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    if head != PINNED_COMMIT:
        raise SystemExit(f"ERROR: IndicF5 repo HEAD {head} != pinned {PINNED_COMMIT}")
    return {"repo": PINNED_REPO, "commit": head}


def ensure_base_model(base_dir: Path, repo_id: str, token: str | None) -> dict:
    required = ["config.json", "checkpoints/vocab.txt", "model.safetensors"]
    if all((base_dir / f).exists() for f in required):
        print(f"Using existing base model files in {base_dir}", flush=True)
        source = "existing_dir"
    else:
        base_dir.mkdir(parents=True, exist_ok=True)
        try:
            from huggingface_hub import HfApi, hf_hub_download
        except Exception as exc:
            raise SystemExit(f"ERROR: huggingface_hub missing: {exc}") from exc
        print(f"Resolving base model {repo_id} (gated official files need accepted terms) ...", flush=True)
        try:
            for filename in required:
                hf_hub_download(
                    repo_id=repo_id,
                    repo_type="model",
                    filename=filename,
                    local_dir=str(base_dir),
                    token=token,
                )
        except Exception as exc:
            raise SystemExit(
                f"ERROR: could not download base model {repo_id}: {exc}\n"
                f"Accept the model terms in a browser with the token's account ({repo_id}), or pass "
                "--base-repo Aditya02/IndicF5 for R&D only (mirror license provenance is NOT cleared for release)."
            ) from exc
        source = "hf_hub_download"
    model_path = base_dir / "model.safetensors"
    digest = sha256_file(model_path)
    revision = None
    repo_sha = None
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id, token=token)
        repo_sha = info.sha
        revision = getattr(info, "last_modified", None)
    except Exception as exc:
        print(f"WARN could not read model revision metadata: {exc}", flush=True)
    return {
        "repo_id": repo_id,
        "repo_sha": repo_sha,
        "source": source,
        "base_dir": str(base_dir),
        "model_sha256": digest,
        "model_bytes": model_path.stat().st_size,
        "matches_known_base_sha256": digest == KNOWN_BASE_SHA256,
        "license_warning": (
            "Official AI4Bharat/IndicF5 is gated MIT; datasets are CC-BY-4.0. Confirm weight provenance before release."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workdir", default="/content/voxforge-smoke")
    parser.add_argument("--train-dir", default=None, help="Directory containing train/ scripts (default: script dir)")
    parser.add_argument("--base-repo", default="AI4Bharat/IndicF5")
    parser.add_argument("--base-dir", default=None, help="Existing local base dir (config, vocab, model.safetensors)")
    parser.add_argument("--token", default=None, help="Read-only HF token (prefer HF_TOKEN env or Colab userdata)")
    parser.add_argument("--language", default="Malayalam")
    parser.add_argument("--train-clips", type=int, default=12)
    parser.add_argument("--eval-clips", type=int, default=4)
    parser.add_argument("--phase1-steps", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=4)
    parser.add_argument("--max-minutes-phase", type=float, default=8.0)
    parser.add_argument("--sample-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=666)
    parser.add_argument(
        "--amp",
        choices=["bf16", "fp16", "none"],
        default="bf16",
        help="Autocast mode. T4 smoke uses bf16; fp16 forward produced NaNs on the IndicF5 base model.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    train_dir = Path(args.train_dir).resolve() if args.train_dir else Path(__file__).resolve().parent
    workdir = Path(args.workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    token = resolve_token(args.token)

    try:
        import torch
    except Exception as exc:
        raise SystemExit(f"ERROR: torch missing; run `pip install -r {train_dir / 'requirements-train.txt'}` first: {exc}") from exc
    cuda_available = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_available else "CPU (no CUDA!)"
    print(f"torch={torch.__version__} cuda={torch.version.cuda} device={device_name}", flush=True)
    props = torch.cuda.get_device_properties(0) if cuda_available else None
    if props is not None:
        print(f"GPU VRAM total={props.total_memory / (1024**3):.2f} GiB", flush=True)

    required_scripts = ["fetch_slice.py", "prepare_dataset.py", "indicf5_finetune.py", "export_indicf5.py"]
    missing_scripts = [name for name in required_scripts if not (train_dir / name).exists()]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "dry_run": True,
                    "cuda_available": cuda_available,
                    "token_present": bool(token),
                    "train_dir": str(train_dir),
                    "missing_scripts": missing_scripts,
                    "fetch_train": f"{args.train_clips} clips {args.language} Rasa train",
                    "fetch_eval": f"{args.eval_clips} clips {args.language} Rasa test",
                    "phase1_steps": args.phase1_steps,
                    "phase2_resume_to_step": args.total_steps,
                    "max_minutes_phase": args.max_minutes_phase,
                    "amp": args.amp,
                    "note": "Dry run does not clone, download, train, export, or upload.",
                },
                indent=2,
            ),
            flush=True,
        )
        if missing_scripts:
            raise SystemExit(f"ERROR: missing training scripts in {train_dir}: {missing_scripts}")
        return 0
    if not cuda_available:
        raise SystemExit("ERROR: no CUDA device. This smoke driver expects a Colab GPU runtime (T4).")
    if missing_scripts:
        raise SystemExit(f"ERROR: missing training scripts in {train_dir}: {missing_scripts}")

    safe_args = {key: value for key, value in vars(args).items() if key not in {"token"}}
    safe_args["token_provided"] = bool(token)
    report: dict = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "args": safe_args,
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu_name": device_name,
            "total_vram_gb": round(props.total_memory / (1024**3), 2),
        },
        "stages": {},
    }
    timings: dict[str, float] = {}

    def record(stage: str, result: dict) -> None:
        report["stages"][stage] = result
        timings[stage] = result.get("elapsed_s", 0.0)

    record("repo", ensure_repo(train_dir, workdir / "IndicF5"))
    f5_src = str(workdir / "IndicF5")
    base_dir = Path(args.base_dir).resolve() if args.base_dir else workdir / "base_model"
    base_info = ensure_base_model(base_dir, args.base_repo, token)
    report["base_model"] = base_info
    print(f"Base model sha256={base_info['model_sha256']} bytes={base_info['model_bytes']}", flush=True)

    env = os.environ.copy()
    if token:
        env["HF_TOKEN"] = token
    env["PYTHONPATH"] = f5_src + os.pathsep + env.get("PYTHONPATH", "")

    fetch_script = train_dir / "fetch_slice.py"
    prepare_script = train_dir / "prepare_dataset.py"
    finetune_script = train_dir / "indicf5_finetune.py"
    export_script = train_dir / "export_indicf5.py"

    train_slice = workdir / "data" / f"{args.language.lower()}_rasa_train"
    record(
        "fetch_train",
        run(
            [
                sys.executable, fetch_script,
                "--source", "rasa-rows",
                "--kind", "rasa",
                "--dataset", "ai4bharat/Rasa",
                "--config", args.language,
                "--split", "train",
                "--language", args.language,
                "--out", train_slice,
                "--max-clips", args.train_clips,
                "--scan-pages", "4",
                "--min-duration", "2.0",
                "--max-duration", "8.0",
                "--styles", "HAPPY,ANGER,SAD,FEAR,SURPRISE,DISGUST,CONV,NEWS,WIKI,BOOK",
                "--seed", args.seed,
                "--require-full",
            ],
            env=env,
        ),
    )
    eval_slice = workdir / "data" / f"{args.language.lower()}_rasa_eval"
    record(
        "fetch_eval",
        run(
            [
                sys.executable, fetch_script,
                "--source", "rasa-rows",
                "--kind", "rasa",
                "--dataset", "ai4bharat/Rasa",
                "--config", args.language,
                "--split", "test",
                "--language", args.language,
                "--out", eval_slice,
                "--max-clips", args.eval_clips,
                "--scan-pages", "2",
                "--min-duration", "2.0",
                "--max-duration", "8.0",
                "--exclude-text-hashes", train_slice / "metadata.jsonl",
                "--seed", args.seed + 1,
                "--require-full",
            ],
            env=env,
        ),
    )

    prepared_train = workdir / "prepared" / "train"
    prepared_eval = workdir / "prepared" / "eval"
    record("prepare_train", run([sys.executable, prepare_script, "--input", train_slice, "--out", prepared_train], env=env))
    record(
        "prepare_eval",
        run(
            [
                sys.executable, prepare_script,
                "--input", eval_slice,
                "--out", prepared_eval,
                "--exclude-metadata", prepared_train / "metadata.jsonl",
            ],
            env=env,
        ),
    )
    train_stats = json.loads((prepared_train / "stats.json").read_text(encoding="utf-8"))
    eval_stats = json.loads((prepared_eval / "stats.json").read_text(encoding="utf-8"))
    report["data"] = {"train": train_stats, "eval": eval_stats}

    run_dir = workdir / "run"
    common_train_args = [
        sys.executable, finetune_script,
        "--f5-src", f5_src,
        "--data-dir", prepared_train,
        "--output-dir", run_dir,
        "--vocab", base_dir / "checkpoints" / "vocab.txt",
        "--batch-size-type", "sample",
        "--sample-batch-size", args.sample_batch_size,
        "--grad-accum", args.grad_accum,
        "--lr", args.lr,
        "--warmup-steps", args.warmup_steps,
        "--amp", args.amp,
        "--grad-checkpointing",
        "--ema",
        "--seed", args.seed,
        "--schedule-steps", args.total_steps,
        "--max-minutes", args.max_minutes_phase,
    ]
    record(
        "train_phase1",
        run(
            common_train_args
            + [
                "--init-safetensors", base_dir / "model.safetensors",
                "--max-steps", args.phase1_steps,
                "--save-every", "0",
            ],
            env=env,
        ),
    )
    phase1_summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    phase1_end_step = phase1_summary["end_step"]

    phase2_result = None
    if phase1_end_step < args.total_steps:
        phase2_result = run(
            common_train_args
            + ["--resume", "--max-steps", args.total_steps, "--save-every", "0"],
            env=env,
        )
        record("train_phase2_resume", phase2_result)
        phase2_summary = json.loads((run_dir / "run_summary.json").read_text(encoding="utf-8"))
    else:
        phase2_summary = None
    report["train"] = {
        "phase1_summary": phase1_summary,
        "phase2_summary": phase2_summary,
        "resume_verified": bool(
            phase2_summary is not None
            and phase2_summary["start_step"] == phase1_end_step
            and phase2_summary["end_step"] >= phase1_end_step
        ),
    }

    # Fail loudly on nonfinite training or incomplete phases; never export a bad run.
    gate_errors: list[str] = []

    def check_summary(label: str, summary: dict | None, expected_end: int | None) -> None:
        if summary is None:
            gate_errors.append(f"{label}: missing summary")
            return
        if summary.get("status") != "ok":
            gate_errors.append(f"{label}: status={summary.get('status')}")
        if summary.get("stop_reason") != "max_steps":
            gate_errors.append(f"{label}: stop_reason={summary.get('stop_reason')}")
        if expected_end is not None and summary.get("end_step") != expected_end:
            gate_errors.append(f"{label}: end_step={summary.get('end_step')} != {expected_end}")
        if summary.get("nonfinite_losses", 0) != 0:
            gate_errors.append(f"{label}: nonfinite_losses={summary.get('nonfinite_losses')}")
        if summary.get("amp_skipped_steps", 0) != 0:
            gate_errors.append(f"{label}: amp_skipped_steps={summary.get('amp_skipped_steps')}")
        if summary.get("skipped_large_batches", 0) != 0:
            gate_errors.append(f"{label}: skipped_large_batches={summary.get('skipped_large_batches')}")
        losses = summary.get("losses") or []
        if len(losses) != summary.get("new_steps"):
            gate_errors.append(f"{label}: logged {len(losses)} losses for {summary.get('new_steps')} new steps")
        if not all(math.isfinite(float(x)) for x in losses):
            gate_errors.append(f"{label}: non-finite value in logged losses")

    check_summary("phase1", phase1_summary, args.phase1_steps)
    if args.total_steps > args.phase1_steps:
        check_summary("phase2", phase2_summary, args.total_steps)
        if phase2_summary is not None:
            if phase2_summary.get("start_step") != phase1_end_step:
                gate_errors.append(
                    f"phase2: start_step={phase2_summary.get('start_step')} != phase1_end_step={phase1_end_step}"
                )
            if phase2_summary.get("start_micro_batches") != phase1_summary.get("end_micro_batches"):
                gate_errors.append(
                    f"phase2: start_micro_batches={phase2_summary.get('start_micro_batches')} "
                    f"!= phase1 end_micro_batches={phase1_summary.get('end_micro_batches')}"
                )
    if not report["train"]["resume_verified"]:
        gate_errors.append("resume_verified is false")
    report["training_gates"] = {"passed": not gate_errors, "errors": gate_errors}
    if gate_errors:
        report["finished_at"] = datetime.now(timezone.utc).isoformat()
        report["stage_elapsed_s"] = timings
        report["total_elapsed_s"] = round(sum(timings.values()), 1)
        report_path = workdir / "smoke_report.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        raise SystemExit("ERROR: training gates failed: " + "; ".join(gate_errors))

    export_dir = workdir / "export"
    weights_source = "online" if phase1_end_step + (phase2_summary["new_steps"] if phase2_summary else 0) < 50 else "ema"
    record(
        "export",
        run(
            [
                sys.executable, export_script,
                "--checkpoint", run_dir / "model_last.pt",
                "--base-dir", base_dir,
                "--out-dir", export_dir,
                "--weights", weights_source,
            ],
            env=env,
        ),
    )
    report["export"] = json.loads((export_dir / "export_manifest.json").read_text(encoding="utf-8"))

    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    report["stage_elapsed_s"] = timings
    report["total_elapsed_s"] = round(sum(timings.values()), 1)
    report_path = workdir / "smoke_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    final_train = phase2_summary or phase1_summary
    lines = [
        "# IndicF5 Colab T4 smoke report",
        "",
        f"- GPU: {device_name} ({props.total_memory / (1024**3):.1f} GiB)",
        f"- Base model: {base_info['repo_id']} sha256 `{base_info['model_sha256'][:16]}...`",
        f"- Train clips: {train_stats['rows']} ({train_stats['total_hours']} h), eval clips: {eval_stats['rows']}",
        f"- Phase 1: step {phase1_summary['start_step']}→{phase1_summary['end_step']} ({phase1_summary['stop_reason']})",
        f"- Phase 2 resume: " + (f"step {phase2_summary['start_step']}→{phase2_summary['end_step']} ({phase2_summary['stop_reason']})" if phase2_summary else "skipped (already at target)"),
        f"- Resume verified: {report['train']['resume_verified']}",
        f"- Final step: {final_train['end_step']}, sec/step: {final_train.get('sec_per_step')}",
        f"- AMP: {args.amp}, nonfinite micro-batches: phase1={phase1_summary.get('nonfinite_losses')} phase2={phase2_summary.get('nonfinite_losses') if phase2_summary else 0}",
        f"- Peak VRAM allocated: {final_train.get('peak_vram_alloc_gb')} GiB (reserved {final_train.get('peak_vram_reserved_gb')} GiB)",
        f"- Losses phase 1: {phase1_summary.get('losses')}",
        f"- Losses phase 2: {phase2_summary.get('losses') if phase2_summary else 'skipped'}",
        f"- Export: {export_dir} ({weights_source} weights, {report['export']['total_output_keys']} tensors)",
        f"- Total elapsed: {report['total_elapsed_s']} s",
        f"- Report: {report_path}",
        "",
        "No uploads were performed. Do not release weights until IndicF5 provenance is cleared.",
    ]
    summary_md = "\n".join(lines) + "\n"
    (workdir / "smoke_report.md").write_text(summary_md, encoding="utf-8")
    print("\n" + summary_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
