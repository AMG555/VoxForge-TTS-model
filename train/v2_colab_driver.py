#!/usr/bin/env python3
"""Colab T4 session driver for the pre-registered IndicF5 fine-tune v2.

Sessions (all CPU-safe to --dry-run; no uploads; token never printed):
  --session 0  CPU: install deps, freeze fresh eval against frozen config
  --session 1  T4:  build data, train pilot, dev-grade grid, pilot decision
  --session 2  T4:  resume full run, dev-grade grid, select, export candidate
  --session 3  T4:  synthesize/grade frozen fresh + spot-check, blind kit, verdict

Run from a Colab cell with the HF_TOKEN read-only secret set (Rasa +
IndicVoices-R gated terms accepted, official AI4Bharat/IndicF5 terms accepted):
  python train/v2_colab_driver.py --session 0
The driver installs `train/requirements-v2.txt` (never torch/torchaudio),
clones the pinned IndicF5 training source, downloads the pinned official base,
downloads the pinned VoxForge sidecar script, and writes snapshot zip + reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from typing import Any, Callable

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_CONFIG = HERE / "v2_eval_frozen_config.json"
SIDECAR_HEALTH_TIMEOUT_S = 600.0


class DriverError(RuntimeError):
    pass


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: pathlib.Path | str) -> Any:
    p = pathlib.Path(path)
    if not p.is_file():
        raise DriverError(f"JSON file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def atomic_write_json(path: pathlib.Path | str, obj: Any) -> None:
    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)


def child_env(token: str | None = None) -> dict[str, str]:
    env = os.environ.copy()
    if token:
        env["HF_TOKEN"] = token
    env["PYTHONUNBUFFERED"] = "1"
    return env


def resolve_token(cli_token: str | None) -> str | None:
    token = (cli_token or os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip()
    if not token:
        try:
            from google.colab import userdata  # type: ignore

            token = (userdata.get("HF_TOKEN") or "").strip()
        except Exception:
            token = ""
    if token:
        os.environ["HF_TOKEN"] = token
    return token or None


def redact_args(args: dict[str, Any]) -> dict[str, Any]:
    return {k: ("<redacted>" if "token" in k.lower() else v) for k, v in args.items()}


def run_cmd(
    cmd: list[Any],
    *,
    env: dict[str, str] | None = None,
    cwd: pathlib.Path | str | None = None,
    log_path: pathlib.Path | str | None = None,
    allowed: tuple[int, ...] = (0,),
) -> dict[str, Any]:
    """Run a child process, tee output to console + log file, fail loudly."""
    cmd_s = [str(x) for x in cmd]
    log(f"$ {' '.join(cmd_s)}")
    started = time.monotonic()
    tail: list[str] = []
    logf = None
    if log_path:
        lp = pathlib.Path(log_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        logf = lp.open("w", encoding="utf-8")
    try:
        proc = subprocess.Popen(
            cmd_s,
            cwd=str(cwd) if cwd else None,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if logf:
                logf.write(line)
                logf.flush()
            tail.append(line.rstrip("\n"))
            if len(tail) > 25:
                tail.pop(0)
        rc = proc.wait()
    finally:
        if logf:
            logf.close()
    elapsed = round(time.monotonic() - started, 2)
    log(f"[exit={rc} elapsed={elapsed}s]")
    if rc not in allowed:
        raise DriverError(f"command failed rc={rc}: {' '.join(cmd_s)}\nlast output:\n" + "\n".join(tail))
    return {"cmd": cmd_s, "returncode": rc, "elapsed_s": elapsed, "tail": tail[-5:]}


def _cli_flag(key: str) -> str:
    return "--" + key.replace("_", "-")


def install_requirements(train_dir: pathlib.Path, *, skip: bool, log_path: pathlib.Path) -> dict[str, Any] | None:
    if skip:
        log("SKIP dependency install (--skip-install)")
        return None
    req = train_dir / "requirements-v2.txt"
    if not req.is_file():
        raise DriverError(f"requirements file missing: {req}")
    log("Installing v2 requirements (no torch/torchaudio pins; keeps Colab CUDA torch)")
    return run_cmd(
        [sys.executable, "-m", "pip", "install", "-r", str(req)],
        cwd=train_dir,
        log_path=log_path,
        env=child_env(),
    )


def check_runtime(session: int, *, log_path: pathlib.Path) -> dict[str, Any]:
    """Verify required modules and CUDA in a child interpreter, fail with clear list."""
    base_mods = [
        "numpy", "scipy", "soundfile", "huggingface_hub", "safetensors",
        "datasets", "pyarrow", "pandas", "yaml",
    ]
    train_mods = base_mods + [
        "torch", "torchaudio", "pydub", "librosa", "x_transformers", "ema_pytorch",
        "einops", "omegaconf", "hydra", "accelerate", "cached_path", "torchdiffeq",
    ]
    grade_mods = ["faster_whisper", "resemblyzer"]
    mods = train_mods if session in (1, 2, 3) else base_mods
    if session in (1, 2, 3):
        mods = mods + grade_mods
    need_cuda = session in (1, 2, 3)
    code = r"""
import importlib, json, sys
mods = %r
need_cuda = %r
missing, versions = [], {}
for m in mods:
    try:
        mod = importlib.import_module(m)
        versions[m] = getattr(mod, "__version__", "ok")
    except Exception as exc:
        missing.append(f"{m}: {type(exc).__name__}: {exc}")
info = {"python": sys.version.split()[0], "missing": missing, "versions": versions,
        "torch": None, "cuda_available": None, "gpu_name": None}
try:
    import torch
    info["torch"] = torch.__version__
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
except Exception:
    pass
print("DRIVER_RUNTIME_JSON " + json.dumps(info, ensure_ascii=False))
if missing:
    raise SystemExit("missing modules: " + "; ".join(missing))
if need_cuda and not info["cuda_available"]:
    raise SystemExit("CUDA is not available; select a Colab T4 GPU runtime")
""" % (mods, need_cuda)
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=child_env(),
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text((proc.stdout or "") + (proc.stderr or ""), encoding="utf-8")
    info = None
    for line in (proc.stdout or "").splitlines():
        if line.startswith("DRIVER_RUNTIME_JSON "):
            info = json.loads(line[len("DRIVER_RUNTIME_JSON "):])
    if proc.returncode != 0 or info is None:
        detail = (proc.stderr or proc.stdout or "").strip()[-1500:]
        raise DriverError(f"runtime preflight failed (session {session}):\n{detail}")
    if info["missing"]:
        raise DriverError(f"runtime missing modules: {info['missing']}")
    log(
        f"runtime OK: python={info['python']} torch={info['torch']} "
        f"cuda={info['cuda_available']} gpu={info['gpu_name']}"
    )
    return info


# --------------------------------------------------------------------------- #
# Pre-registration verification
# --------------------------------------------------------------------------- #

def verify_config_pins(cfg: dict[str, Any], repo_dir: pathlib.Path, train_dir: pathlib.Path) -> dict[str, Any]:
    """Verify every pre-registered file SHA-256 pin. Fail loudly on drift."""
    pins = cfg.get("frozen_files_sha256")
    if not isinstance(pins, dict) or not pins:
        raise DriverError("frozen config has no frozen_files_sha256 pins")
    errors: list[str] = []
    verified: list[str] = []
    for rel, expected in sorted(pins.items()):
        p = pathlib.Path(rel)
        path = (repo_dir / p) if not p.is_absolute() else p
        if not path.is_file():
            errors.append(f"pinned file missing: {rel} ({path})")
            continue
        actual = sha256_file(path)
        if actual != str(expected):
            errors.append(f"pin mismatch for {rel}: actual {actual} != expected {expected}")
        else:
            verified.append(rel)
    if errors:
        raise DriverError("pre-registered config pin verification FAILED:\n  " + "\n  ".join(errors))
    driver_rel = "train/v2_colab_driver.py"
    if driver_rel not in pins:
        raise DriverError(f"frozen config does not pin the driver ({driver_rel})")
    if not (train_dir / "v2_eval_frozen_config.json").resolve() == (repo_dir / "train" / "v2_eval_frozen_config.json").resolve():
        # Custom --train-dir is allowed only when it still contains the pinned layout.
        pass
    log(f"pre-registered pins OK: {len(verified)} files")
    return {"verified_files": len(verified), "pins": dict(sorted(pins.items()))}


def validate_config(cfg: dict[str, Any]) -> None:
    """Shape/consistency checks for the pre-registered config (pure)."""
    required = [
        "schema_version", "seed", "candidate_label", "base_model", "f5_source",
        "sidecar", "freeze", "data", "dev", "training", "eval", "frozen_files_sha256",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise DriverError(f"frozen config missing keys: {missing}")
    tr = cfg["training"]
    pilot, full = tr["pilot"], tr["full"]
    errors: list[str] = []
    if not (cfg["seed"] == tr.get("seed")):
        errors.append("top-level seed != training.seed")
    if int(tr.get("schedule_steps", -1)) != int(full["max_steps"]):
        errors.append("training.schedule_steps != training.full.max_steps")
    if int(pilot.get("schedule_steps", -1)) != int(full["max_steps"]):
        errors.append("training.pilot.schedule_steps != training.full.max_steps")
    if not (0 < int(pilot["max_steps"]) <= int(full["max_steps"])):
        errors.append("pilot.max_steps must be in (0, full.max_steps]")
    if int(tr.get("save_every", 0)) <= 0:
        errors.append("training.save_every must be > 0")
    if tr.get("amp") != "bf16":
        errors.append("training.amp must be bf16 for the pre-registered T4 recipe")
    grid = [int(x) for x in tr.get("dev_eval_steps", [])]
    if not grid or grid != sorted(set(grid)) or min(grid) <= 0 or max(grid) > int(full["max_steps"]):
        errors.append("training.dev_eval_steps must be sorted unique ints in [1, full.max_steps]")
    if "train_frac" in cfg:
        errors.append("unexpected key train_frac")
    for section in ("base_model", "f5_source", "sidecar", "freeze", "data", "dev", "eval"):
        if not isinstance(cfg[section], dict):
            errors.append(f"{section} must be an object")
    if isinstance(cfg.get("eval"), dict):
        for key in ("kit_kinds", "kit_salt", "kit_title"):
            if not isinstance(cfg["eval"].get(key), str) or not cfg["eval"][key].strip():
                errors.append(f"eval.{key} must be a non-empty string")
    if errors:
        raise DriverError("frozen config validation FAILED:\n  " + "\n  ".join(errors))


def verify_eval_freeze(train_dir: pathlib.Path, eval_dir: pathlib.Path, config_path: pathlib.Path) -> tuple[dict, dict]:
    """Import v2_common lazily (needs numpy/soundfile) and verify frozen eval."""
    sys.path.insert(0, str(train_dir))
    try:
        from v2_common import verify_eval_freeze as _verify  # type: ignore
    except Exception as exc:
        raise DriverError(f"cannot import v2_common for freeze verification: {type(exc).__name__}: {exc}") from exc
    try:
        return _verify(eval_dir, config_path)
    except Exception as exc:
        raise DriverError(f"frozen eval verification failed: {type(exc).__name__}: {exc}") from exc


def verify_data_manifest(
    data_dir: pathlib.Path, *, config_sha: str, freeze_sha: str
) -> dict[str, Any]:
    manifest_path = data_dir / "manifest.json"
    manifest = load_json(manifest_path)
    errors: list[str] = []
    if not (manifest.get("audit") or {}).get("ok"):
        errors.append("data manifest audit.ok is not true")
    sources = manifest.get("sources") or {}
    if sources.get("frozen_config_sha256") != config_sha:
        errors.append(f"data frozen_config_sha256 {sources.get('frozen_config_sha256')} != {config_sha}")
    if sources.get("eval_freeze_sha256") != freeze_sha:
        errors.append(f"data eval_freeze_sha256 {sources.get('eval_freeze_sha256')} != {freeze_sha}")
    for rel, expected in (manifest.get("files_sha256") or {}).items():
        p = data_dir / rel
        if not p.is_file():
            errors.append(f"data file missing: {rel}")
        elif sha256_file(p) != expected:
            errors.append(f"data hash mismatch: {rel}")
    if errors:
        raise DriverError("v2 data manifest verification FAILED:\n  " + "\n  ".join(errors))
    return manifest


# --------------------------------------------------------------------------- #
# External pinned assets: source repo, base model, sidecar
# --------------------------------------------------------------------------- #

def ensure_git_repo(remote: str, commit: str, dest: pathlib.Path, label: str) -> dict[str, Any]:
    env = child_env()
    if not (dest / ".git").is_dir():
        if dest.exists() and any(dest.iterdir()):
            raise DriverError(f"{label} dir exists but is not a git checkout: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        run_cmd(["git", "clone", "--quiet", remote, str(dest)], env=env)
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != commit:
        subprocess.run(["git", "-C", str(dest), "fetch", "--quiet", "origin", commit], env=env, check=False)
        run_cmd(["git", "-C", str(dest), "checkout", "--quiet", commit], env=env)
        head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != commit:
        raise DriverError(f"{label} HEAD {head} != pinned {commit}")
    return {"repo": remote, "commit": head, "dir": str(dest)}


def ensure_base_model(base_dir: pathlib.Path, cfg: dict[str, Any], token: str | None) -> dict[str, Any]:
    spec = cfg["base_model"]
    repo_id = spec["repo_id"]
    revision = spec["revision"]
    files = spec["files"]
    missing = [name for name in files if not (base_dir / name).is_file()]
    if missing:
        try:
            from huggingface_hub import hf_hub_download
        except Exception as exc:
            raise DriverError(f"huggingface_hub missing: {exc}") from exc
        base_dir.mkdir(parents=True, exist_ok=True)
        log(f"Downloading pinned base {repo_id}@{revision[:12]} files={missing}")
        for filename in missing:
            try:
                hf_hub_download(
                    repo_id=repo_id, repo_type="model", filename=filename,
                    revision=revision, local_dir=str(base_dir), token=token,
                )
            except Exception as exc:
                raise DriverError(
                    f"could not download {repo_id}/{filename}@{revision}: {type(exc).__name__}: {exc}\n"
                    "Accept AI4Bharat/IndicF5 and Rasa/IndicVoices-R terms with the token's account."
                ) from exc
    actual: dict[str, str] = {}
    for name, expected in files.items():
        p = base_dir / name
        if not p.is_file():
            raise DriverError(f"base file missing after download: {p}")
        digest = sha256_file(p)
        actual[name] = digest
        if digest != expected:
            raise DriverError(f"base file hash mismatch for {name}: actual {digest} != expected {expected}")
    log(f"base model OK: {repo_id}@{revision[:12]} (pinned hashes verified)")
    return {"repo_id": repo_id, "revision": revision, "dir": str(base_dir), "files_sha256": actual}


def ensure_sidecar_script(script_path: pathlib.Path, cfg: dict[str, Any]) -> dict[str, Any]:
    spec = cfg["sidecar"]
    expected = spec["script_sha256"]
    if not script_path.is_file():
        url = spec["script_url"]
        log(f"Downloading pinned VoxForge sidecar script {spec['commit'][:12]}")
        script_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = script_path.with_name(script_path.name + ".download")
        try:
            with urllib.request.urlopen(url, timeout=120) as resp:
                data = resp.read()
            tmp.write_bytes(data)
            os.replace(tmp, script_path)
        except Exception as exc:
            raise DriverError(f"could not download sidecar script {url}: {exc}") from exc
    actual = sha256_file(script_path)
    if actual != expected:
        raise DriverError(f"sidecar script SHA-256 mismatch: actual {actual} != expected {expected}; remove {script_path} to refetch")
    return {"path": str(script_path), "sha256": actual, "commit": spec["commit"]}


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _health_request(port: int, timeout: float = 3.0) -> tuple[int, dict[str, Any] | None, str]:
    url = f"http://127.0.0.1:{port}/health"
    try:
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), ""
            except Exception:
                return resp.status, None, raw[:500]
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            return exc.code, json.loads(raw), ""
        except Exception:
            return exc.code, None, raw[:500]
    except Exception as exc:
        return 0, None, f"{type(exc).__name__}: {exc}"


class SidecarProcess:
    def __init__(self, proc: subprocess.Popen, logf, port: int, log_path: pathlib.Path, health: dict[str, Any]):
        self.proc = proc
        self.logf = logf
        self.port = port
        self.log_path = log_path
        self.health = health

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=10)
        if self.logf and not self.logf.closed:
            self.logf.close()

    def __enter__(self) -> "SidecarProcess":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.stop()


def start_sidecar(
    script_path: pathlib.Path,
    model_dir: pathlib.Path,
    *,
    token: str | None,
    log_path: pathlib.Path,
    port: int | None = None,
    require_cuda: bool = True,
    timeout_s: float = SIDECAR_HEALTH_TIMEOUT_S,
) -> SidecarProcess:
    """Launch the pinned sidecar with a local IndicF5 model dir and wait for /health."""
    port = int(port or _pick_free_port())
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = log_path.open("w", encoding="utf-8")
    env = child_env(token)
    env["VOXFORGE_ALLOW_INDICF5_REMOTE_CODE"] = "1"
    env["INDICF5_MODEL"] = str(model_dir.resolve())
    cmd = [sys.executable, str(script_path), "--backend", "indicf5", "--port", str(port)]
    log(f"launch sidecar port={port} model={model_dir}")
    proc = subprocess.Popen(
        cmd, cwd=str(script_path.parent), env=env, stdout=logf, stderr=subprocess.STDOUT,
    )
    started = time.monotonic()
    last_detail = ""
    try:
        while time.monotonic() - started < timeout_s:
            rc = proc.poll()
            if rc is not None:
                raise DriverError(f"sidecar exited early rc={rc}; log: {log_path}")
            status, body, detail = _health_request(port)
            if status == 200 and body:
                if body.get("ready") and body.get("backend") == "indicf5":
                    if require_cuda and "cuda" not in str(body.get("device", "")).lower():
                        raise DriverError(f"sidecar fell back to non-CUDA device: {body.get('device')!r}")
                    log(f"sidecar ready: backend={body.get('backend')} device={body.get('device')} load={time.monotonic() - started:.1f}s")
                    return SidecarProcess(proc, logf, port, log_path, body)
                last_detail = f"unexpected /health: {body}"
                raise DriverError(last_detail)
            if status == 503:
                err = (body or {}).get("error") or detail or "unavailable"
                raise DriverError(f"sidecar backend failed to load (503): {err}; log: {log_path}")
            if status == 0:
                last_detail = detail
            time.sleep(2.0)
        raise DriverError(f"sidecar health timeout after {timeout_s}s ({last_detail}); log: {log_path}")
    except Exception:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        logf.close()
        raise


# --------------------------------------------------------------------------- #
# Command builders
# --------------------------------------------------------------------------- #

def build_freeze_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], config_path: pathlib.Path, eval_dir: pathlib.Path, cache_dir: pathlib.Path
) -> list[Any]:
    fz = cfg["freeze"]
    cmd: list[Any] = [
        sys.executable, train_dir / "freeze_v2_eval.py",
        "--out-dir", eval_dir,
        "--old-probes", train_dir / "stage_ab_expanded_evidence" / "current_run" / "eval" / "probes.json",
        "--old-train-hashes", train_dir / "stage_ab_expanded_evidence" / "current_run" / "eval" / "train_text_hashes.json",
        "--slice-manifest", train_dir / "slice_manifest.json",
        "--style-per-group", fz.get("style_per_group", 9),
        "--clone-speakers", fz.get("clone_speakers", 32),
        "--clone-start-shard", fz.get("clone_start_shard", 26),
        "--clone-max-shards", fz.get("clone_max_shards", 16),
        "--spot-per-language", fz.get("spot_per_language", 5),
        "--spotcheck-langs", ",".join(fz["spotcheck_langs"]),
        "--spares", fz.get("spares", 6),
        "--seed", cfg["seed"],
        "--cache-dir", cache_dir,
        "--frozen-config", config_path,
    ]
    return cmd


def build_data_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], config_path: pathlib.Path, eval_dir: pathlib.Path,
    out_dir: pathlib.Path, *, force: bool = False,
) -> list[Any]:
    cmd: list[Any] = [
        sys.executable, train_dir / "build_v2_data.py",
        "--out", out_dir, "--eval-dir", eval_dir, "--frozen-config", config_path,
    ]
    for key, val in cfg["data"].items():
        if val is None:
            continue
        if isinstance(val, bool):
            if val:
                cmd.append(_cli_flag(key))
            continue
        if isinstance(val, (list, tuple)):
            cmd += [_cli_flag(key), ",".join(str(x) for x in val)]
        else:
            cmd += [_cli_flag(key), val]
    if force:
        cmd.append("--force")
    return cmd


def build_synth_cmd(
    train_dir: pathlib.Path, *, port: int, tag: str, probes: pathlib.Path, eval_dir: pathlib.Path,
    outputs_dir: pathlib.Path, steps: int, seed: int, retries: int, timeout: float,
    frozen_config: pathlib.Path | None = None, probe_ids: str | None = None,
) -> list[Any]:
    cmd: list[Any] = [
        sys.executable, train_dir / "v2_eval.py", "synth",
        "--port", port, "--tag", tag, "--probes", probes, "--eval-dir", eval_dir,
        "--outputs-dir", outputs_dir, "--steps", steps, "--seed", seed,
        "--retries", retries, "--timeout", timeout,
    ]
    if frozen_config is not None:
        cmd += ["--frozen-config", frozen_config]
    if probe_ids:
        cmd += ["--probe-ids", probe_ids]
    return cmd


def build_train_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], *, f5_src: pathlib.Path, data_dir: pathlib.Path,
    run_dir: pathlib.Path, base_dir: pathlib.Path, phase: str, max_minutes: float | None,
) -> list[Any]:
    tr = cfg["training"]
    ph = tr[phase]
    cmd: list[Any] = [
        sys.executable, train_dir / "indicf5_finetune.py",
        "--f5-src", f5_src,
        "--data-dir", data_dir / "train",
        "--output-dir", run_dir,
        "--vocab", base_dir / "checkpoints" / "vocab.txt",
        "--batch-size-type", "sample",
        "--sample-batch-size", tr["sample_batch_size"],
        "--grad-accum", tr["grad_accum"],
        "--max-duration", tr["max_duration"],
        "--min-duration", tr["min_duration"],
        "--lr", tr["lr"],
        "--warmup-steps", tr["warmup_steps"],
        "--min-lr-ratio", tr["min_lr_ratio"],
        "--max-grad-norm", tr["max_grad_norm"],
        "--max-steps", ph["max_steps"],
        "--schedule-steps", tr["schedule_steps"],
        "--max-minutes", ph["max_minutes"] if max_minutes is None else max_minutes,
        "--save-every", tr["save_every"],
        "--amp", tr["amp"],
        "--seed", tr["seed"],
    ]
    if tr.get("grad_checkpointing"):
        cmd.append("--grad-checkpointing")
    cmd.append("--ema" if tr.get("ema", True) else "--no-ema")
    if phase == "pilot":
        cmd += ["--init-safetensors", base_dir / "model.safetensors"]
    else:
        cmd.append("--resume")
    return cmd


def build_dev_grade_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], *, probes: pathlib.Path, outputs_dir: pathlib.Path,
    models: list[str], out: pathlib.Path,
) -> list[Any]:
    dv = cfg["dev"]
    return [
        sys.executable, train_dir / "v2_dev_eval.py", "grade",
        "--probes", probes, "--outputs-dir", outputs_dir, "--models", ",".join(models),
        "--base-model", "base", "--out", out,
        "--asr-model", dv["asr_model"], "--asr-device", "cuda",
        "--asr-compute-type", dv.get("asr_compute_type", "int8"), "--speaker-device", "cuda",
    ]


def build_dev_select_cmd(
    train_dir: pathlib.Path, *, report: pathlib.Path, out: pathlib.Path, mode: str
) -> list[Any]:
    return [
        sys.executable, train_dir / "v2_dev_eval.py", "select",
        "--report", report, "--out", out, "--mode", mode, "--base-model", "base",
    ]


def build_frozen_grade_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], *, eval_dir: pathlib.Path, config_path: pathlib.Path,
    probes: pathlib.Path, outputs_dir: pathlib.Path, kind: str, out: pathlib.Path,
) -> list[Any]:
    ev = cfg["eval"]
    return [
        sys.executable, train_dir / "v2_eval.py", "grade",
        "--eval-dir", eval_dir, "--frozen-config", config_path,
        "--probes", probes, "--outputs-dir", outputs_dir,
        "--models", "base,candidate", "--base-model", "base", "--candidate-model", "candidate",
        "--report-kind", kind, "--out", out,
        "--asr-model", ev["asr_model"], "--asr-device", "cuda",
        "--asr-compute-type", ev.get("asr_compute_type", "int8"), "--speaker-device", "cuda",
        "--boot-seed", ev["boot_seed"], "--boot-n", ev["boot_n"],
    ]


def build_kit_cmd(
    train_dir: pathlib.Path, *, eval_dir: pathlib.Path, config_path: pathlib.Path, probes: pathlib.Path,
    base_dir: pathlib.Path, cand_dir: pathlib.Path, out_dir: pathlib.Path,
    arm_b_label: str, kinds: str, title: str, salt: str,
) -> list[Any]:
    return [
        sys.executable, train_dir / "v2_eval.py", "kit",
        "--eval-dir", eval_dir, "--frozen-config", config_path, "--probes", probes,
        "--kinds", kinds, "--base-dir", base_dir, "--cand-dir", cand_dir,
        "--out-dir", out_dir, "--arm-a-label", "base", "--arm-b-label", arm_b_label,
        "--title", title, "--salt", salt,
        "--make-ab-script", train_dir.parent / "eval_indic_mio" / "make_ab_sheet.py",
    ]


# --------------------------------------------------------------------------- #
# Checkpoints, exports, synth completeness and training gates
# --------------------------------------------------------------------------- #

def parse_checkpoint_steps(run_dir: pathlib.Path, end_step: int | None = None) -> dict[int, pathlib.Path]:
    steps: dict[int, pathlib.Path] = {}
    for p in sorted(run_dir.glob("model_*.pt")):
        m = re.fullmatch(r"model_(\d+)\.pt", p.name)
        if m:
            steps[int(m.group(1))] = p
    last = run_dir / "model_last.pt"
    if last.is_file():
        if end_step is None:
            raise DriverError("end_step required to map model_last.pt; run_summary.json missing end_step")
        steps.setdefault(int(end_step), last)
    return steps


def select_dev_eval_steps(grid: list[int], available: dict[int, pathlib.Path], end_step: int) -> list[int]:
    chosen = {int(s) for s in grid if int(s) <= int(end_step) and int(s) in available}
    chosen.add(int(end_step))
    return sorted(s for s in chosen if s in available)


def ckpt_tag(step: int) -> str:
    return f"ckpt_step_{int(step)}"


def synth_complete(outdir: pathlib.Path, expected_ids: list[str]) -> bool:
    report_path = outdir / "synth_report.json"
    if not report_path.is_file():
        return False
    try:
        report = load_json(report_path)
    except Exception:
        return False
    if int(report.get("failed", 1)) != 0:
        return False
    if int(report.get("done", 0)) + int(report.get("skipped_existing", 0)) != len(expected_ids):
        return False
    for pid in expected_ids:
        wav = outdir / f"{pid}.wav"
        meta = outdir / f"{pid}.json"
        if not wav.is_file() or wav.stat().st_size <= 1000 or not meta.is_file():
            return False
    return True


def read_probe_ids(path: pathlib.Path) -> list[str]:
    probes = load_json(path)
    if not isinstance(probes, list) or not probes:
        raise DriverError(f"probes file empty or not a list: {path}")
    return [str(p["id"]) for p in probes]


def export_weights_source(weights: str) -> str:
    return "ema_model_state_dict" if weights == "ema" else "model_state_dict"


def verify_existing_export(out_dir: pathlib.Path, *, weights: str = "ema") -> dict[str, Any] | None:
    """Return the manifest if out_dir has a hash-verified export for these weights."""
    manifest_path = out_dir / "export_manifest.json"
    model_path = out_dir / "model.safetensors"
    if not manifest_path.is_file() or not model_path.is_file():
        return None
    try:
        m = load_json(manifest_path)
        if (
            sha256_file(model_path) == m.get("output_safetensors_sha256")
            and m.get("weights_source") == export_weights_source(weights)
        ):
            return m
    except Exception:
        return None
    return None


def export_if_needed(
    train_dir: pathlib.Path, *, checkpoint: pathlib.Path | None, base_dir: pathlib.Path, out_dir: pathlib.Path,
    log_path: pathlib.Path, env: dict[str, str], weights: str = "ema",
) -> dict[str, Any]:
    manifest_path = out_dir / "export_manifest.json"
    model_path = out_dir / "model.safetensors"
    existing = verify_existing_export(out_dir, weights=weights)
    if existing is not None:
        if checkpoint is not None and pathlib.Path(str(existing.get("checkpoint", ""))).resolve() == checkpoint.resolve():
            log(f"reuse verified export {out_dir.name} (step {existing.get('checkpoint_step')})")
            return existing
        if checkpoint is None:
            log(f"reuse hash-verified restored export {out_dir.name} (step {existing.get('checkpoint_step')})")
            return existing
        log(f"existing export {out_dir.name} is from a different checkpoint; re-exporting")
    if checkpoint is None:
        raise DriverError(f"export {out_dir} missing/invalid and no checkpoint path available")
    if out_dir.exists():
        # Also removes manifest-only dirs restored from a snapshot without weights.
        shutil.rmtree(out_dir)
    cmd = [
        sys.executable, train_dir / "export_indicf5.py",
        "--checkpoint", checkpoint, "--base-dir", base_dir, "--out-dir", out_dir, "--weights", weights,
    ]
    run_cmd(cmd, env=env, log_path=log_path, cwd=train_dir)
    m = load_json(manifest_path)
    if not model_path.is_file() or sha256_file(model_path) != m.get("output_safetensors_sha256"):
        raise DriverError(f"export manifest output hash mismatch: {out_dir}")
    log(f"exported {out_dir.name}: step={m.get('checkpoint_step')} sha256={m['output_safetensors_sha256'][:16]}...")
    return m


def check_train_summary(phase: str, summary: dict[str, Any], *, start_step: int | None = None) -> None:
    import math

    errors: list[str] = []
    if summary.get("status") != "ok":
        errors.append(f"status={summary.get('status')}")
    if summary.get("stop_reason") not in {"max_steps", "time_budget"}:
        errors.append(f"stop_reason={summary.get('stop_reason')}")
    for key in ("nonfinite_losses", "amp_skipped_steps", "skipped_large_batches"):
        if int(summary.get(key, 1)) != 0:
            errors.append(f"{key}={summary.get(key)}")
    losses = summary.get("losses") or []
    if len(losses) != int(summary.get("new_steps", -1)):
        errors.append(f"logged {len(losses)} losses != new_steps {summary.get('new_steps')}")
    if not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in losses):
        errors.append("non-finite loss in summary")
    if start_step is not None and int(summary.get("start_step", -1)) != int(start_step):
        errors.append(f"start_step={summary.get('start_step')} != expected {start_step}")
    if int(summary.get("end_step", 0)) <= int(summary.get("start_step", 0)):
        errors.append(f"no new steps: {summary.get('start_step')}->{summary.get('end_step')}")
    if errors:
        raise DriverError(f"{phase} training gates failed: " + "; ".join(errors))
    log(
        f"{phase} training OK: step {summary['start_step']}->{summary['end_step']} "
        f"reason={summary['stop_reason']} sec/step={summary.get('sec_per_step')} "
        f"peak_vram={summary.get('peak_vram_alloc_gb')}GB"
    )


# --------------------------------------------------------------------------- #
# Snapshot / restore
# --------------------------------------------------------------------------- #

def _iter_files(root: pathlib.Path) -> list[pathlib.Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file())


def snapshot_plan(workdir: pathlib.Path, session: int) -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for dname in ("reports", "eval_frozen", "dev_outputs", "eval_outputs_fresh", "eval_outputs_spot", "listener_kit_v2"):
        files += _iter_files(workdir / dname)
    run_dir = workdir / "run"
    for pat in ("model_last.pt", "run_summary*.json", "run_config.json", "train_log.jsonl"):
        files += sorted(run_dir.glob(pat)) if run_dir.exists() else []
    exports_dir = workdir / "exports"
    if exports_dir.exists():
        for p in sorted(exports_dir.glob("*/export_manifest.json")):
            files.append(p)
        if session == 1:
            # Pilot -> full handoff on a new runtime: keep EMA export weights for
            # every pilot-evaluated grid checkpoint so full-run selection can
            # export any selected step even after earlier full checkpoints are gone.
            for tag_dir in sorted(exports_dir.glob("ckpt_step_*")):
                if (tag_dir / "export_manifest.json").is_file():
                    files += _iter_files(tag_dir)
        # Handoff EMA exports needed to finish a time-capped full run on a new runtime.
        handoff_path = workdir / "reports" / "handoff_exports.json"
        if session >= 2 and handoff_path.is_file():
            try:
                handoff_tags = (load_json(handoff_path) or {}).get("tags") or []
            except Exception:
                handoff_tags = []
            for tag in handoff_tags:
                files += _iter_files(exports_dir / str(tag))
        # Include the final selected export for session 3 handoff.
        decision_path = workdir / "reports" / "dev_decision_selection.json"
        if session >= 2 and decision_path.is_file():
            try:
                selected = (load_json(decision_path) or {}).get("selected_model")
            except Exception:
                selected = None
            if selected:
                files += _iter_files(exports_dir / str(selected))
    seen: set[pathlib.Path] = set()
    out: list[pathlib.Path] = []
    for p in files:
        rp = p.resolve()
        if rp not in seen and rp.is_file():
            seen.add(rp)
            out.append(rp)
    return out


def create_snapshot(workdir: pathlib.Path, session: int, out_zip: pathlib.Path | None = None) -> dict[str, Any]:
    out_zip = pathlib.Path(out_zip) if out_zip else (workdir / "snapshots" / f"voxforge_v2_session{session}.zip")
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    files = snapshot_plan(workdir, session)
    tmp = out_zip.with_name(out_zip.name + ".tmp")
    total = 0
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
        for p in files:
            rel = p.relative_to(workdir.resolve())
            zf.write(p, str(rel).replace("\\", "/"))
            total += p.stat().st_size
    os.replace(tmp, out_zip)
    info = {"path": str(out_zip), "files": len(files), "uncompressed_bytes": total, "zip_bytes": out_zip.stat().st_size}
    log(f"snapshot ready: {out_zip} files={len(files)} size={out_zip.stat().st_size / (1024**2):.1f} MiB")
    return info


def restore_snapshot(zip_path: pathlib.Path, workdir: pathlib.Path, *, overwrite: bool = False) -> dict[str, Any]:
    if not zip_path.is_file():
        raise DriverError(f"snapshot not found: {zip_path}")
    workdir = workdir.resolve()
    existing = [p for p in workdir.iterdir()] if workdir.exists() else []
    if existing and not overwrite:
        raise DriverError(f"workdir not empty: {workdir}; omit --restore-from or pass --restore-overwrite")
    workdir.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in pathlib.PurePosixPath(name).parts or ":" in name:
                raise DriverError(f"unsafe path in snapshot: {name}")
            dest = (workdir / name).resolve()
            if workdir not in dest.parents and dest != workdir:
                raise DriverError(f"snapshot path escapes workdir: {name}")
            if info.is_dir():
                dest.mkdir(parents=True, exist_ok=True)
                continue
            if dest.exists() and not overwrite:
                raise DriverError(f"restore conflict (exists): {dest}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, dest.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    log(f"restored snapshot {zip_path} -> {workdir} files={n}")
    return {"from": str(zip_path), "files": n}


# --------------------------------------------------------------------------- #
# Session context and shared stages
# --------------------------------------------------------------------------- #

class Ctx:
    def __init__(self, args: argparse.Namespace, cfg: dict[str, Any], config_path: pathlib.Path, token: str | None):
        self.args = args
        self.cfg = cfg
        self.config_path = config_path
        self.config_sha = sha256_file(config_path)
        self.train_dir = pathlib.Path(args.train_dir).resolve()
        self.workdir = pathlib.Path(args.workdir).resolve()
        self.token = token
        self.env = child_env(token)
        self.eval_dir = self.workdir / "eval_frozen"
        self.data_dir = self.workdir / "data_v2"
        self.base_dir = self.workdir / "base_model"
        self.f5_dir = self.workdir / "IndicF5"
        self.sidecar_script = pathlib.Path(args.sidecar_script).resolve() if args.sidecar_script else (
            self.workdir / "sidecar" / "neural_sidecar.py"
        )
        self.run_dir = self.workdir / "run"
        self.exports_dir = self.workdir / "exports"
        self.dev_outputs = self.workdir / "dev_outputs"
        self.eval_outputs_fresh = self.workdir / "eval_outputs_fresh"
        self.eval_outputs_spot = self.workdir / "eval_outputs_spot"

    def log_path(self, name: str) -> pathlib.Path:
        return self.workdir / "logs" / name

    def ensure_dirs(self) -> None:
        self.workdir.mkdir(parents=True, exist_ok=True)
        (self.workdir / "reports").mkdir(parents=True, exist_ok=True)
        (self.workdir / "logs").mkdir(parents=True, exist_ok=True)


def report_init(ctx: Ctx, session: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "session": session,
        "status": "running",
        "started_utc": utc_now(),
        "candidate_label": ctx.cfg["candidate_label"],
        "config_path": str(ctx.config_path),
        "config_sha256": ctx.config_sha,
        "workdir": str(ctx.workdir),
        "args": redact_args(vars(ctx.args)),
        "token_present": bool(ctx.token),
        "stages": {},
        "training": {},
        "decisions": {},
    }


def report_save(ctx: Ctx, report: dict[str, Any]) -> None:
    report["updated_utc"] = utc_now()
    atomic_write_json(ctx.workdir / "reports" / f"session{report['session']}_report.json", report)


def ensure_frozen_eval(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    manifest_path = ctx.eval_dir / "freeze_manifest.json"
    if manifest_path.is_file():
        _excl, man = verify_eval_freeze(ctx.train_dir, ctx.eval_dir, ctx.config_path)
        log(f"frozen eval already present + verified: freeze_sha256={man['freeze_sha256'][:16]}...")
    else:
        if ctx.eval_dir.exists() and any(p.name != ".gitignore" for p in ctx.eval_dir.iterdir()):
            raise DriverError(f"eval dir is non-empty but has no freeze_manifest.json: {ctx.eval_dir}; refusing to overwrite")
        t0 = time.monotonic()
        cmd = build_freeze_cmd(
            ctx.train_dir, ctx.cfg, ctx.config_path, ctx.eval_dir, ctx.workdir / "v2_shard_cache"
        )
        run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("session0_freeze.log"))
        _excl, man = verify_eval_freeze(ctx.train_dir, ctx.eval_dir, ctx.config_path)
        report["stages"]["freeze_eval"] = {"elapsed_s": round(time.monotonic() - t0, 2), "freeze_sha256": man["freeze_sha256"]}
    report["eval_freeze"] = {
        "dir": str(ctx.eval_dir),
        "freeze_sha256": man["freeze_sha256"],
        "counts": man.get("counts"),
        "frozen_config": man.get("frozen_config"),
        "frozen_config_sha256": sha256_file(ctx.config_path),
    }
    if (man.get("frozen_config") or {}).get("sha256") != report["eval_freeze"]["frozen_config_sha256"]:
        raise DriverError("frozen eval is not bound to the current pre-registered config hash")
    return man


def ensure_assets(ctx: Ctx, report: dict[str, Any], *, need_f5: bool, need_base: bool, need_sidecar: bool) -> None:
    stages = report["stages"]
    if need_f5:
        t0 = time.monotonic()
        stages["indicf5_source"] = ensure_git_repo(
            ctx.cfg["f5_source"]["repo"], ctx.cfg["f5_source"]["commit"], ctx.f5_dir, "IndicF5 source"
        )
        stages["indicf5_source"]["elapsed_s"] = round(time.monotonic() - t0, 2)
    if need_base:
        t0 = time.monotonic()
        base = ensure_base_model(ctx.base_dir, ctx.cfg, ctx.token)
        base["elapsed_s"] = round(time.monotonic() - t0, 2)
        report["base_model"] = base
    if need_sidecar:
        t0 = time.monotonic()
        sc = ensure_sidecar_script(ctx.sidecar_script, ctx.cfg)
        sc["elapsed_s"] = round(time.monotonic() - t0, 2)
        report["sidecar"] = sc


def ensure_v2_data(ctx: Ctx, report: dict[str, Any], freeze_man: dict[str, Any]) -> dict[str, Any]:
    config_sha = ctx.config_sha
    freeze_sha = freeze_man["freeze_sha256"]
    manifest_path = ctx.data_dir / "manifest.json"
    if manifest_path.is_file():
        man = verify_data_manifest(ctx.data_dir, config_sha=config_sha, freeze_sha=freeze_sha)
        log(f"v2 data already present + verified: data_sha256={man['data_sha256'][:16]}...")
        report["data"] = {
            "dir": str(ctx.data_dir), "data_sha256": man["data_sha256"],
            "counts": man.get("counts"), "stats": man.get("stats"), "reused": True,
        }
        return man
    force = False
    if ctx.data_dir.exists() and any(p.name != ".gitignore" for p in ctx.data_dir.iterdir()):
        log(f"WARN data dir {ctx.data_dir} has no manifest (interrupted/partial build); rebuilding with --force")
        force = True
    t0 = time.monotonic()
    cmd = build_data_cmd(ctx.train_dir, ctx.cfg, ctx.config_path, ctx.eval_dir, ctx.data_dir, force=force)
    run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("build_v2_data.log"))
    man = verify_data_manifest(ctx.data_dir, config_sha=config_sha, freeze_sha=freeze_sha)
    report["stages"]["build_v2_data"] = {"elapsed_s": round(time.monotonic() - t0, 2), "data_sha256": man["data_sha256"]}
    report["data"] = {
        "dir": str(ctx.data_dir), "data_sha256": man["data_sha256"],
        "counts": man.get("counts"), "stats": man.get("stats"), "reused": False,
    }
    log(
        f"v2 data built: rows={man.get('counts', {}).get('train_rows')} "
        f"hours={man.get('counts', {}).get('train_hours')} data_sha256={man['data_sha256'][:16]}..."
    )
    return man


def _max_minutes_for(ctx: Ctx, phase: str) -> float:
    override = ctx.args.max_minutes_pilot if phase == "pilot" else ctx.args.max_minutes_full
    if override is not None:
        if override <= 0:
            raise DriverError(f"--max-minutes-{phase} must be > 0")
        return float(override)
    return float(ctx.cfg["training"][phase]["max_minutes"])


def run_training_phase(ctx: Ctx, report: dict[str, Any], phase: str) -> tuple[dict[str, Any], int]:
    target = int(ctx.cfg["training"][phase]["max_steps"])
    summary_path = ctx.run_dir / "run_summary.json"
    if phase == "full":
        pilot_decision = load_json(ctx.workdir / "reports" / "dev_decision_pilot.json")
        if pilot_decision.get("verdict") != "continue_to_full_run":
            raise DriverError(
                f"pilot decision is {pilot_decision.get('verdict')!r}, not 'continue_to_full_run'; "
                "pre-registered stop rule keeps base and refuses the full run"
            )
    summary: dict[str, Any] | None = load_json(summary_path) if summary_path.is_file() else None
    start_expected: int | None = None
    if phase == "pilot":
        if summary is not None or (ctx.run_dir / "model_last.pt").exists():
            if summary is None:
                raise DriverError(f"{ctx.run_dir} has a checkpoint but no run_summary.json; use a fresh workdir")
            if int(summary.get("end_step", 0)) >= target:
                log(f"pilot already at step {summary['end_step']} >= {target}; reusing")
                check_train_summary("pilot", summary, start_step=0)
                report["training"]["pilot"] = _summary_brief(summary, summary_path)
                return summary, int(summary["end_step"])
            raise DriverError(
                f"pilot run already exists at step {summary.get('end_step')} < {target}; "
                "refusing to restart fresh over an existing checkpoint"
            )
        start_expected = 0
    else:
        if summary is None or not (ctx.run_dir / "model_last.pt").is_file():
            raise DriverError(f"full run needs pilot checkpoint + run_summary.json in {ctx.run_dir}")
        start_expected = int(summary["end_step"])
        if start_expected <= 0:
            raise DriverError("pilot checkpoint has end_step <= 0; nothing to resume")
        if start_expected >= target:
            log(f"full run already at step {start_expected} >= {target}; reusing")
            check_train_summary("full", summary, start_step=int(summary.get("start_step", 0)))
            report["training"]["full"] = _summary_brief(summary, summary_path)
            return summary, int(summary["end_step"])

    t0 = time.monotonic()
    cmd = build_train_cmd(
        ctx.train_dir, ctx.cfg, f5_src=ctx.f5_dir, data_dir=ctx.data_dir, run_dir=ctx.run_dir,
        base_dir=ctx.base_dir, phase=phase, max_minutes=_max_minutes_for(ctx, phase),
    )
    log_path = ctx.log_path(f"train_{phase}.log")
    run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=log_path)
    summary = load_json(summary_path)
    check_train_summary(phase, summary, start_step=start_expected)
    elapsed = round(time.monotonic() - t0, 2)
    brief = _summary_brief(summary, summary_path)
    brief["elapsed_s"] = elapsed
    report["training"][phase] = brief
    log(f"{phase} phase done: step {summary['start_step']}->{summary['end_step']} log={log_path}")
    return summary, int(summary["end_step"])


def _summary_brief(summary: dict[str, Any], path: pathlib.Path) -> dict[str, Any]:
    keep = (
        "status", "stop_reason", "start_step", "end_step", "new_steps", "max_steps", "schedule_steps",
        "invocation_elapsed_s", "cumulative_train_elapsed_s", "sec_per_step", "peak_vram_alloc_gb",
        "peak_vram_reserved_gb", "first_step_loss", "last_step_loss", "nonfinite_losses",
        "amp_skipped_steps", "skipped_large_batches", "amp", "grad_checkpointing", "ema", "device",
        "gpu_name", "total_vram_gb", "data",
    )
    out = {k: summary.get(k) for k in keep if k in summary}
    out["summary_path"] = str(path)
    out["loss_count"] = len(summary.get("losses") or [])
    return out


def run_dev_pipeline(
    ctx: Ctx, report: dict[str, Any], *, phase: str, end_step: int, base_info: dict[str, Any]
) -> dict[str, Any]:
    probes_path = ctx.data_dir / "dev" / "dev_probes.json"
    expected_ids = read_probe_ids(probes_path)
    summary_path = ctx.run_dir / "run_summary.json"
    available = parse_checkpoint_steps(ctx.run_dir, end_step=end_step)
    grid = [int(x) for x in ctx.cfg["training"]["dev_eval_steps"]]
    steps = select_dev_eval_steps(grid, available, end_step)
    # Restored snapshots keep only model_last.pt, but keep all dev outputs and
    # export manifests. Recover grid steps whose dev outputs + manifests are
    # already complete so a rerun cannot silently shrink the evaluation grid.
    for s in sorted(set(grid) | {int(end_step)}):
        tag = ckpt_tag(s)
        if int(s) > int(end_step) or s in steps:
            continue
        dev_done = synth_complete(ctx.dev_outputs / tag, expected_ids)
        manifest_path = ctx.exports_dir / tag / "export_manifest.json"
        if dev_done and manifest_path.is_file():
            steps.append(s)
        elif verify_existing_export(ctx.exports_dir / tag, weights="ema") is not None:
            # Handoff snapshot restored EMA export weights (no full checkpoint):
            # recover the grid step and synthesize dev outputs from the export.
            steps.append(s)
    steps = sorted(set(steps))
    if not steps:
        raise DriverError("no dev evaluation checkpoint steps available")
    tags = ["base"] + [ckpt_tag(s) for s in steps]
    model_dirs: dict[str, pathlib.Path] = {"base": ctx.base_dir}
    export_manifests: dict[str, Any] = {}
    for s in steps:
        tag = ckpt_tag(s)
        outdir = ctx.dev_outputs / tag
        restored_manifest = ctx.exports_dir / tag / "export_manifest.json"
        verified_existing = verify_existing_export(ctx.exports_dir / tag, weights="ema")
        manifest_only = None
        if synth_complete(outdir, expected_ids) and restored_manifest.is_file():
            # Dev outputs already exist (restored snapshot or earlier session):
            # no model weights are needed for synthesis; use the recorded manifest.
            try:
                manifest_only = load_json(restored_manifest)
            except Exception:
                manifest_only = None
        if manifest_only is not None:
            m = manifest_only
            log(f"dev synth already complete for {tag}; keeping recorded export manifest")
        elif verified_existing is not None:
            # Handoff EMA export that survives without the full checkpoint, or an
            # existing verified export matching the available checkpoint.
            m = verified_existing
            log(f"reuse hash-verified export {tag} (step {m.get('checkpoint_step')})")
        else:
            if s not in available:
                raise DriverError(
                    f"dev synth/export missing for checkpoint {s} and no verified restored export/checkpoint; "
                    "rerun session 1/2 to regenerate"
                )
            m = export_if_needed(
                ctx.train_dir, checkpoint=available[s], base_dir=ctx.base_dir,
                out_dir=ctx.exports_dir / tag, log_path=ctx.log_path(f"export_{tag}.log"),
                env=ctx.env, weights="ema",
            )
        model_dirs[tag] = ctx.exports_dir / tag
        export_manifests[tag] = {
            "checkpoint": str(available[s]) if s in available else None,
            "checkpoint_step": m.get("checkpoint_step"),
            "output_safetensors_sha256": m.get("output_safetensors_sha256"),
            "weights_source": m.get("weights_source"),
        }

    dv = ctx.cfg["dev"]
    for tag in tags:
        outdir = ctx.dev_outputs / tag
        if synth_complete(outdir, expected_ids):
            log(f"dev synth already complete: {tag} ({len(expected_ids)} probes)")
            continue
        t0 = time.monotonic()
        sc_log = ctx.log_path(f"sidecar_dev_{phase}_{tag}.log")
        with start_sidecar(
            ctx.sidecar_script, model_dirs[tag], token=ctx.token, log_path=sc_log,
            port=ctx.args.port or None, require_cuda=True,
        ) as sidecar:
            cmd = build_synth_cmd(
                ctx.train_dir, port=sidecar.port, tag=tag, probes=probes_path, eval_dir=ctx.data_dir,
                outputs_dir=ctx.dev_outputs, steps=int(dv["steps"]), seed=int(dv["seed"]),
                retries=int(dv.get("retries", 1)), timeout=float(dv.get("timeout", 600.0)),
                frozen_config=None,
            )
            run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"synth_dev_{phase}_{tag}.log"))
        if not synth_complete(outdir, expected_ids):
            raise DriverError(f"dev synth incomplete after run: {outdir}")
        report.setdefault("dev_synth", {})[tag] = round(time.monotonic() - t0, 2)

    grade_out = ctx.workdir / "reports" / f"dev_grade_{phase}.json"
    grade_models: list[str] | None = None
    if grade_out.is_file():
        try:
            old = load_json(grade_out)
            if set((old.get("models") or {}).keys()) == set(tags):
                grade_models = tags
                log(f"dev grade already complete for models={tags}; reusing {grade_out.name}")
        except Exception:
            grade_models = None
    if grade_models is None:
        t0 = time.monotonic()
        cmd = build_dev_grade_cmd(
            ctx.train_dir, ctx.cfg, probes=probes_path, outputs_dir=ctx.dev_outputs,
            models=tags, out=grade_out,
        )
        run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"dev_grade_{phase}.log"))
        report["stages"][f"dev_grade_{phase}"] = {"elapsed_s": round(time.monotonic() - t0, 2)}

    mode = "pilot" if phase == "pilot" else "selection"
    decision_out = ctx.workdir / "reports" / ("dev_decision_pilot.json" if phase == "pilot" else "dev_decision_selection.json")
    run_cmd(
        build_dev_select_cmd(ctx.train_dir, report=grade_out, out=decision_out, mode=mode),
        env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"dev_select_{phase}.log"),
    )
    decision = load_json(decision_out)
    grade_report = load_json(grade_out)
    brief_models = {
        m: {"summary": ((grade_report.get("models") or {}).get(m) or {}).get("summary")}
        for m in tags
    }
    report["decisions"][mode] = {
        "grade_report": str(grade_out),
        "decision_path": str(decision_out),
        "tags": tags,
        "steps": steps,
        "end_step": end_step,
        "verdict": decision.get("verdict"),
        "selected_model": decision.get("selected_model"),
        "pilot_signal_any": decision.get("pilot_signal_any"),
        "ranked_eligible": decision.get("ranked_eligible"),
        "candidates": {
            k: {"eligible": v.get("eligible"), "pilot_signal": v.get("pilot_signal"), "reasons": v.get("reasons")}
            for k, v in (decision.get("candidates") or {}).items()
        },
        "model_summaries": brief_models,
        "exports": export_manifests,
    }
    log(
        f"dev {mode} decision: verdict={decision.get('verdict')} "
        f"selected={decision.get('selected_model')} pilot_signal_any={decision.get('pilot_signal_any')}"
    )
    return {"grade_report": grade_out, "decision": decision, "decision_path": decision_out, "tags": tags, "steps": steps}


# --------------------------------------------------------------------------- #
# Sessions
# --------------------------------------------------------------------------- #

def session0(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    man = ensure_frozen_eval(ctx, report)
    report["status"] = "ok"
    report["next"] = "Session 1 (T4): python train/v2_colab_driver.py --session 1"
    report_save(ctx, report)
    return {"freeze_sha256": man["freeze_sha256"], "counts": man.get("counts")}


def session1(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    freeze_man = ensure_frozen_eval(ctx, report)
    report_save(ctx, report)
    ensure_assets(ctx, report, need_f5=True, need_base=True, need_sidecar=True)
    report_save(ctx, report)
    data_man = ensure_v2_data(ctx, report, freeze_man)
    report_save(ctx, report)
    pilot_summary, pilot_end = run_training_phase(ctx, report, "pilot")
    report_save(ctx, report)
    dev = run_dev_pipeline(ctx, report, phase="pilot", end_step=pilot_end, base_info=report["base_model"])
    decision = dev["decision"]
    report["status"] = "ok"
    report["pilot_end_step"] = pilot_end
    if decision.get("verdict") == "continue_to_full_run":
        report["next"] = "Session 2 (T4): python train/v2_colab_driver.py --session 2 --restore-from <snapshot zip if new runtime>"
    else:
        report["next"] = "Pre-registered pilot stop rule: keep IndicF5 base serving default; do not run session 2."
    report_save(ctx, report)
    return {
        "pilot_end_step": pilot_end,
        "pilot_verdict": decision.get("verdict"),
        "data_sha256": data_man["data_sha256"],
        "freeze_sha256": freeze_man["freeze_sha256"],
    }


def session2(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    freeze_man = ensure_frozen_eval(ctx, report)
    pilot_decision_path = ctx.workdir / "reports" / "dev_decision_pilot.json"
    if not pilot_decision_path.is_file():
        raise DriverError(f"pilot decision missing: {pilot_decision_path}; run session 1 first")
    pilot_decision = load_json(pilot_decision_path)
    if pilot_decision.get("verdict") != "continue_to_full_run":
        raise DriverError(
            f"pilot verdict is {pilot_decision.get('verdict')!r}; pre-registered stop rule forbids session 2"
        )
    report["pilot_decision_verdict"] = pilot_decision.get("verdict")
    report_save(ctx, report)
    ensure_assets(ctx, report, need_f5=True, need_base=True, need_sidecar=True)
    report_save(ctx, report)
    data_man = ensure_v2_data(ctx, report, freeze_man)
    pilot_report_path = ctx.workdir / "reports" / "session1_report.json"
    if pilot_report_path.is_file():
        expected_sha = (load_json(pilot_report_path).get("data") or {}).get("data_sha256")
        if expected_sha and expected_sha != data_man["data_sha256"]:
            raise DriverError(
                f"rebuilt data sha256 {data_man['data_sha256']} != pilot data sha256 {expected_sha}; "
                "refusing to resume against different train order"
            )
    report_save(ctx, report)
    full_summary, full_end = run_training_phase(ctx, report, "full")
    report_save(ctx, report)
    full_target = int(ctx.cfg["training"]["full"]["max_steps"])
    if full_end < full_target:
        # Before the snapshot: export EMA weights for grid checkpoints that do
        # not yet have complete dev outputs, so a time-capped full run can be
        # resumed on a fresh runtime without snapshotting multi-GB full
        # optimizer checkpoints. Handoff exports are hash-verified on restore.
        expected_ids = read_probe_ids(ctx.data_dir / "dev" / "dev_probes.json")
        grid = [int(x) for x in ctx.cfg["training"]["dev_eval_steps"]]
        available = parse_checkpoint_steps(ctx.run_dir, end_step=full_end)
        handoff_tags: list[str] = []
        for s in sorted(set(grid)):
            if s > full_end:
                continue
            tag = ckpt_tag(s)
            if verify_existing_export(ctx.exports_dir / tag, weights="ema") is None:
                if s in available:
                    export_if_needed(
                        ctx.train_dir, checkpoint=available[s], base_dir=ctx.base_dir,
                        out_dir=ctx.exports_dir / tag, log_path=ctx.log_path(f"export_handoff_{tag}.log"),
                        env=ctx.env, weights="ema",
                    )
                elif synth_complete(ctx.dev_outputs / tag, expected_ids):
                    log(
                        f"WARN grid step {s} has restored dev outputs but no export weights; "
                        "selection of this step would fail on a fresh runtime"
                    )
                else:
                    raise DriverError(
                        f"full run stopped at step {full_end} but grid step {s} has no checkpoint, "
                        "no verified export and no complete dev outputs; cannot create a safe handoff"
                    )
            if verify_existing_export(ctx.exports_dir / tag, weights="ema") is not None:
                handoff_tags.append(tag)
        atomic_write_json(
            ctx.workdir / "reports" / "handoff_exports.json",
            {"tags": handoff_tags, "full_end_step": full_end, "full_target_steps": full_target},
        )
        report["full_end_step"] = full_end
        report["handoff_exports"] = handoff_tags
        report["next"] = (
            f"Full run reached step {full_end} < pre-registered {full_target} (T4 time cap). "
            "Selection/frozen eval are NOT allowed yet: rerun --session 2 with this snapshot (same runtime or "
            "--restore-from new snapshot zip) to resume to the scheduled step."
        )
        report_save(ctx, report)
        log(report["next"])
        return {
            "report_status": "needs_resume",
            "full_end_step": full_end,
            "full_target_steps": full_target,
            "handoff_exports": handoff_tags,
            "selection_verdict": None,
            "selected_model": None,
            "selected_export": None,
        }
    dev = run_dev_pipeline(ctx, report, phase="full", end_step=full_end, base_info=report["base_model"])
    selection = dev["decision"]
    report["full_end_step"] = full_end
    report["status"] = "ok"
    selected = selection.get("selected_model")
    report["selected_export"] = None
    if selection.get("verdict") == "promote_candidate" and selected:
        selected_steps = [s for s in dev["steps"] if ckpt_tag(s) == str(selected)]
        if not selected_steps:
            raise DriverError(f"selected model tag not in dev grid: {selected!r}")
        sel_step = selected_steps[0]
        export_dir = ctx.exports_dir / str(selected)
        export_manifest_path = export_dir / "export_manifest.json"
        export_model_path = export_dir / "model.safetensors"
        m = None
        if export_manifest_path.is_file() and export_model_path.is_file():
            try:
                existing = load_json(export_manifest_path)
                if sha256_file(export_model_path) == existing.get("output_safetensors_sha256"):
                    m = existing
                    log(f"reuse verified selected export {selected}")
            except Exception:
                m = None
        if m is None:
            available = parse_checkpoint_steps(ctx.run_dir, end_step=full_end)
            if sel_step not in available:
                raise DriverError(
                    f"selected checkpoint step {sel_step} missing from {ctx.run_dir} and no verified restored export"
                )
            m = export_if_needed(
                ctx.train_dir, checkpoint=available[sel_step], base_dir=ctx.base_dir,
                out_dir=export_dir, log_path=ctx.log_path(f"export_selected_{selected}.log"),
                env=ctx.env, weights="ema",
            )
        report["selected_export"] = {
            "tag": selected, "dir": str(export_dir),
            "output_safetensors_sha256": m.get("output_safetensors_sha256"),
            "checkpoint_step": m.get("checkpoint_step"), "weights_source": m.get("weights_source"),
        }
        report["next"] = "Session 3 (T4): python train/v2_colab_driver.py --session 3 --restore-from <snapshot zip if new runtime>"
    else:
        report["next"] = "Dev selection kept IndicF5 base; pre-registered rule: do not run frozen eval or promote a candidate."
    # Selection is final for this run; handoff intermediate exports are no longer
    # needed in later snapshots (snapshot plan then includes only the selected export).
    handoff_path = ctx.workdir / "reports" / "handoff_exports.json"
    if handoff_path.is_file():
        handoff_path.unlink()
    report_save(ctx, report)
    return {
        "full_end_step": full_end,
        "selection_verdict": selection.get("verdict"),
        "selected_model": selected,
        "selected_export": report.get("selected_export"),
    }


def _gate_brief(report_obj: dict[str, Any]) -> dict[str, Any]:
    g = report_obj.get("gates") or {}
    return {
        "verdict": g.get("verdict"),
        "passed": g.get("passed"),
        "failed": g.get("failed"),
        "checks": g.get("checks"),
        "asr_unsupported_languages": report_obj.get("asr_unsupported_langs"),
    }


def session3(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    freeze_man = ensure_frozen_eval(ctx, report)
    decision_path = ctx.workdir / "reports" / "dev_decision_selection.json"
    if not decision_path.is_file():
        raise DriverError(f"selection decision missing: {decision_path}; run session 2 first")
    selection = load_json(decision_path)
    selected = selection.get("selected_model")
    if selection.get("verdict") != "promote_candidate" or not selected:
        raise DriverError(
            f"selection verdict is {selection.get('verdict')!r}; no locked candidate to evaluate on frozen probes"
        )
    ensure_assets(ctx, report, need_f5=False, need_base=True, need_sidecar=True)
    export_dir = ctx.exports_dir / str(selected)
    manifest_path = export_dir / "export_manifest.json"
    model_path = export_dir / "model.safetensors"
    if not manifest_path.is_file() or not model_path.is_file():
        raise DriverError(f"selected export missing: {export_dir}")
    export_manifest = load_json(manifest_path)
    if sha256_file(model_path) != export_manifest.get("output_safetensors_sha256"):
        raise DriverError(f"selected export hash mismatch: {export_dir}")
    report["candidate"] = {
        "label": ctx.cfg["candidate_label"],
        "selected_model": str(selected),
        "export_dir": str(export_dir),
        "export_manifest": export_manifest,
        "checkpoint_step": export_manifest.get("checkpoint_step"),
    }
    report_save(ctx, report)

    fresh_probes = ctx.eval_dir / "probes.json"
    spot_probes = ctx.eval_dir / "spotcheck_probes.json"
    fresh_ids = read_probe_ids(fresh_probes)
    spot_ids = read_probe_ids(spot_probes)
    ev = ctx.cfg["eval"]
    model_dirs = {"base": ctx.base_dir, "candidate": export_dir}
    for tag, model_dir in model_dirs.items():
        need_fresh = not synth_complete(ctx.eval_outputs_fresh / tag, fresh_ids)
        need_spot = not synth_complete(ctx.eval_outputs_spot / tag, spot_ids)
        if not (need_fresh or need_spot):
            log(f"frozen synth already complete: {tag} fresh={len(fresh_ids)} spotcheck={len(spot_ids)}")
            continue
        t0 = time.monotonic()
        with start_sidecar(
            ctx.sidecar_script, model_dir, token=ctx.token,
            log_path=ctx.log_path(f"sidecar_frozen_{tag}.log"),
            port=ctx.args.port or None, require_cuda=True,
        ) as sidecar:
            if need_fresh:
                cmd = build_synth_cmd(
                    ctx.train_dir, port=sidecar.port, tag=tag, probes=fresh_probes, eval_dir=ctx.eval_dir,
                    outputs_dir=ctx.eval_outputs_fresh, steps=int(ev["steps"]), seed=int(ev["seed"]),
                    retries=int(ev.get("retries", 1)), timeout=float(ev.get("timeout", 600.0)),
                    frozen_config=ctx.config_path,
                )
                run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"synth_frozen_fresh_{tag}.log"))
            if need_spot:
                cmd = build_synth_cmd(
                    ctx.train_dir, port=sidecar.port, tag=tag, probes=spot_probes, eval_dir=ctx.eval_dir,
                    outputs_dir=ctx.eval_outputs_spot, steps=int(ev["steps"]), seed=int(ev["seed"]),
                    retries=int(ev.get("retries", 1)), timeout=float(ev.get("timeout", 600.0)),
                    frozen_config=ctx.config_path,
                )
                run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"synth_frozen_spot_{tag}.log"))
        if not synth_complete(ctx.eval_outputs_fresh / tag, fresh_ids):
            raise DriverError(f"frozen fresh synth incomplete for {tag}")
        if not synth_complete(ctx.eval_outputs_spot / tag, spot_ids):
            raise DriverError(f"frozen spotcheck synth incomplete for {tag}")
        report.setdefault("frozen_synth_s", {})[tag] = round(time.monotonic() - t0, 2)
        report_save(ctx, report)

    fresh_report_path = ctx.workdir / "reports" / "frozen_fresh_grade.json"
    spot_report_path = ctx.workdir / "reports" / "frozen_spotcheck_grade.json"
    t0 = time.monotonic()
    run_cmd(
        build_frozen_grade_cmd(
            ctx.train_dir, ctx.cfg, eval_dir=ctx.eval_dir, config_path=ctx.config_path,
            probes=fresh_probes, outputs_dir=ctx.eval_outputs_fresh, kind="fresh", out=fresh_report_path,
        ),
        env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("grade_frozen_fresh.log"), allowed=(0, 2),
    )
    run_cmd(
        build_frozen_grade_cmd(
            ctx.train_dir, ctx.cfg, eval_dir=ctx.eval_dir, config_path=ctx.config_path,
            probes=spot_probes, outputs_dir=ctx.eval_outputs_spot, kind="spotcheck", out=spot_report_path,
        ),
        env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("grade_frozen_spotcheck.log"), allowed=(0, 2),
    )
    report["stages"]["frozen_grade"] = {"elapsed_s": round(time.monotonic() - t0, 2)}
    fresh_report = load_json(fresh_report_path)
    spot_report = load_json(spot_report_path)
    for label, rep in (("fresh", fresh_report), ("spotcheck", spot_report)):
        if rep.get("freeze_sha256") != freeze_man["freeze_sha256"]:
            raise DriverError(
                f"{label} grade report freeze_sha256 {rep.get('freeze_sha256')} != "
                f"frozen eval {freeze_man['freeze_sha256']}"
            )
    fresh_gate = _gate_brief(fresh_report)
    spot_gate = _gate_brief(spot_report)
    report["gates"] = {"fresh": fresh_gate, "spotcheck": spot_gate}
    asr_gates_passed = bool(fresh_gate.get("passed")) and bool(spot_gate.get("passed"))

    kit_dir = ctx.workdir / "listener_kit_v2"
    kit_info: dict[str, Any] | None = None
    if asr_gates_passed:
        if (kit_dir / "build_report.json").is_file() and (kit_dir / "ab_answer_key.json").is_file():
            kit_info = {"dir": str(kit_dir), "reused": True}
            log(f"blind listener kit already built: {kit_dir}")
        elif kit_dir.exists() and any(p.name != ".gitignore" for p in kit_dir.iterdir()):
            raise DriverError(f"listener kit dir exists but is incomplete: {kit_dir}; inspect/remove it before rerun")
        else:
            t0 = time.monotonic()
            ev_cfg = ctx.cfg["eval"]
            cmd = build_kit_cmd(
                ctx.train_dir, eval_dir=ctx.eval_dir, config_path=ctx.config_path, probes=fresh_probes,
                base_dir=ctx.eval_outputs_fresh / "base", cand_dir=ctx.eval_outputs_fresh / "candidate",
                out_dir=kit_dir, arm_b_label=ctx.cfg["candidate_label"],
                kinds=ev_cfg["kit_kinds"], title=ev_cfg["kit_title"], salt=ev_cfg["kit_salt"],
            )
            run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("listener_kit_build.log"))
            report["stages"]["listener_kit"] = {"elapsed_s": round(time.monotonic() - t0, 2)}
            if not (kit_dir / "build_report.json").is_file() or not (kit_dir / "ab_answer_key.json").is_file():
                raise DriverError(f"listener kit outputs missing after build: {kit_dir}")
            kit_info = {"dir": str(kit_dir), "reused": False}
            br = load_json(kit_dir / "build_report.json")
            kit_info.update({"items_built": br.get("items_built"), "clone_items": br.get("clone_items"), "style_items": br.get("style_items")})

    blockers = [
        "Native-listener non-inferiority gate is pending: >=2 native Malayalam listeners must fill the blank sheets; no ratings exist yet.",
        "Weight release requires written AI4Bharat confirmation of IndicF5 weight provenance/derivative rights (official base is gated MIT; upstream trainer has no license file).",
        "Datasets ai4bharat/Rasa and ai4bharat/indicvoices_r are CC-BY-4.0; attribution required. Training audio/weights must not be redistributed before clearance.",
        "Odia (or) ASR/script retention was not graded because Whisper medium lacks Odia; audio health only.",
    ]
    if not asr_gates_passed:
        verdict = "asr_gates_failed_keep_base"
    else:
        verdict = "asr_gates_passed_pending_native_listener_ratings"
    final = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "candidate_label": ctx.cfg["candidate_label"],
        "built_on": "IndicF5 / Indic-Mio (AI4Bharat/IndicF5); not trained from scratch",
        "candidate": report["candidate"],
        "config_sha256": ctx.config_sha,
        "freeze_sha256": freeze_man["freeze_sha256"],
        "fresh_gates": fresh_gate,
        "spotcheck_gates": spot_gate,
        "asr_gates_passed": asr_gates_passed,
        "listener_kit": kit_info,
        "listener_gate": "pending_native_ratings" if kit_info else "not_started_asr_gate_failed",
        "release_ready": False,
        "verdict": verdict,
        "blockers": blockers,
        "reports": {
            "fresh_grade": str(fresh_report_path),
            "spotcheck_grade": str(spot_report_path),
            "session3_report": str(ctx.workdir / "reports" / "session3_report.json"),
        },
    }
    atomic_write_json(ctx.workdir / "reports" / "final_verdict.json", final)
    report["final_verdict"] = {
        "verdict": verdict, "asr_gates_passed": asr_gates_passed,
        "listener_gate": final["listener_gate"], "release_ready": False,
        "final_verdict_path": str(ctx.workdir / "reports" / "final_verdict.json"),
    }
    report["status"] = "ok"
    report["next"] = (
        "Have >=2 native Malayalam listeners fill listener_kit_v2 sheets, analyze ratings, then review RELEASE_READINESS.md. "
        "Release remains blocked on listener gate + AI4Bharat weight clearance."
    )
    report_save(ctx, report)
    return report["final_verdict"]


# --------------------------------------------------------------------------- #
# Dry-run, self-test, CLI
# --------------------------------------------------------------------------- #

def dry_run_plan(ctx: Ctx, session: int) -> dict[str, Any]:
    plan = {
        "dry_run": True,
        "session": session,
        "config": str(ctx.config_path),
        "config_sha256": ctx.config_sha,
        "workdir": str(ctx.workdir),
        "candidate_label": ctx.cfg["candidate_label"],
        "install": "skipped" if ctx.args.skip_install else "pip install -r train/requirements-v2.txt (no torch/torchaudio pins)",
        "actions": [],
        "note": "Dry run performs no downloads, installs, GPU work, trace, upload, or writes.",
    }
    if session == 0:
        plan["actions"] = [
            "verify frozen config pins",
            "freeze eval if workdir/eval_frozen/freeze_manifest.json missing (refuse overwrite otherwise)",
            "verify frozen eval + config binding",
            "write reports/session0_report.json + snapshot zip",
        ]
    elif session == 1:
        plan["actions"] = [
            "verify frozen config pins + existing frozen eval binding",
            "install requirements, preflight imports + CUDA",
            "clone pinned IndicF5 source, verify pinned base hashes, fetch pinned sidecar script",
            "build bounded v2 data with config-exclusions + audit (or reuse verified data)",
            f"train fresh pilot: max_steps={ctx.cfg['training']['pilot']['max_steps']} schedule_steps={ctx.cfg['training']['schedule_steps']} lr={ctx.cfg['training']['lr']}",
            f"dev-synthesize + grade + pilot-select base and checkpoints at grid {ctx.cfg['training']['dev_eval_steps']} (<= end step + last)",
            "write reports/session1_report.json + snapshot zip",
        ]
    elif session == 2:
        plan["actions"] = [
            "require pilot verdict continue_to_full_run",
            "verify pins + frozen eval; rebuild data if missing and require identical data_sha256",
            "resume training to max_steps=" + str(ctx.cfg["training"]["full"]["max_steps"]),
            "dev-synthesize + grade + composite-select on pre-registered checkpoint grid",
            "export selected EMA candidate (only if verdict promote_candidate)",
            "write reports/session2_report.json + snapshot zip including selected export",
        ]
    else:
        plan["actions"] = [
            "require dev selection verdict promote_candidate + selected export",
            "synthesize base + candidate on frozen Malayalam probes and other-10-language spotcheck",
            "grade fresh + spotcheck gates (paired bootstrap; Odia ASR unaudited)",
            "build blind listener kit only if ASR gates pass",
            "write reports/final_verdict.json (listener ratings + AI4Bharat clearance still required) + snapshot zip",
        ]
    return plan


def self_test() -> int:
    import tempfile

    # 1) redaction never leaks token
    red = redact_args({"token": "hf_SECRET", "hf_token": "x", "workdir": "/w"})
    assert "hf_SECRET" not in json.dumps(red) and red["workdir"] == "/w"

    with tempfile.TemporaryDirectory(prefix="v2_driver_selftest_") as td:
        root = pathlib.Path(td)
        train = root / "train"
        train.mkdir()
        (train / "a.py").write_text("print('a')\n", encoding="utf-8")
        cfg = {
            "schema_version": 1, "seed": 20261226, "candidate_label": "x",
            "base_model": {}, "f5_source": {}, "sidecar": {}, "freeze": {}, "data": {},
            "dev": {}, "eval": {"kit_kinds": "style,clone", "kit_salt": "s", "kit_title": "t"},
            "training": {
                "seed": 20261226, "schedule_steps": 1000, "save_every": 250, "amp": "bf16",
                "sample_batch_size": 2, "grad_accum": 2, "max_duration": 10.0, "min_duration": 0.4,
                "lr": 1e-5, "warmup_steps": 100, "min_lr_ratio": 0.1, "max_grad_norm": 1.0,
                "grad_checkpointing": True, "ema": True,
                "pilot": {"max_steps": 500, "schedule_steps": 1000, "max_minutes": 1},
                "full": {"max_steps": 1000, "schedule_steps": 1000, "max_minutes": 1},
                "dev_eval_steps": [500, 1000],
            },
            "frozen_files_sha256": {"train/a.py": sha256_file(train / "a.py")},
        }
        validate_config(cfg)
        try:
            verify_config_pins(cfg, root, train)
        except DriverError as exc:
            assert "does not pin the driver" in str(exc)
        else:
            raise AssertionError("config without driver pin should fail")
        (train / "v2_colab_driver.py").write_text("# driver\n", encoding="utf-8")
        cfg["frozen_files_sha256"]["train/v2_colab_driver.py"] = sha256_file(train / "v2_colab_driver.py")
        assert verify_config_pins(cfg, root, train)["verified_files"] == 2
        (train / "a.py").write_text("tampered\n", encoding="utf-8")
        try:
            verify_config_pins(cfg, root, train)
        except DriverError as exc:
            assert "pin mismatch" in str(exc)
        else:
            raise AssertionError("tampered pinned file should fail")

        # 2) config consistency rejects schedule drift
        bad = json.loads(json.dumps(cfg))
        bad["training"]["pilot"]["schedule_steps"] = 500
        try:
            validate_config(bad)
        except DriverError as exc:
            assert "schedule_steps" in str(exc)
        else:
            raise AssertionError("schedule drift should fail")

        # 3) checkpoints + dev grid
        run = root / "run"
        run.mkdir()
        for s in (250, 500, 750):
            (run / f"model_{s}.pt").write_bytes(b"x")
        (run / "model_last.pt").write_bytes(b"x")
        avail = parse_checkpoint_steps(run, end_step=620)
        assert sorted(avail) == [250, 500, 620, 750] and avail[620].name == "model_last.pt", avail
        chosen = select_dev_eval_steps([500, 1000, 1500], avail, 620)
        assert chosen == [500, 620], chosen
        assert select_dev_eval_steps([500, 1000], parse_checkpoint_steps(run, 1000), 1000) == [500, 1000]

        # 4) train command pre-registration flags
        cmd = build_train_cmd(
            train, cfg, f5_src=root / "f5", data_dir=root / "data", run_dir=run,
            base_dir=root / "base", phase="pilot", max_minutes=12.0,
        )
        joined = " ".join(str(x) for x in cmd)
        for needle in ("--init-safetensors", "--schedule-steps 1000", "--max-steps 500", "--max-minutes 12.0", "--ema", "--amp bf16"):
            assert needle in joined, (needle, joined)
        cmd_full = " ".join(str(x) for x in build_train_cmd(
            train, cfg, f5_src=root / "f5", data_dir=root / "data", run_dir=run,
            base_dir=root / "base", phase="full", max_minutes=None,
        ))
        assert "--resume" in cmd_full and "--init-safetensors" not in cmd_full

        # 4b) kit builder points at repo-root eval_indic_mio/make_ab_sheet.py
        kit_cmd = build_kit_cmd(
            train, eval_dir=root / "eval", config_path=root / "cfg.json", probes=root / "p.json",
            base_dir=root / "out" / "base", cand_dir=root / "out" / "cand", out_dir=root / "kit",
            arm_b_label="cand", kinds="style,clone", title="t", salt="s",
        )
        kit_idx = kit_cmd.index("--make-ab-script")
        assert pathlib.Path(kit_cmd[kit_idx + 1]) == root / "eval_indic_mio" / "make_ab_sheet.py", kit_cmd
        assert kit_cmd[kit_cmd.index("--kinds") + 1] == "style,clone", kit_cmd
        # 4c) config validation requires kit title/salt/kinds
        no_kit = json.loads(json.dumps(cfg))
        no_kit["eval"].pop("kit_salt")
        try:
            validate_config(no_kit)
        except DriverError as exc:
            assert "kit_salt" in str(exc)
        else:
            raise AssertionError("missing eval.kit_salt should fail")

        # 5) synth completeness
        out = root / "out"
        out.mkdir()
        ids = ["p1", "p2"]
        for pid in ids:
            (out / f"{pid}.wav").write_bytes(b"0" * 2000)
            (out / f"{pid}.json").write_text("{}", encoding="utf-8")
        assert not synth_complete(out, ids)
        atomic_write_json(out / "synth_report.json", {"total": 2, "done": 2, "skipped_existing": 0, "failed": 0})
        assert synth_complete(out, ids)
        atomic_write_json(out / "synth_report.json", {"total": 2, "done": 1, "skipped_existing": 0, "failed": 1})
        assert not synth_complete(out, ids)

        # 6) snapshot roundtrip + unsafe zip rejection
        wd = root / "wd"
        (wd / "reports").mkdir(parents=True)
        (wd / "reports" / "r.txt").write_text("hello", encoding="utf-8")
        snap = create_snapshot(wd, 0)
        assert snap["files"] == 1 and snap["zip_bytes"] > 0
        wd2 = root / "wd2"
        res = restore_snapshot(pathlib.Path(snap["path"]), wd2)
        assert res["files"] == 1 and (wd2 / "reports" / "r.txt").read_text(encoding="utf-8") == "hello"
        evil = root / "evil.zip"
        with zipfile.ZipFile(evil, "w") as zf:
            zf.writestr("../escape.txt", "boom")
        try:
            restore_snapshot(evil, root / "wd3")
        except DriverError as exc:
            assert "unsafe path" in str(exc)
        else:
            raise AssertionError("path traversal snapshot should fail")

        # 6b) handoff exports: session 1 and handoff snapshots carry export weights
        ex = wd / "exports" / "ckpt_step_500"
        ex.mkdir(parents=True)
        (ex / "model.safetensors").write_bytes(b"weights")
        atomic_write_json(ex / "export_manifest.json", {
            "output_safetensors_sha256": sha256_file(ex / "model.safetensors"),
            "weights_source": "ema_model_state_dict", "checkpoint_step": 500,
        })
        assert verify_existing_export(ex) is not None
        assert verify_existing_export(ex, weights="model") is None
        def _rel_plan(p: pathlib.Path) -> str:
            return str(p.relative_to(wd.resolve())).replace("\\", "/")
        plan1 = [_rel_plan(p) for p in snapshot_plan(wd, 1)]
        assert "exports/ckpt_step_500/model.safetensors" in plan1, plan1
        plan0 = [_rel_plan(p) for p in snapshot_plan(wd, 0)]
        assert "exports/ckpt_step_500/model.safetensors" not in plan0, plan0
        (wd / "reports" / "handoff_exports.json").write_text(json.dumps({"tags": ["ckpt_step_500"]}), encoding="utf-8")
        plan2 = [_rel_plan(p) for p in snapshot_plan(wd, 2)]
        assert "exports/ckpt_step_500/model.safetensors" in plan2, plan2

        # 7) training gate rejects non-finite / missing losses
        summ = {
            "status": "ok", "stop_reason": "max_steps", "start_step": 0, "end_step": 2,
            "new_steps": 2, "losses": [1.0, 0.9], "nonfinite_losses": 0,
            "amp_skipped_steps": 0, "skipped_large_batches": 0,
        }
        check_train_summary("pilot", summ, start_step=0)
        bad_summ = dict(summ, nonfinite_losses=1)
        try:
            check_train_summary("pilot", bad_summ, start_step=0)
        except DriverError as exc:
            assert "nonfinite_losses" in str(exc)
        else:
            raise AssertionError("nonfinite summary should fail")

    print("SELF-TEST OK: driver pins, config checks, checkpoints, train cmd, synth completeness, snapshots, training gates verified.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", choices=["0", "1", "2", "3"], default=None)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--train-dir", default=str(HERE))
    ap.add_argument("--workdir", default="/content/voxforge-v2")
    ap.add_argument("--token", default=None, help="Read-only HF token; prefer HF_TOKEN env/Colab secret (never printed)")
    ap.add_argument("--sidecar-script", default=None)
    ap.add_argument("--port", type=int, default=0, help="Sidecar port (0 = pick a free localhost port)")
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--restore-from", default=None, help="Extract a previous session snapshot into --workdir first")
    ap.add_argument("--restore-overwrite", action="store_true")
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--snapshot-out", default=None)
    ap.add_argument("--max-minutes-pilot", type=float, default=None)
    ap.add_argument("--max-minutes-full", type=float, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.session is None:
        raise SystemExit("ERROR: pass --session 0|1|2|3 or --self-test")
    session = int(args.session)
    train_dir = pathlib.Path(args.train_dir).resolve()
    config_path = pathlib.Path(args.config).resolve()
    if not config_path.is_file():
        raise DriverError(f"frozen config not found: {config_path}")
    cfg = load_json(config_path)
    validate_config(cfg)
    # Verify pins relative to the repo root inferred from train_dir; every run fails loudly on drift.
    repo_dir = train_dir.parent
    verify_config_pins(cfg, repo_dir, train_dir)
    token = resolve_token(args.token)
    ctx = Ctx(args, cfg, config_path, token)

    if args.dry_run:
        print(json.dumps(dry_run_plan(ctx, session), ensure_ascii=False, indent=2), flush=True)
        return 0

    if args.restore_from:
        restore_snapshot(pathlib.Path(args.restore_from).resolve(), ctx.workdir, overwrite=args.restore_overwrite)
    ctx.ensure_dirs()

    report = report_init(ctx, session)
    report_save(ctx, report)
    try:
        install_requirements(train_dir, skip=args.skip_install, log_path=ctx.log_path(f"session{session}_pip.log"))
        runtime = check_runtime(session, log_path=ctx.log_path(f"session{session}_runtime.log"))
        report["runtime"] = runtime
        report_save(ctx, report)
        if session == 0:
            result = session0(ctx, report)
        elif session == 1:
            result = session1(ctx, report)
        elif session == 2:
            result = session2(ctx, report)
        else:
            result = session3(ctx, report)
        report["result"] = result
        report["status"] = (result.get("report_status", "ok") if isinstance(result, dict) else "ok")
        report_save(ctx, report)
        if not args.no_snapshot:
            snap = create_snapshot(ctx.workdir, session, pathlib.Path(args.snapshot_out).resolve() if args.snapshot_out else None)
            report["snapshot"] = snap
            report_save(ctx, report)
        report["finished_utc"] = utc_now()
        report_save(ctx, report)
        log(f"session {session} complete; report: {ctx.workdir / 'reports' / f'session{session}_report.json'}")
        return 0
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["finished_utc"] = utc_now()
        try:
            report_save(ctx, report)
        except Exception:
            pass
        if isinstance(exc, DriverError):
            raise SystemExit(f"ERROR: {exc}") from exc
        raise


if __name__ == "__main__":
    raise SystemExit(main())

