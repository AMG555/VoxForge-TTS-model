#!/usr/bin/env python3
"""Colab T4 session driver for the pre-registered VoxForge OmniVoice LoRA v3 R&D.

Sessions (CPU-safe to --dry-run; never uploads; never prints tokens):
  --session 0  CPU: install v3 deps + pinned OmniVoice master source, verify all
                    5 pinned snapshots, build/verify the pinned v2 frozen eval.
  --session 1  T4:  build/verify v2 data, build v3 manifest, extract audio tokens,
                    train the single 1500-step LoRA schedule up to the time cap;
                    if short, return needs_resume (session 2 resumes), else run
                    dev synth/grade/selection on the 250..1500 grid.
  --session 2  T4:  resume training if short, run dev selection if needed, export
                    the selected LoRA adapter, synthesize/grade frozen fresh +
                    spotcheck with routed validated ASR, build the blind kit only
                    if both ASR gates pass, write final_verdict.json (R&D-only;
                    release_ready always false).

The driver installs `train/requirements-v3.txt` (never torch/torchaudio), extracts
and installs the pinned OmniVoice master archive (LoRA support; PyPI 0.2.1 lacks
it), verifies every pinned snapshot file by size + SHA-256, never touches the
pinned v2 scripts/config, and never uploads audio/weights.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pathlib
import queue
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
DEFAULT_CONFIG = HERE / "v3_eval_frozen_config.json"
V2_CONFIG_REL = "train/v2_eval_frozen_config.json"
V3_DOC_REL = "train/FINE_TUNE_V3_SETUP.md"
OMNI_LORA_MODULE = "omnivoice.utils.lora"

# Exact master TrainingConfig dataclass fields (47). The pinned recipe has the
# 45 keys excluding data_config/output_dir; unknown recipe keys are rejected.
MASTER_TRAINING_FIELDS = (
    "output_dir", "data_config", "llm_name_or_path", "audio_vocab_size",
    "audio_mask_id", "num_audio_codebook", "audio_codebook_weights",
    "drop_cond_ratio", "prompt_ratio_range", "mask_ratio_range",
    "language_ratio", "use_pinyin_ratio", "instruct_ratio",
    "only_instruct_ratio", "resume_from_checkpoint", "init_from_checkpoint",
    "use_lora", "lora_r", "lora_alpha", "lora_dropout", "lora_bias",
    "lora_target_modules", "lora_modules_to_save", "learning_rate",
    "weight_decay", "max_grad_norm", "steps", "seed", "lr_scheduler_type",
    "warmup_type", "warmup_ratio", "warmup_steps", "batch_tokens",
    "gradient_accumulation_steps", "num_workers", "mixed_precision",
    "allow_tf32", "use_deepspeed", "deepspeed_config", "attn_implementation",
    "max_sample_tokens", "min_sample_tokens", "max_batch_size",
    "logging_steps", "eval_steps", "save_steps", "keep_last_n_checkpoints",
)
RECIPE_REQUIRED_FIELDS = tuple(f for f in MASTER_TRAINING_FIELDS if f not in ("data_config", "output_dir"))

# v2 data recipe keys accepted by train/build_v2_data.py (v3-only keys filtered).
V2_DATA_KEYS = (
    "stage_a_langs", "stage_b_langs", "stage_a_target_hours", "stage_a_min_hours",
    "stage_a_max_hours", "stage_a_min_speakers", "stage_a_shards_per_lang",
    "stage_a_max_per_speaker", "stage_a_min_duration", "stage_a_max_duration",
    "stage_a_min_snr", "stage_a_max_cer", "stage_b_per_group", "stage_b_spares",
    "stage_b_max_shards_per_gender", "stage_b_max_share", "stage_b_dev_probes",
    "stage_b_min_duration", "stage_b_max_duration", "dev_fraction",
    "dev_min_speakers", "dev_max_clone_probes", "dev_max_style_probes",
    "total_max_hours", "seed",
)
V3_DATA_EXPECTED_KEYS = (
    "expected_train_rows", "expected_dev_rows", "expected_train_hours",
    "expected_dev_hours", "v2_data_sha256",
)
REQUIRED_SNAPSHOT_KEYS = ("omnivoice", "higgs", "vegam_ml", "systran_medium", "aksabar_odia")
ASR_VALIDATION_KEYS = ("min_script_ok_rate", "max_mean_cer", "min_clips", "max_probes_per_language")
ASR_VALIDATION_ALLOWED = set(ASR_VALIDATION_KEYS) | {"note"}

# OmniVoice LoRA checkpoints: accelerator state + PEFT adapter + tokenizer +
# trainer-written train_config.json (written after engine_save_checkpoint).
CKPT_REQUIRED_FILES = (
    "adapter_config.json",
    "adapter_model.safetensors",
    "model.safetensors",
    "optimizer.bin",
    "scheduler.bin",
    "random_states_0.pkl",
    "train_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
BASE_TAG = "omnivoice_zs"
CANDIDATE_TAG = "omnivoice_lora"
CANDIDATE_LABEL_FALLBACK = "VoxForge OmniVoice LoRA v3 (R&D-only)"
KIT_ARM_A = "omnivoice_zs"
KIT_ARM_B = "omnivoice_lora"
KIT_TITLE = "VoxForge OmniVoice LoRA v3 blind A/B listening kit (R&D-only)"
KIT_SALT = "voxforge-v3-omnivoice-lora-20261228"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
LOSS_RE = re.compile(r"Step\s+(\d+)\s*\|\s*train/loss:\s*([^\s|]+)")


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
    try:
        return json.loads(p.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        raise DriverError(f"invalid JSON in {p}: {type(exc).__name__}: {exc}") from exc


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


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def _repo_path(train_dir: pathlib.Path, rel: str) -> pathlib.Path:
    if not isinstance(rel, str) or "\\" in rel or ":" in rel:
        raise DriverError(f"unsafe repo-relative path: {rel!r}")
    p = pathlib.PurePosixPath(rel)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise DriverError(f"unsafe repo-relative path: {rel!r}")
    repo_dir = train_dir.resolve().parent
    out = (repo_dir / pathlib.Path(*p.parts)).resolve()
    if repo_dir not in out.parents and out != repo_dir:
        raise DriverError(f"repo-relative path escapes repo: {rel!r}")
    return out


def _safe_subpath(root: pathlib.Path, rel: str, *, label: str = "path") -> pathlib.Path:
    if not isinstance(rel, str) or not rel.strip() or "\\" in rel or ":" in rel:
        raise DriverError(f"unsafe {label}: {rel!r}")
    p = pathlib.PurePosixPath(rel)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts):
        raise DriverError(f"unsafe {label}: {rel!r}")
    root = root.resolve()
    out = (root / pathlib.Path(*p.parts)).resolve()
    if root not in out.parents:
        raise DriverError(f"{label} escapes root: {rel!r}")
    return out


# --------------------------------------------------------------------------- #
# Dependency install + runtime preflight
# --------------------------------------------------------------------------- #


def install_requirements(train_dir: pathlib.Path, *, skip: bool, log_path: pathlib.Path) -> dict[str, Any] | None:
    if skip:
        log("SKIP dependency install (--skip-install)")
        return None
    req = train_dir / "requirements-v3.txt"
    if not req.is_file():
        raise DriverError(f"requirements file missing: {req}")
    log("Installing v3 requirements (no torch/torchaudio pins; keeps Colab CUDA torch)")
    return run_cmd(
        [sys.executable, "-m", "pip", "install", "-r", str(req)],
        cwd=train_dir,
        log_path=log_path,
        env=child_env(),
    )


def check_runtime(session: int, *, log_path: pathlib.Path) -> dict[str, Any]:
    """Verify required modules; CUDA required only for T4 sessions 1/2."""
    base_mods = [
        "numpy", "scipy", "soundfile", "huggingface_hub", "safetensors",
        "datasets", "pyarrow", "pandas", "yaml", "pydub", "accelerate",
        "transformers", "torch", "peft", "webdataset", "tensorboardX",
        "faster_whisper", "resemblyzer", "omnivoice", OMNI_LORA_MODULE,
    ]
    train_mods = base_mods + [
        "torchaudio", "librosa", "x_transformers", "ema_pytorch", "einops",
        "omegaconf", "hydra", "cached_path", "torchdiffeq",
    ]
    mods = train_mods if session in (1, 2) else base_mods
    need_cuda = session in (1, 2)
    code = (
        "import importlib, json, sys\n"
        f"mods = {mods!r}\n"
        f"need_cuda = {need_cuda!r}\n"
        "missing, versions = [], {}\n"
        "for m in mods:\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "        versions[m] = getattr(mod, '__version__', 'ok')\n"
        "    except Exception as exc:\n"
        "        missing.append(f'{m}: {type(exc).__name__}: {exc}')\n"
        "if 'omnivoice.utils.lora' in mods and not any(x.startswith('omnivoice.utils.lora:') for x in missing):\n"
        "    lora_mod = importlib.import_module('omnivoice.utils.lora')\n"
        "    if not hasattr(lora_mod, 'load_lora_adapter'):\n"
        "        missing.append('omnivoice.utils.lora: load_lora_adapter missing')\n"
        "info = {'python': sys.version.split()[0], 'missing': missing, 'versions': versions,\n"
        "        'torch': None, 'cuda_available': None, 'gpu_name': None}\n"
        "try:\n"
        "    import torch\n"
        "    info['torch'] = torch.__version__\n"
        "    info['cuda_available'] = bool(torch.cuda.is_available())\n"
        "    if info['cuda_available']:\n"
        "        info['gpu_name'] = torch.cuda.get_device_name(0)\n"
        "except Exception:\n"
        "    pass\n"
        "print('DRIVER_RUNTIME_JSON ' + json.dumps(info, ensure_ascii=False))\n"
        "if missing:\n"
        "    raise SystemExit('missing modules: ' + '; '.join(missing))\n"
        "if need_cuda and not info['cuda_available']:\n"
        "    raise SystemExit('CUDA is not available; select a Colab T4 GPU runtime')\n"
    )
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
    if need_cuda and not info.get("cuda_available"):
        raise DriverError("CUDA is not available; select a Colab T4 GPU runtime")
    log(
        f"runtime OK: python={info['python']} torch={info['torch']} "
        f"cuda={info['cuda_available']} gpu={info['gpu_name']}"
    )
    return info


# --------------------------------------------------------------------------- #
# Config pins, recipe validation, frozen/v2/v3 static checks
# --------------------------------------------------------------------------- #


def verify_config_pins(config_path: pathlib.Path, repo_dir: pathlib.Path, train_dir: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every v3 config pin via v3_eval.verify_config_pins (fail closed)."""
    sys.path.insert(0, str(train_dir))
    try:
        import v3_eval  # type: ignore
    except Exception as exc:
        raise DriverError(
            f"cannot import v3_eval for pin verification: {type(exc).__name__}: {exc}"
        ) from exc
    try:
        cfg, info = v3_eval.verify_config_pins(config_path, repo_dir=repo_dir)
    except SystemExit as exc:
        raise DriverError(str(exc)) from exc
    except Exception as exc:
        raise DriverError(f"v3 config pin verification failed: {type(exc).__name__}: {exc}") from exc
    log(f"v3 pre-registered pins OK: {info['verified_files']} files")
    return cfg, info


def verify_frozen_eval_binding(
    cfg: dict[str, Any], *, eval_dir: pathlib.Path, v2_config_path: pathlib.Path, train_dir: pathlib.Path
) -> dict[str, Any]:
    sys.path.insert(0, str(train_dir))
    try:
        import v3_eval  # type: ignore
    except Exception as exc:
        raise DriverError(f"cannot import v3_eval for frozen binding: {type(exc).__name__}: {exc}") from exc
    try:
        info = v3_eval.verify_frozen_eval_binding(
            cfg, eval_dir=eval_dir, frozen_config_path=v2_config_path
        )
    except SystemExit as exc:
        raise DriverError(str(exc)) from exc
    except Exception as exc:
        raise DriverError(f"v3 frozen eval binding failed: {type(exc).__name__}: {exc}") from exc
    return info


def validate_recipe(cfg: dict[str, Any], train_dir: pathlib.Path) -> dict[str, Any]:
    """Reject unknown recipe keys; bind recipe hash/critical fields to cfg."""
    tr = cfg.get("training")
    if not isinstance(tr, dict):
        raise DriverError("config missing training block")
    rel = tr.get("recipe_rel")
    if not isinstance(rel, str) or not rel:
        raise DriverError("training.recipe_rel missing")
    recipe_path = _safe_subpath(train_dir, rel, label="training.recipe_rel")
    if not recipe_path.is_file():
        raise DriverError(f"pinned recipe missing: {recipe_path}")
    actual_sha = sha256_file(recipe_path)
    expected_sha = tr.get("recipe_sha256")
    if not _is_sha256(expected_sha):
        raise DriverError("training.recipe_sha256 missing/invalid")
    if actual_sha != expected_sha:
        raise DriverError(f"recipe SHA mismatch: actual {actual_sha} != config {expected_sha}")
    recipe = load_json(recipe_path)
    if not isinstance(recipe, dict):
        raise DriverError(f"recipe must be a JSON object: {recipe_path}")
    keys = set(recipe)
    master = set(MASTER_TRAINING_FIELDS)
    unknown = sorted(keys - master)
    missing = sorted(set(RECIPE_REQUIRED_FIELDS) - keys)
    if unknown:
        raise DriverError(f"recipe has keys unknown to master TrainingConfig: {unknown}")
    if missing:
        raise DriverError(f"recipe missing master TrainingConfig keys: {missing}")
    errors: list[str] = []
    if recipe.get("use_lora") is not True:
        errors.append("recipe.use_lora must be true")
    if int(recipe.get("steps", -1)) != int(tr.get("schedule_steps", -2)):
        errors.append("recipe.steps != training.schedule_steps")
    if int(recipe.get("save_steps", -1)) != int(tr.get("save_every", -2)):
        errors.append("recipe.save_steps != training.save_every")
    if int(recipe.get("keep_last_n_checkpoints", -1)) != 0:
        errors.append("recipe.keep_last_n_checkpoints must be 0 for the pinned grid")
    if recipe.get("mixed_precision") != "fp16":
        errors.append("recipe.mixed_precision must be fp16 for Colab T4")
    if int(recipe.get("seed", -1)) != int(cfg.get("seed", -2)):
        errors.append("recipe.seed != config.seed")
    if errors:
        raise DriverError("recipe validation FAILED:\n  " + "\n  ".join(errors))
    return recipe


def validate_config(cfg: dict[str, Any]) -> None:
    """Pure shape/consistency validation of the v3 pre-registration config."""
    required = [
        "schema_version", "name", "status", "seed", "candidate_label", "base_model",
        "omnivoice_source", "freeze", "data", "training", "eval", "gates",
        "licenses", "blockers", "snapshots", "frozen_files_sha256",
    ]
    missing = [k for k in required if k not in cfg]
    if missing:
        raise DriverError(f"v3 config missing keys: {missing}")
    errors: list[str] = []
    sections = (
        "base_model", "omnivoice_source", "freeze", "data", "training", "eval",
        "gates", "licenses", "snapshots", "frozen_files_sha256",
    )
    for section in sections:
        if not isinstance(cfg.get(section), dict):
            errors.append(f"{section} must be an object")
    if not isinstance(cfg.get("blockers"), list):
        errors.append("blockers must be a list")
    if errors:
        raise DriverError("v3 config validation FAILED:\n  " + "\n  ".join(errors))

    if not isinstance(cfg.get("schema_version"), int) or cfg["schema_version"] < 1:
        errors.append("schema_version must be a positive integer")
    if not isinstance(cfg.get("candidate_label"), str) or not cfg["candidate_label"].strip():
        errors.append("candidate_label must be a non-empty string")
    if not isinstance(cfg.get("name"), str) or not cfg["name"].strip():
        errors.append("name must be a non-empty string")
    if not isinstance(cfg.get("status"), str) or not cfg["status"].strip():
        errors.append("status must be a non-empty string")

    fz = cfg["freeze"]
    for key in ("v2_config_sha256", "freeze_sha256", "probes_sha256", "spotcheck_probes_sha256"):
        if not _is_sha256(fz.get(key)):
            errors.append(f"freeze.{key} must be a lowercase 64-hex SHA-256")
    for key in ("old_probes", "old_train_hashes", "slice_manifest"):
        if not isinstance(fz.get(key), str) or not fz[key].strip():
            errors.append(f"freeze.{key} must be a repo-relative path string")
    try:
        if not isinstance(fz.get("seed"), int) or isinstance(fz.get("seed"), bool) or int(fz["seed"]) <= 0:
            errors.append("freeze.seed must be a positive integer (pinned v2 freeze seed)")
    except Exception:
        errors.append("freeze.seed must be a positive integer (pinned v2 freeze seed)")
    if not isinstance(fz.get("spotcheck_langs"), list) or not fz["spotcheck_langs"]:
        errors.append("freeze.spotcheck_langs must be a non-empty list")
    if not isinstance(fz.get("expected_counts"), dict) or not fz["expected_counts"]:
        errors.append("freeze.expected_counts must be a non-empty object")

    data = cfg["data"]
    for key in V2_DATA_KEYS:
        if key not in data:
            errors.append(f"data missing v2 recipe key: {key}")
    for key in V3_DATA_EXPECTED_KEYS:
        if key not in data:
            errors.append(f"data missing v3 expected key: {key}")
    if not isinstance(data.get("seed"), int) or isinstance(data.get("seed"), bool) or int(data["seed"]) <= 0:
        errors.append("data.seed must be a positive integer")
    elif isinstance(fz.get("seed"), int) and data.get("seed") != fz.get("seed"):
        errors.append("data.seed != freeze.seed (v2 data and freeze must share the pinned v2 seed)")
    if not _is_sha256(data.get("v2_data_sha256")):
        errors.append("data.v2_data_sha256 must be a lowercase 64-hex SHA-256")

    tr = cfg["training"]
    for key in ("recipe_rel", "recipe_sha256", "model_revision", "schedule_steps", "save_every", "dev_eval_steps", "max_minutes"):
        if key not in tr:
            errors.append(f"training missing {key}")
    if isinstance(tr.get("recipe_sha256"), str) and not _is_sha256(tr.get("recipe_sha256")):
        errors.append("training.recipe_sha256 must be a lowercase 64-hex SHA-256")
    if isinstance(tr.get("model_revision"), str) and not tr.get("model_revision"):
        errors.append("training.model_revision must be non-empty")
    try:
        sched = int(tr.get("schedule_steps"))
        save_every = int(tr.get("save_every"))
        grid = [int(x) for x in tr.get("dev_eval_steps", [])]
        max_minutes = float(tr.get("max_minutes"))
        if sched <= 0:
            errors.append("training.schedule_steps must be > 0")
        if save_every <= 0:
            errors.append("training.save_every must be > 0")
        if not grid or grid != sorted(set(grid)) or min(grid) <= 0 or max(grid) > sched:
            errors.append("training.dev_eval_steps must be sorted unique ints in [1, schedule_steps]")
        if sched % save_every != 0:
            errors.append("training.schedule_steps must be divisible by save_every")
        if save_every not in grid or sched not in grid:
            errors.append("training.dev_eval_steps must include save_every and schedule_steps")
        if max_minutes <= 0:
            errors.append("training.max_minutes must be > 0")
    except Exception:
        errors.append("training schedule fields must be numeric/list")

    ev = cfg["eval"]
    for key in ("steps", "seed", "dtype", "boot_seed", "boot_n", "fresh_probes_rel", "spotcheck_probes_rel", "kit_kinds", "kit_salt", "kit_title"):
        if key not in ev:
            errors.append(f"eval missing {key}")
    if ev.get("dtype") not in ("float16", "bfloat16"):
        errors.append("eval.dtype must be float16 or bfloat16")
    for key in ("kit_kinds", "kit_salt", "kit_title"):
        if not isinstance(ev.get(key), str) or not ev[key].strip():
            errors.append(f"eval.{key} must be a non-empty string")
    try:
        if int(ev.get("steps")) <= 0:
            errors.append("eval.steps must be > 0")
    except Exception:
        errors.append("eval.steps must be an integer")

    gates = cfg["gates"]
    for key in ("fresh_thresholds", "retention_thresholds"):
        if not isinstance(gates.get(key), dict) or not gates[key]:
            errors.append(f"gates.{key} must be a non-empty object")
    av = gates.get("asr_validation")
    if not isinstance(av, dict) or not av:
        errors.append("gates.asr_validation must be a non-empty object")
    else:
        unknown = sorted(set(av) - ASR_VALIDATION_ALLOWED)
        if unknown:
            errors.append(f"gates.asr_validation unknown key(s): {unknown}")
        for key in ASR_VALIDATION_KEYS:
            if key not in av:
                errors.append(f"gates.asr_validation missing {key}")
            else:
                try:
                    float(av[key])
                except Exception:
                    errors.append(f"gates.asr_validation.{key} must be numeric")
        if not isinstance(av.get("note", ""), str):
            errors.append("gates.asr_validation.note must be a string")

    snap = cfg["snapshots"]
    for key in REQUIRED_SNAPSHOT_KEYS:
        spec = snap.get(key)
        if not isinstance(spec, dict):
            errors.append(f"snapshots.{key} missing/not an object")
            continue
        for field in ("repo_id", "revision", "dir_name"):
            if not isinstance(spec.get(field), str) or not spec[field].strip():
                errors.append(f"snapshots.{key}.{field} must be non-empty")
        files = spec.get("files")
        if not isinstance(files, list) or not files:
            errors.append(f"snapshots.{key}.files must be a non-empty list")
            continue
        for i, f in enumerate(files):
            if not isinstance(f, dict):
                errors.append(f"snapshots.{key}.files[{i}] must be an object")
                continue
            if not isinstance(f.get("path"), str) or not f["path"].strip():
                errors.append(f"snapshots.{key}.files[{i}].path missing")
            if not isinstance(f.get("size"), int) or f["size"] < 0:
                errors.append(f"snapshots.{key}.files[{i}].size invalid")
            if not _is_sha256(f.get("sha256")):
                errors.append(f"snapshots.{key}.files[{i}].sha256 invalid")

    osrc = cfg["omnivoice_source"]
    for key in ("archive_url", "archive_filename", "archive_root", "archive_sha256", "tree_sha256"):
        if key not in osrc:
            errors.append(f"omnivoice_source missing {key}")
    if not _is_sha256(osrc.get("archive_sha256")):
        errors.append("omnivoice_source.archive_sha256 invalid")
    if not _is_sha256(osrc.get("tree_sha256")):
        errors.append("omnivoice_source.tree_sha256 invalid")
    try:
        if int(osrc.get("archive_size", 0)) <= 0:
            errors.append("omnivoice_source.archive_size must be > 0")
    except Exception:
        errors.append("omnivoice_source.archive_size invalid")

    if not isinstance(cfg.get("frozen_files_sha256"), dict) or not cfg["frozen_files_sha256"]:
        errors.append("frozen_files_sha256 must be a non-empty object")
    else:
        for rel, sha in cfg["frozen_files_sha256"].items():
            if not isinstance(rel, str) or not rel.strip():
                errors.append(f"invalid frozen pin path: {rel!r}")
            if not _is_sha256(sha):
                errors.append(f"invalid frozen pin hash for {rel}")
    if "train/v3_colab_driver.py" not in cfg.get("frozen_files_sha256", {}):
        errors.append("frozen_files_sha256 must pin train/v3_colab_driver.py")
    if errors:
        raise DriverError("v3 config validation FAILED:\n  " + "\n  ".join(errors))


# --------------------------------------------------------------------------- #
# Pinned OmniVoice master source + pinned HF snapshots
# --------------------------------------------------------------------------- #


def _download_file(url: str, dest: pathlib.Path, *, timeout: float = 120.0) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".tmp.{os.getpid()}")
    log(f"downloading {url} -> {dest}")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "voxforge-v3-driver/1"})
        with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1 << 20)
    except Exception as exc:
        try:
            tmp.unlink()
        except Exception:
            pass
        raise DriverError(f"download failed: {url}: {type(exc).__name__}: {exc}") from exc
    os.replace(tmp, dest)


def _canonical_tree_hash(file_hashes: dict[str, str]) -> str:
    h = hashlib.sha256()
    for rel in sorted(file_hashes):
        h.update(f"{rel}\t{file_hashes[rel]}\n".encode("utf-8"))
    return h.hexdigest()


def inspect_source_archive(tar_path: pathlib.Path, archive_root: str) -> dict[str, dict[str, Any]]:
    """Return {archive-relative stripped path: {size, sha256}}; reject unsafe members."""
    if not tar_path.is_file():
        raise DriverError(f"source archive missing: {tar_path}")
    files: dict[str, dict[str, Any]] = {}
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                name = str(m.name).replace("\\", "/")
                if name.startswith("/") or ":" in name or ".." in pathlib.PurePosixPath(name).parts:
                    raise DriverError(f"unsafe member path in source archive: {m.name!r}")
                parts = pathlib.PurePosixPath(name).parts
                if not parts or parts[0] != archive_root:
                    raise DriverError(f"source archive member outside pinned root {archive_root!r}: {m.name!r}")
                if len(parts) == 1:
                    if not m.isdir():
                        raise DriverError(f"source archive root must be a directory member: {m.name!r}")
                    continue
                rel = "/".join(parts[1:])
                if m.isdir():
                    continue
                if m.issym() or m.islnk() or not m.isfile():
                    raise DriverError(f"unsupported non-regular member in source archive: {m.name!r}")
                fh = tf.extractfile(m)
                if fh is None:
                    raise DriverError(f"cannot read source archive member: {m.name!r}")
                data = fh.read()
                files[rel] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    except DriverError:
        raise
    except Exception as exc:
        raise DriverError(f"failed to inspect source archive {tar_path}: {type(exc).__name__}: {exc}") from exc
    if not files:
        raise DriverError(f"source archive has no regular files: {tar_path}")
    return files


def extract_source_archive(tar_path: pathlib.Path, archive_root: str, dest: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Safely extract archive (strip root) to dest after verifying tree hash."""
    files = inspect_source_archive(tar_path, archive_root)
    tree_sha = _canonical_tree_hash({k: v["sha256"] for k, v in files.items()})
    staging = dest.with_name(dest.name + f".extract.{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for m in tf.getmembers():
                name = str(m.name).replace("\\", "/")
                parts = pathlib.PurePosixPath(name).parts
                if not parts or parts[0] != archive_root:
                    raise DriverError(f"source archive member outside pinned root: {m.name!r}")
                if len(parts) == 1:
                    continue
                rel = "/".join(parts[1:])
                out = _safe_subpath(staging, rel, label="source archive path")
                if m.isdir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                if not m.isfile() or m.issym() or m.islnk():
                    raise DriverError(f"unsupported source archive member: {m.name!r}")
                fh = tf.extractfile(m)
                if fh is None:
                    raise DriverError(f"cannot extract source member: {m.name!r}")
                out.parent.mkdir(parents=True, exist_ok=True)
                with out.open("wb") as wf:
                    shutil.copyfileobj(fh, wf)
        for rel, meta in files.items():
            p = _safe_subpath(staging, rel, label="source archive path")
            if not p.is_file() or p.stat().st_size != meta["size"] or sha256_file(p) != meta["sha256"]:
                raise DriverError(f"extracted source file mismatch: {rel}")
        actual_tree = _canonical_tree_hash({k: v["sha256"] for k, v in files.items()})
        if actual_tree != tree_sha:
            raise DriverError("extracted source tree hash mismatch")
        if dest.exists():
            shutil.rmtree(dest)
        os.replace(staging, dest)
    except Exception:
        if staging.exists():
            try:
                shutil.rmtree(staging)
            except Exception:
                pass
        raise
    return files


def verify_extracted_source(src_dir: pathlib.Path, expected_files: dict[str, dict[str, Any]], *, tree_sha256: str) -> None:
    """Verify all expected archive files exist with pinned hashes (ignore pycache/build extras)."""
    if not src_dir.is_dir():
        raise DriverError(f"pinned OmniVoice source dir missing: {src_dir}")
    errors: list[str] = []
    for rel, meta in sorted(expected_files.items()):
        p = _safe_subpath(src_dir, rel, label="source path")
        if not p.is_file():
            errors.append(f"missing {rel}")
        elif p.stat().st_size != meta["size"]:
            errors.append(f"size mismatch {rel}")
        elif sha256_file(p) != meta["sha256"]:
            errors.append(f"sha mismatch {rel}")
    if not errors:
        actual_tree = _canonical_tree_hash({k: v["sha256"] for k, v in expected_files.items()})
        if actual_tree != tree_sha256:
            errors.append("tree hash mismatch vs archive map")
    if errors:
        raise DriverError("pinned OmniVoice source verification FAILED:\n  " + "\n  ".join(errors))


def ensure_omnivoice_source(ctx: "Ctx", report: dict[str, Any]) -> dict[str, Any]:
    spec = ctx.cfg["omnivoice_source"]
    source_root = ctx.workdir / "source"
    archive_path = source_root / spec["archive_filename"]
    dest = source_root / spec["archive_root"]
    expected_size = int(spec["archive_size"])
    expected_sha = spec["archive_sha256"]
    tree_sha = spec["tree_sha256"]
    archive_root = spec["archive_root"]
    t0 = time.monotonic()
    if not archive_path.is_file() or archive_path.stat().st_size != expected_size or sha256_file(archive_path) != expected_sha:
        if archive_path.exists():
            log("pinned source archive mismatch; re-downloading")
            archive_path.unlink()
        _download_file(spec["archive_url"], archive_path)
    if not archive_path.is_file() or archive_path.stat().st_size != expected_size:
        raise DriverError(f"pinned OmniVoice archive size mismatch: {archive_path}")
    actual_sha = sha256_file(archive_path)
    if actual_sha != expected_sha:
        raise DriverError(f"pinned OmniVoice archive SHA mismatch: {actual_sha} != {expected_sha}")
    files = inspect_source_archive(archive_path, archive_root)
    archive_tree = _canonical_tree_hash({k: v["sha256"] for k, v in files.items()})
    if archive_tree != tree_sha:
        raise DriverError(f"pinned OmniVoice archive tree hash mismatch: {archive_tree} != {tree_sha}")
    try:
        verify_extracted_source(dest, files, tree_sha256=tree_sha)
        reused = True
    except DriverError as exc:
        if dest.exists():
            log(f"existing extracted source invalid ({exc}); re-extracting pinned archive")
        log("extracting pinned OmniVoice master source")
        extract_source_archive(archive_path, archive_root, dest)
        verify_extracted_source(dest, files, tree_sha256=tree_sha)
        reused = False
    # Build backend hatchling, then install pinned source without resolving deps
    # (deps are provided by requirements-v3.txt; keeps Colab CUDA torch intact).
    chk = subprocess.run(
        [sys.executable, "-c", "import hatchling"],
        capture_output=True, text=True, env=child_env(),
    )
    if chk.returncode != 0:
        run_cmd(
            [sys.executable, "-m", "pip", "install", "hatchling>=1.18"],
            cwd=ctx.train_dir, env=ctx.env, log_path=ctx.log_path("session_source_hatchling.log"),
        )
    run_cmd(
        [sys.executable, "-m", "pip", "install", "--no-deps", "--no-build-isolation", str(dest)],
        cwd=ctx.train_dir, env=ctx.env, log_path=ctx.log_path("session_source_install.log"),
    )
    info = {
        "archive": str(archive_path),
        "archive_sha256": actual_sha,
        "archive_tree_sha256": tree_sha,
        "source_dir": str(dest),
        "files": len(files),
        "reused_extract": reused,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    report["stages"]["omnivoice_source"] = info
    log(f"pinned OmniVoice master source ready: {dest} (tree={tree_sha[:16]}...)")
    return info


def ensure_snapshots(ctx: "Ctx", report: dict[str, Any]) -> dict[str, Any]:
    """Download missing pinned snapshot files; verify every file size + SHA-256."""
    try:
        from huggingface_hub import hf_hub_download  # type: ignore
    except Exception as exc:
        raise DriverError(f"huggingface_hub unavailable for snapshots: {type(exc).__name__}: {exc}") from exc
    root = ctx.workdir / "models"
    root.mkdir(parents=True, exist_ok=True)
    out: dict[str, Any] = {}
    errors: list[str] = []
    for key in REQUIRED_SNAPSHOT_KEYS:
        spec = ctx.cfg["snapshots"][key]
        repo_id = str(spec["repo_id"])
        revision = str(spec["revision"])
        model_dir = _safe_subpath(root, str(spec["dir_name"]), label=f"snapshot dir {key}")
        if model_dir.exists() and not model_dir.is_dir():
            raise DriverError(f"snapshot target is not a directory: {model_dir}")
        model_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        files = spec["files"]
        downloaded: list[str] = []
        for f in files:
            rel = str(f["path"])
            dest = _safe_subpath(model_dir, rel, label=f"snapshot file {key}")
            if not dest.is_file():
                kwargs: dict[str, Any] = {
                    "repo_id": repo_id,
                    "filename": rel,
                    "revision": revision,
                    "local_dir": str(model_dir),
                }
                if ctx.token:
                    kwargs["token"] = ctx.token
                try:
                    got = hf_hub_download(**kwargs)
                except Exception as exc:
                    raise DriverError(
                        f"snapshot download failed for {repo_id}@{revision} {rel}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc
                got_p = pathlib.Path(str(got))
                if not dest.is_file():
                    if got_p.is_file():
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(got_p, dest)
                    else:
                        raise DriverError(f"snapshot download reported {got} but {dest} is missing")
                downloaded.append(rel)
        total_bytes = 0
        for f in files:
            rel = str(f["path"])
            dest = _safe_subpath(model_dir, rel, label=f"snapshot file {key}")
            expected_size = int(f["size"])
            expected_sha = str(f["sha256"])
            if not dest.is_file():
                errors.append(f"{key}: missing {rel}")
                continue
            size = dest.stat().st_size
            total_bytes += size
            if size != expected_size:
                errors.append(f"{key}: size mismatch {rel}: {size} != {expected_size}")
            elif sha256_file(dest) != expected_sha:
                errors.append(f"{key}: sha256 mismatch {rel}")
        out[key] = {
            "repo_id": repo_id,
            "revision": revision,
            "dir": str(model_dir),
            "files": len(files),
            "bytes": total_bytes,
            "downloaded": downloaded,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        log(f"snapshot {key} verified: {repo_id}@{revision[:12]} files={len(files)} downloaded={len(downloaded)}")
    if errors:
        raise DriverError("pinned snapshot verification FAILED:\n  " + "\n  ".join(errors))
    if str(ctx.cfg["training"].get("model_revision")) != str(ctx.cfg["snapshots"]["omnivoice"]["revision"]):
        raise DriverError("training.model_revision != snapshots.omnivoice.revision")
    report["snapshots"] = out
    return out


# --------------------------------------------------------------------------- #
# Frozen eval / v2 data / v3 manifest / audio tokenization
# --------------------------------------------------------------------------- #


def build_freeze_cmd(train_dir: pathlib.Path, cfg: dict[str, Any], v2_config_path: pathlib.Path, eval_dir: pathlib.Path, cache_dir: pathlib.Path) -> list[Any]:
    fz = cfg["freeze"]
    return [
        sys.executable, train_dir / "freeze_v2_eval.py",
        "--out-dir", eval_dir,
        "--old-probes", _repo_path(train_dir, fz["old_probes"]),
        "--old-train-hashes", _repo_path(train_dir, fz["old_train_hashes"]),
        "--slice-manifest", _repo_path(train_dir, fz["slice_manifest"]),
        "--style-per-group", fz["style_per_group"],
        "--clone-speakers", fz.get("clone_speakers", 32),
        "--clone-start-shard", fz.get("clone_start_shard", 26),
        "--clone-max-shards", fz.get("clone_max_shards", 16),
        "--spot-per-language", fz.get("spot_per_language", 5),
        "--spotcheck-langs", ",".join(str(x) for x in fz["spotcheck_langs"]),
        "--spares", fz.get("spares", 6),
        "--seed", fz.get("seed", 20261226),
        "--cache-dir", cache_dir,
        "--frozen-config", v2_config_path,
    ]


def ensure_frozen_eval(ctx: "Ctx", report: dict[str, Any]) -> dict[str, Any]:
    v2_config_path = _repo_path(ctx.train_dir, V2_CONFIG_REL)
    if not v2_config_path.is_file():
        raise DriverError(f"pinned v2 frozen config missing: {v2_config_path}")
    manifest_path = ctx.eval_dir / "freeze_manifest.json"
    t0 = time.monotonic()
    if manifest_path.is_file():
        info = verify_frozen_eval_binding(
            ctx.cfg, eval_dir=ctx.eval_dir, v2_config_path=v2_config_path, train_dir=ctx.train_dir
        )
        man = info["manifest"]
        log(f"frozen eval already present + bound: freeze_sha256={info['freeze_sha256'][:16]}... reused")
    else:
        if ctx.eval_dir.exists() and any(p.name != ".gitignore" for p in ctx.eval_dir.iterdir()):
            raise DriverError(f"eval dir is non-empty but has no freeze_manifest.json: {ctx.eval_dir}; refusing to overwrite")
        cmd = build_freeze_cmd(
            ctx.train_dir, ctx.cfg, v2_config_path, ctx.eval_dir, ctx.workdir / "v2_shard_cache"
        )
        run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("session0_freeze.log"))
        info = verify_frozen_eval_binding(
            ctx.cfg, eval_dir=ctx.eval_dir, v2_config_path=v2_config_path, train_dir=ctx.train_dir
        )
        man = info["manifest"]
        report["stages"]["freeze_eval"] = {
            "elapsed_s": round(time.monotonic() - t0, 2),
            "freeze_sha256": info["freeze_sha256"],
        }
    report["eval_freeze"] = {
        "dir": str(ctx.eval_dir),
        "freeze_sha256": info["freeze_sha256"],
        "v2_config_sha256": info["config_sha256"],
        "counts": man.get("counts"),
        "frozen_config": man.get("frozen_config"),
    }
    return info


def build_data_cmd(train_dir: pathlib.Path, cfg: dict[str, Any], v2_config_path: pathlib.Path, eval_dir: pathlib.Path, out_dir: pathlib.Path, *, force: bool = False) -> list[Any]:
    data = cfg["data"]
    cmd: list[Any] = [
        sys.executable, train_dir / "build_v2_data.py",
        "--out", out_dir, "--eval-dir", eval_dir, "--frozen-config", v2_config_path,
    ]
    for key in V2_DATA_KEYS:
        if key not in data or data[key] is None:
            continue
        val = data[key]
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


def verify_v2_data_manifest(data_dir: pathlib.Path, cfg: dict[str, Any], freeze_man: dict[str, Any]) -> dict[str, Any]:
    manifest_path = data_dir / "manifest.json"
    manifest = load_json(manifest_path)
    errors: list[str] = []
    if not (manifest.get("audit") or {}).get("ok"):
        errors.append("data manifest audit.ok is not true")
    expected_config_sha = cfg["freeze"]["v2_config_sha256"]
    expected_freeze_sha = freeze_man["freeze_sha256"]
    sources = manifest.get("sources") or {}
    if sources.get("frozen_config_sha256") != expected_config_sha:
        errors.append(f"data frozen_config_sha256 {sources.get('frozen_config_sha256')} != pinned {expected_config_sha}")
    if sources.get("eval_freeze_sha256") != expected_freeze_sha:
        errors.append(f"data eval_freeze_sha256 {sources.get('eval_freeze_sha256')} != {expected_freeze_sha}")
    expected_data_sha = cfg["data"]["v2_data_sha256"]
    if manifest.get("data_sha256") != expected_data_sha:
        errors.append(f"data_sha256 {manifest.get('data_sha256')} != pinned {expected_data_sha}")
    for rel, expected in (manifest.get("files_sha256") or {}).items():
        p = _safe_subpath(data_dir, str(rel), label="v2 data file")
        if not p.is_file():
            errors.append(f"data file missing: {rel}")
        elif sha256_file(p) != expected:
            errors.append(f"data hash mismatch: {rel}")
    counts = manifest.get("audit", {}).get("counts") or manifest.get("counts") or {}
    try:
        if int(counts.get("train_rows")) != int(cfg["data"]["expected_train_rows"]):
            errors.append(f"train_rows {counts.get('train_rows')} != {cfg['data']['expected_train_rows']}")
        if int(counts.get("dev_rows")) != int(cfg["data"]["expected_dev_rows"]):
            errors.append(f"dev_rows {counts.get('dev_rows')} != {cfg['data']['expected_dev_rows']}")
        if abs(float(counts.get("train_hours")) - float(cfg["data"]["expected_train_hours"])) > 0.01:
            errors.append("train_hours count mismatch")
        if abs(float(counts.get("dev_hours")) - float(cfg["data"]["expected_dev_hours"])) > 0.01:
            errors.append("dev_hours count mismatch")
    except Exception as exc:
        errors.append(f"data audit counts unreadable: {type(exc).__name__}: {exc}")
    if errors:
        raise DriverError("v2 data manifest verification FAILED:\n  " + "\n  ".join(errors))
    return manifest


def ensure_v2_data(ctx: "Ctx", report: dict[str, Any], freeze_man: dict[str, Any]) -> dict[str, Any]:
    v2_config_path = _repo_path(ctx.train_dir, V2_CONFIG_REL)
    manifest_path = ctx.data_dir / "manifest.json"
    if manifest_path.is_file():
        man = verify_v2_data_manifest(ctx.data_dir, ctx.cfg, freeze_man)
        log(f"v2 data already present + verified: data_sha256={man['data_sha256'][:16]}...")
        report["data_v2"] = {
            "dir": str(ctx.data_dir), "data_sha256": man["data_sha256"],
            "counts": (man.get("audit") or {}).get("counts") or man.get("counts"), "reused": True,
        }
        return man
    force = False
    if ctx.data_dir.exists() and any(p.name != ".gitignore" for p in ctx.data_dir.iterdir()):
        log(f"WARN data dir {ctx.data_dir} has no manifest (interrupted/partial build); rebuilding with --force")
        force = True
    t0 = time.monotonic()
    cmd = build_data_cmd(ctx.train_dir, ctx.cfg, v2_config_path, ctx.eval_dir, ctx.data_dir, force=force)
    run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("build_v2_data.log"))
    man = verify_v2_data_manifest(ctx.data_dir, ctx.cfg, freeze_man)
    report["stages"]["build_v2_data"] = {"elapsed_s": round(time.monotonic() - t0, 2), "data_sha256": man["data_sha256"]}
    report["data_v2"] = {
        "dir": str(ctx.data_dir), "data_sha256": man["data_sha256"],
        "counts": (man.get("audit") or {}).get("counts") or man.get("counts"), "reused": False,
    }
    log(f"v2 data built: data_sha256={man['data_sha256'][:16]}...")
    return man


def verify_v3_manifest(data_v3: pathlib.Path, data_v2: pathlib.Path, cfg: dict[str, Any]) -> dict[str, Any]:
    manifest_path = data_v3 / "manifest.json"
    man = load_json(manifest_path)
    errors: list[str] = []
    if man.get("v2_data_sha256") != cfg["data"]["v2_data_sha256"]:
        errors.append(f"v3 manifest v2_data_sha256 {man.get('v2_data_sha256')} != pinned {cfg['data']['v2_data_sha256']}")
    v2_man_path = data_v2 / "manifest.json"
    if v2_man_path.is_file() and man.get("v2_manifest_sha256") != sha256_file(v2_man_path):
        errors.append("v3 manifest v2_manifest_sha256 does not match current v2 manifest")
    expected = {
        "train": ("train_rows", "train_hours"),
        "dev": ("dev_rows", "dev_hours"),
    }
    for split, (rows_key, hours_key) in expected.items():
        info = man.get(split) or {}
        if int(info.get("rows", -1)) != int(cfg["data"][f"expected_{rows_key}"]):
            errors.append(f"v3 {split} rows {info.get('rows')} != {cfg['data'][f'expected_{rows_key}']}")
        if abs(float(info.get("hours", -1.0)) - float(cfg["data"][f"expected_{hours_key}"])) > 0.01:
            errors.append(f"v3 {split} hours {info.get('hours')} != {cfg['data'][f'expected_{hours_key}']}")
    files_sha = man.get("files_sha256") or {}
    for name in ("train.jsonl", "dev.jsonl", "data_config.json"):
        expected_sha = files_sha.get(name)
        p = _safe_subpath(data_v3, name, label="v3 manifest file")
        if not _is_sha256(expected_sha):
            errors.append(f"v3 manifest missing files_sha256.{name}")
        elif not p.is_file():
            errors.append(f"v3 manifest file missing: {name}")
        elif sha256_file(p) != expected_sha:
            errors.append(f"v3 manifest file hash mismatch: {name}")
    tok = man.get("tokenization") or {}
    for key in ("train_input", "dev_input", "train_dir", "dev_dir"):
        if not isinstance(tok.get(key), str) or not tok[key]:
            errors.append(f"v3 manifest tokenization.{key} missing")
    if not errors:
        for key in ("train_input", "dev_input"):
            if not pathlib.Path(tok[key]).is_file():
                errors.append(f"v3 manifest tokenization.{key} missing on disk: {tok[key]}")
        try:
            dcfg = load_json(data_v3 / "data_config.json")
            for split in ("train", "dev"):
                mp = (((dcfg.get(split) or [{}])[0]).get("manifest_path") or [None])[0]
                if not isinstance(mp, str) or not mp:
                    errors.append(f"data_config.{split}.manifest_path missing")
                elif pathlib.Path(mp).resolve().parent != pathlib.Path(tok[f"{split}_dir"]).resolve():
                    errors.append(f"data_config.{split}.manifest_path not under tokenization.{split}_dir")
        except Exception as exc:
            errors.append(f"data_config.json invalid: {type(exc).__name__}: {exc}")
    if errors:
        raise DriverError("v3 manifest verification FAILED:\n  " + "\n  ".join(errors))
    return man


def ensure_v3_manifest(ctx: "Ctx", report: dict[str, Any]) -> dict[str, Any]:
    manifest_path = ctx.data_v3 / "manifest.json"
    if manifest_path.is_file():
        man = verify_v3_manifest(ctx.data_v3, ctx.data_dir, ctx.cfg)
        log(f"v3 manifest already present + verified: train={man['train']['rows']} dev={man['dev']['rows']} reused")
        report["data_v3_manifest"] = {
            "dir": str(ctx.data_v3), "manifest_sha256": sha256_file(manifest_path),
            "train_rows": man["train"]["rows"], "dev_rows": man["dev"]["rows"], "reused": True,
        }
        return man
    if ctx.data_v3.exists() and any(ctx.data_v3.iterdir()):
        log(f"WARN derived v3 manifest dir {ctx.data_v3} is partial/incomplete; rebuilding")
        shutil.rmtree(ctx.data_v3)
    t0 = time.monotonic()
    cmd = [
        sys.executable, ctx.train_dir / "build_v3_manifest.py",
        "--data-dir", ctx.data_dir, "--out-dir", ctx.data_v3, "--config", ctx.config_path,
    ]
    run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("build_v3_manifest.log"))
    man = verify_v3_manifest(ctx.data_v3, ctx.data_dir, ctx.cfg)
    report["stages"]["build_v3_manifest"] = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "manifest_sha256": sha256_file(manifest_path),
    }
    report["data_v3_manifest"] = {
        "dir": str(ctx.data_v3), "manifest_sha256": sha256_file(manifest_path),
        "train_rows": man["train"]["rows"], "dev_rows": man["dev"]["rows"], "reused": False,
    }
    log(f"v3 manifest built: train={man['train']['rows']} dev={man['dev']['rows']}")
    return man


def build_tokenize_cmd(input_jsonl: pathlib.Path, split_dir: pathlib.Path, tokenizer_path: pathlib.Path) -> list[Any]:
    return [
        sys.executable, "-m", "omnivoice.scripts.extract_audio_tokens",
        "--input_jsonl", input_jsonl,
        "--jsonl_output_pattern", split_dir / "txts" / "shard-%06d.jsonl",
        "--tar_output_pattern", split_dir / "audios" / "shard-%06d.tar",
        "--tokenizer_path", tokenizer_path,
        "--nj_per_gpu", 3,
        # Pinned OmniVoice default loader_workers=24 spawns 24 torch DataLoader
        # workers on the 13 GB Colab T4 runtime and freezes/OOMs at 0/8015; cap
        # at the runtime's suggested 2 workers (GPU work still 3 processes).
        "--loader_workers", 2,
        "--shuffle", "True",
        "--skip_errors",
    ]


def inspect_tokenization(split_dir: pathlib.Path, expected_rows: int) -> dict[str, Any]:
    info: dict[str, Any] = {"dir": str(split_dir), "ok": False, "errors_present": False}
    data_lst = split_dir / "data.lst"
    errors_path = split_dir / "errors.jsonl"
    if errors_path.is_file() and errors_path.stat().st_size > 0:
        info["errors_present"] = True
        try:
            info["errors_preview"] = errors_path.read_text(encoding="utf-8", errors="replace")[:600]
        except Exception:
            info["errors_preview"] = ""
        info["reason"] = "errors.jsonl is non-empty"
        return info
    if not data_lst.is_file():
        info["reason"] = "data.lst missing"
        return info
    try:
        lines = [ln.strip() for ln in data_lst.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except Exception as exc:
        info["reason"] = f"data.lst unreadable: {type(exc).__name__}: {exc}"
        return info
    if not lines:
        info["reason"] = "data.lst empty"
        return info
    total_rows = 0
    shards = 0
    errors: list[str] = []
    for i, line in enumerate(lines):
        parts = line.split()
        if len(parts) != 4:
            errors.append(f"line {i}: expected 4 fields")
            continue
        tar_path, jsonl_path = pathlib.Path(parts[0]), pathlib.Path(parts[1])
        try:
            count = int(parts[2])
            duration = float(parts[3])
        except Exception:
            errors.append(f"line {i}: invalid count/duration")
            continue
        if not tar_path.is_file() or tar_path.stat().st_size <= 0:
            errors.append(f"line {i}: tar missing/empty: {tar_path}")
        if not jsonl_path.is_file() or jsonl_path.stat().st_size <= 0:
            errors.append(f"line {i}: jsonl missing/empty: {jsonl_path}")
        total_rows += count
        shards += 1
        info["total_duration_s"] = float(info.get("total_duration_s", 0.0)) + duration
    info["shards"] = shards
    info["rows"] = total_rows
    if total_rows != int(expected_rows):
        errors.append(f"rows {total_rows} != expected {expected_rows}")
    if errors:
        info["reason"] = "; ".join(errors[:8])
        return info
    if not errors_path.is_file():
        info["reason"] = "errors.jsonl missing"
        return info
    info["ok"] = True
    info["reason"] = "ok"
    return info


def ensure_tokenization(ctx: "Ctx", report: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    tok = manifest["tokenization"]
    tokenizer_path = _safe_subpath(ctx.workdir / "models", str(ctx.cfg["snapshots"]["higgs"]["dir_name"]), label="higgs dir")
    if not tokenizer_path.is_dir():
        raise DriverError(f"higgs tokenizer snapshot dir missing: {tokenizer_path}")
    out: dict[str, Any] = {}
    for split in ("train", "dev"):
        split_dir = pathlib.Path(tok[f"{split}_dir"])
        input_jsonl = pathlib.Path(tok[f"{split}_input"])
        expected_rows = int(manifest[split]["rows"])
        if not input_jsonl.is_file():
            raise DriverError(f"v3 {split} input jsonl missing: {input_jsonl}")
        info = inspect_tokenization(split_dir, expected_rows)
        if info["ok"]:
            log(f"tokenization already complete: {split} shards={info['shards']} rows={info['rows']}")
            info["reused"] = True
            out[split] = info
            continue
        if info.get("errors_present"):
            raise DriverError(
                f"existing tokenization for {split} has errors in {split_dir / 'errors.jsonl'}: "
                f"{info.get('errors_preview', '')}"
            )
        if split_dir.exists():
            log(f"removing incomplete/derived tokenization dir {split_dir}: {info.get('reason')}")
            shutil.rmtree(split_dir)
        t0 = time.monotonic()
        cmd = build_tokenize_cmd(input_jsonl, split_dir, tokenizer_path)
        run_cmd(
            cmd, env=ctx.env, cwd=ctx.train_dir,
            log_path=ctx.log_path(f"tokenize_{split}.log"),
        )
        info = inspect_tokenization(split_dir, expected_rows)
        if not info["ok"]:
            details = info.get("errors_preview", "")
            raise DriverError(
                f"{split} audio tokenization FAILED: {info.get('reason')}"
                + (f"\nerrors: {details}" if details else "")
            )
        info["reused"] = False
        info["elapsed_s"] = round(time.monotonic() - t0, 2)
        report.setdefault("stages", {})[f"tokenize_{split}"] = {
            "elapsed_s": info["elapsed_s"], "shards": info["shards"], "rows": info["rows"],
        }
        out[split] = info
        log(f"tokenization built: {split} shards={info['shards']} rows={info['rows']}")
    # Confirm data_config points at existing data.lst manifests.
    dcfg = load_json(ctx.data_v3 / "data_config.json")
    for split in ("train", "dev"):
        lst = (((dcfg.get(split) or [{}])[0]).get("manifest_path") or [None])[0]
        if not isinstance(lst, str) or not pathlib.Path(lst).is_file():
            raise DriverError(f"data_config.{split}.manifest_path missing after tokenization: {lst}")
    report["tokenization"] = out
    return out


# --------------------------------------------------------------------------- #
# Command builders + effective recipe
# --------------------------------------------------------------------------- #


def build_synth_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], *, model_dir: pathlib.Path,
    eval_dir: pathlib.Path, probes: pathlib.Path, outputs_dir: pathlib.Path, tag: str,
    lora_adapter: pathlib.Path | None = None,
) -> list[Any]:
    ev = cfg["eval"]
    repo_id = str(cfg["snapshots"]["omnivoice"]["repo_id"])
    revision = str(cfg["training"]["model_revision"])
    cmd: list[Any] = [
        sys.executable, train_dir / "v3_omnivoice_synth.py",
        "--model-dir", model_dir,
        "--model-id", repo_id,
        "--model-revision", revision,
        "--eval-dir", eval_dir,
        "--probes", probes,
        "--outputs-dir", outputs_dir,
        "--tag", tag,
        "--steps", int(ev["steps"]),
        "--seed", int(ev["seed"]),
        "--dtype", str(ev.get("dtype", "float16")),
    ]
    if lora_adapter is not None:
        cmd += ["--lora-adapter", lora_adapter]
    return cmd


def build_grade_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], *, v2_config_path: pathlib.Path,
    v3_config_path: pathlib.Path, eval_dir: pathlib.Path, probes: pathlib.Path,
    outputs_dir: pathlib.Path, models: list[str], base_model: str,
    candidate_model: str | None, report_kind: str, out: pathlib.Path,
    validation_out: pathlib.Path, grade_cache_dir: pathlib.Path, asr_dirs: dict[str, pathlib.Path],
) -> list[Any]:
    ev = cfg["eval"]
    cmd: list[Any] = [
        sys.executable, train_dir / "v3_eval.py", "grade",
        "--eval-dir", eval_dir, "--probes", probes, "--outputs-dir", outputs_dir,
        "--models", ",".join(models), "--base-model", base_model,
        "--report-kind", report_kind, "--out", out,
        "--validation-out", validation_out,
        "--grade-cache-dir", grade_cache_dir,
        "--v3-config", v3_config_path, "--frozen-config", v2_config_path,
        "--boot-seed", int(ev["boot_seed"]), "--boot-n", int(ev["boot_n"]),
        "--vegam-dir", asr_dirs["vegam_ml"], "--aksabar-dir", asr_dirs["aksabar_odia"],
        "--systran-dir", asr_dirs["systran_medium"],
        "--asr-device", "cuda",
        "--asr-compute-type", str(ev.get("asr_compute_type", "int8")),
        "--speaker-device", str(ev.get("speaker_device", "cuda")),
    ]
    if candidate_model is not None:
        cmd += ["--candidate-model", candidate_model]
    return cmd


def build_select_dev_cmd(train_dir: pathlib.Path, *, report: pathlib.Path, out: pathlib.Path, mode: str, base_model: str = BASE_TAG) -> list[Any]:
    return [
        sys.executable, train_dir / "v3_eval.py", "select-dev",
        "--report", report, "--out", out, "--mode", mode, "--base-model", base_model,
    ]


def build_kit_cmd(
    train_dir: pathlib.Path, cfg: dict[str, Any], *, v2_config_path: pathlib.Path,
    v3_config_path: pathlib.Path, eval_dir: pathlib.Path, probes: pathlib.Path,
    base_dir: pathlib.Path, cand_dir: pathlib.Path, out_dir: pathlib.Path,
    arm_a_label: str, arm_b_label: str, kinds: str, title: str, salt: str,
    force: bool = False,
) -> list[Any]:
    cmd: list[Any] = [
        sys.executable, train_dir / "v3_eval.py", "kit",
        "--eval-dir", eval_dir, "--frozen-config", v2_config_path,
        "--v3-config", v3_config_path, "--probes", probes,
        "--kinds", kinds, "--base-dir", base_dir, "--cand-dir", cand_dir,
        "--out-dir", out_dir, "--arm-a-label", arm_a_label, "--arm-b-label", arm_b_label,
        "--title", title, "--salt", salt,
        "--make-ab-script", train_dir.parent / "eval_indic_mio" / "make_ab_sheet.py",
    ]
    if force:
        cmd.append("--force")
    return cmd


def apply_recipe_overrides(recipe: dict[str, Any], *, model_dir: pathlib.Path, resume_from: pathlib.Path | None) -> dict[str, Any]:
    out = json.loads(json.dumps(recipe))
    out["init_from_checkpoint"] = str(model_dir)
    out["llm_name_or_path"] = str(model_dir)
    out["resume_from_checkpoint"] = str(resume_from) if resume_from is not None else None
    unknown = sorted(set(out) - set(MASTER_TRAINING_FIELDS))
    missing = sorted(set(RECIPE_REQUIRED_FIELDS) - set(out))
    if unknown or missing:
        raise DriverError(f"effective recipe key mismatch: unknown={unknown} missing={missing}")
    return out


def write_effective_recipe(cfg: dict[str, Any], train_dir: pathlib.Path, out_path: pathlib.Path, *, model_dir: pathlib.Path, resume_from: pathlib.Path | None) -> dict[str, Any]:
    recipe = validate_recipe(cfg, train_dir)
    effective = apply_recipe_overrides(recipe, model_dir=model_dir, resume_from=resume_from)
    atomic_write_json(out_path, effective)
    return effective


def accelerate_launch_prefix() -> list[str]:
    exe = shutil.which("accelerate")
    if exe:
        return [exe, "launch"]
    return [sys.executable, "-m", "accelerate.commands.launch"]


def build_train_cmd(cfg: dict[str, Any], *, effective_recipe: pathlib.Path, data_config: pathlib.Path, run_dir: pathlib.Path, prefix: list[str] | None = None) -> list[Any]:
    pref = list(prefix) if prefix is not None else accelerate_launch_prefix()
    return pref + [
        "--gpu_ids", "0", "--num_processes", "1",
        "-m", "omnivoice.cli.train",
        "--train_config", effective_recipe,
        "--data_config", data_config,
        "--output_dir", run_dir,
    ]


# --------------------------------------------------------------------------- #
# Checkpoints, training time cap, adapters, synth completeness
# --------------------------------------------------------------------------- #


def _ckpt_step(path: pathlib.Path) -> int | None:
    m = re.fullmatch(r"checkpoint-(\d+)", path.name)
    return int(m.group(1)) if m else None


def checkpoint_complete(path: pathlib.Path) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not path.is_dir():
        return False, ["not a directory"]
    for name in CKPT_REQUIRED_FILES:
        p = path / name
        if not p.is_file():
            reasons.append(f"missing {name}")
        elif p.stat().st_size <= 0:
            reasons.append(f"empty {name}")
    tc = path / "train_config.json"
    if tc.is_file() and tc.stat().st_size > 0:
        try:
            obj = json.loads(tc.read_text(encoding="utf-8-sig"))
            if not isinstance(obj, dict) or not obj:
                reasons.append("train_config.json is not a non-empty object")
        except Exception as exc:
            reasons.append(f"train_config.json invalid JSON: {type(exc).__name__}")
    for name in ("adapter_config.json", "tokenizer_config.json"):
        p = path / name
        if p.is_file() and p.stat().st_size > 0:
            try:
                json.loads(p.read_text(encoding="utf-8-sig"))
            except Exception as exc:
                reasons.append(f"{name} invalid JSON: {type(exc).__name__}")
    return (not reasons), reasons


def scan_checkpoints(run_dir: pathlib.Path, *, quarantine_incomplete: bool = False) -> tuple[dict[int, pathlib.Path], list[dict[str, Any]]]:
    complete: dict[int, pathlib.Path] = {}
    quarantined: list[dict[str, Any]] = []
    if not run_dir.is_dir():
        return complete, quarantined
    dirs = [p for p in sorted(run_dir.glob("checkpoint-*")) if p.is_dir()]
    for p in dirs:
        step = _ckpt_step(p)
        if step is None:
            continue
        ok, reasons = checkpoint_complete(p)
        if ok:
            complete[step] = p
            continue
        if quarantine_incomplete:
            target = p.with_name(p.name + ".incomplete")
            n = 1
            while target.exists():
                target = p.with_name(p.name + f".incomplete.{n}")
                n += 1
            try:
                os.replace(p, target)
            except Exception as exc:
                raise DriverError(f"failed to quarantine incomplete checkpoint {p}: {type(exc).__name__}: {exc}") from exc
            rec = {"dir": str(p), "quarantine": str(target), "reasons": reasons}
            quarantined.append(rec)
            log(f"WARN quarantined incomplete checkpoint {p.name}: {'; '.join(reasons)}")
    return complete, quarantined


def parse_losses_from_log(log_path: pathlib.Path) -> dict[str, Any]:
    lines: list[str] = []
    if log_path.is_file():
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    entries: list[dict[str, Any]] = []
    parse_errors = 0
    for line in lines:
        for m in LOSS_RE.finditer(line):
            step = int(m.group(1))
            token = m.group(2)
            try:
                val = float(token)
            except Exception:
                parse_errors += 1
                continue
            entries.append({"step": step, "loss": val})
    losses = [e["loss"] for e in entries]
    nonfinite = sum(1 for x in losses if not math.isfinite(x))
    return {
        "entries": entries,
        "losses": losses,
        "loss_steps": [e["step"] for e in entries],
        "nonfinite_losses": nonfinite,
        "parse_errors": parse_errors,
        "first_step_loss": losses[0] if losses else None,
        "last_step_loss": losses[-1] if losses else None,
    }


def check_training_summary(summary: dict[str, Any], *, expected_start: int | None = None) -> None:
    errors: list[str] = []
    status = summary.get("status")
    stop_reason = summary.get("stop_reason")
    start_step = int(summary.get("start_step", -1))
    end_step = int(summary.get("end_step", -1))
    target = int(summary.get("schedule_steps", -1))
    if status not in ("ok", "incomplete"):
        errors.append(f"status={status!r}")
    if stop_reason not in ("max_steps", "time_budget"):
        errors.append(f"stop_reason={stop_reason!r}")
    if start_step < 0 or end_step < start_step:
        errors.append(f"bad steps {start_step}->{end_step}")
    if int(summary.get("new_steps", -1)) != end_step - start_step:
        errors.append("new_steps != end_step - start_step")
    if target <= 0 or end_step > target:
        errors.append(f"end_step {end_step} outside schedule {target}")
    if stop_reason == "max_steps":
        if status != "ok" or end_step != target:
            errors.append("max_steps summary must have status=ok and end_step=schedule_steps")
    if stop_reason == "time_budget":
        if status != "incomplete" or end_step >= target:
            errors.append("time_budget summary must have status=incomplete and end_step<schedule_steps")
    if expected_start is not None and start_step != int(expected_start):
        errors.append(f"start_step {start_step} != expected {expected_start}")
    if int(summary.get("nonfinite_losses", 1)) != 0:
        errors.append(f"nonfinite_losses={summary.get('nonfinite_losses')}")
    if int(summary.get("parse_errors", 1)) != 0:
        errors.append(f"parse_errors={summary.get('parse_errors')}")
    losses = summary.get("losses") or []
    if not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in losses):
        errors.append("non-finite loss value in summary")
    logging_steps = int(summary.get("logging_steps", 10) or 10)
    if (end_step - start_step) >= logging_steps and not losses:
        errors.append("no train/loss lines parsed from training log")
    save_every = int(summary.get("save_every", 0) or 0)
    if save_every > 0 and end_step > 0 and end_step % save_every != 0:
        errors.append(f"end_step {end_step} is not a saved checkpoint boundary ({save_every})")
    if errors:
        raise DriverError("training summary gates FAILED: " + "; ".join(errors))


def _terminate_process_group(proc: subprocess.Popen[Any]) -> None:
    if os.name != "nt":
        try:
            pgid = os.getpgid(proc.pid)
        except Exception:
            pgid = None
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGTERM)
            except ProcessLookupError:
                return
            except Exception as exc:
                log(f"WARN SIGTERM process group failed: {type(exc).__name__}: {exc}")
        try:
            proc.wait(timeout=30)
            return
        except subprocess.TimeoutExpired:
            pass
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except Exception:
                pass
    else:
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.wait(timeout=30)
            return
        except subprocess.TimeoutExpired:
            pass
        try:
            proc.kill()
        except Exception:
            pass


def launch_training_with_time_cap(
    cmd: list[Any], *, env: dict[str, str], cwd: pathlib.Path, log_path: pathlib.Path,
    timeout_s: float,
) -> dict[str, Any]:
    """Run trainer in a child process group; kill group on time cap; tee log."""
    cmd_s = [str(x) for x in cmd]
    log(f"$ {' '.join(cmd_s)} (time_cap={timeout_s / 60.0:.1f} min)")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logf = log_path.open("w", encoding="utf-8")
    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd),
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True
    else:
        popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    started = time.monotonic()
    deadline = started + timeout_s
    proc = subprocess.Popen(cmd_s, **popen_kwargs)
    assert proc.stdout is not None

    def _pump() -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                logf.write(line)
                logf.flush()
        finally:
            try:
                logf.flush()
            except Exception:
                pass

    pump = threading.Thread(target=_pump, daemon=True)
    pump.start()
    timed_out = False
    try:
        while proc.poll() is None:
            if time.monotonic() >= deadline:
                timed_out = True
                log(f"training time cap reached ({timeout_s / 60.0:.1f} min); terminating process group")
                _terminate_process_group(proc)
                break
            time.sleep(0.5)
        rc = proc.wait()
    finally:
        pump.join(timeout=20)
        try:
            logf.close()
        except Exception:
            pass
    elapsed = round(time.monotonic() - started, 2)
    log(f"[train exit={rc} timed_out={timed_out} elapsed={elapsed}s]")
    return {
        "cmd": cmd_s,
        "returncode": int(rc),
        "timed_out": timed_out,
        "elapsed_s": elapsed,
        "log_path": str(log_path),
    }


def _summary_brief(summary: dict[str, Any], path: pathlib.Path) -> dict[str, Any]:
    keep = (
        "status", "stop_reason", "start_step", "end_step", "new_steps", "max_steps",
        "schedule_steps", "save_every", "time_cap_minutes", "timed_out", "returncode",
        "invocation_elapsed_s", "cumulative_train_elapsed_s", "first_step_loss",
        "last_step_loss", "nonfinite_losses", "parse_errors", "logging_steps",
        "resumed_from", "effective_recipe", "effective_recipe_sha256",
        "checkpoint_steps", "quarantined",
    )
    out = {k: summary.get(k) for k in keep if k in summary}
    out["summary_path"] = str(path)
    out["loss_count"] = len(summary.get("losses") or [])
    return out


def export_adapter(export_dir: pathlib.Path, src_dir: pathlib.Path, *, tag: str, step: int) -> dict[str, Any]:
    """Copy only PEFT adapter files + manifest (small handoff artifact)."""
    manifest_path = export_dir / "export_manifest.json"
    if manifest_path.is_file():
        try:
            old = load_json(manifest_path)
            ok = True
            for name, sha in (old.get("adapter_files_sha256") or {}).items():
                p = export_dir / name
                if not p.is_file() or sha256_file(p) != sha:
                    ok = False
                    break
            if ok and set(old.get("adapter_files_sha256") or {}) == set(ADAPTER_FILES):
                return old
        except Exception:
            pass
    for name in ADAPTER_FILES:
        src = src_dir / name
        if not src.is_file() or src.stat().st_size <= 0:
            raise DriverError(f"adapter file missing in {src_dir}: {name}")
    if export_dir.exists():
        shutil.rmtree(export_dir)
    export_dir.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    sizes: dict[str, int] = {}
    for name in ADAPTER_FILES:
        src = src_dir / name
        dst = export_dir / name
        shutil.copy2(src, dst)
        hashes[name] = sha256_file(dst)
        sizes[name] = dst.stat().st_size
    manifest = {
        "schema_version": 1,
        "tag": tag,
        "checkpoint_step": int(step),
        "source_checkpoint": str(src_dir),
        "adapter_files_sha256": hashes,
        "adapter_files_sizes": sizes,
        "created_utc": utc_now(),
    }
    atomic_write_json(manifest_path, manifest)
    return manifest


def verify_export_adapter(export_dir: pathlib.Path) -> dict[str, Any]:
    manifest = load_json(export_dir / "export_manifest.json")
    hashes = manifest.get("adapter_files_sha256") or {}
    if set(hashes) != set(ADAPTER_FILES):
        raise DriverError(f"adapter export manifest incomplete: {export_dir}")
    for name in ADAPTER_FILES:
        p = export_dir / name
        if not p.is_file() or p.stat().st_size <= 0:
            raise DriverError(f"adapter export missing file: {p}")
        if sha256_file(p) != hashes[name]:
            raise DriverError(f"adapter export hash mismatch: {p}")
    return manifest


def export_grid_adapters(ctx: "Ctx", report: dict[str, Any], complete: dict[int, pathlib.Path]) -> list[str]:
    grid = sorted(int(x) for x in ctx.cfg["training"]["dev_eval_steps"])
    tags: list[str] = []
    for step in grid:
        if step not in complete:
            continue
        tag = ckpt_tag(step)
        try:
            export_adapter(ctx.exports_dir / tag, complete[step], tag=tag, step=step)
            tags.append(tag)
        except Exception as exc:
            if isinstance(exc, DriverError):
                raise
            raise DriverError(f"failed to export adapter {tag}: {type(exc).__name__}: {exc}") from exc
    if tags:
        report["exported_adapters"] = tags
    return tags


def run_training_to_schedule(ctx: "Ctx", report: dict[str, Any]) -> tuple[dict[str, Any], int]:
    tr = ctx.cfg["training"]
    target = int(tr["schedule_steps"])
    save_every = int(tr["save_every"])
    overwrite_minutes = getattr(ctx.args, "max_minutes_train", None)
    max_minutes = float(overwrite_minutes if overwrite_minutes is not None else tr["max_minutes"])
    if max_minutes <= 0:
        raise DriverError("training time cap must be > 0 minutes")
    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    complete, quarantined = scan_checkpoints(ctx.run_dir, quarantine_incomplete=True)
    summary_path = ctx.run_dir / "run_summary.json"
    max_complete = max(complete) if complete else 0
    if max_complete >= target:
        if not summary_path.is_file():
            raise DriverError(f"checkpoint-{max_complete} exists but {summary_path} is missing; refuse to guess")
        summary = load_json(summary_path)
        check_training_summary(summary)
        if int(summary.get("end_step", -1)) < target:
            raise DriverError(f"summary end_step {summary.get('end_step')} < completed checkpoint {max_complete}")
        export_grid_adapters(ctx, report, complete)
        report["training"]["run"] = _summary_brief(summary, summary_path)
        log(f"training already complete at step {summary.get('end_step')} >= {target}; reusing")
        return summary, int(summary["end_step"])

    start_step = max_complete
    resume_path = complete[max_complete] if max_complete > 0 else None
    if start_step > 0 and resume_path is None:
        raise DriverError("internal error: resume step without checkpoint path")
    if resume_path is not None:
        ok, reasons = checkpoint_complete(resume_path)
        if not ok:
            raise DriverError(f"resume checkpoint incomplete: {resume_path}: {reasons}")
    model_dir = ctx.workdir / "models" / str(ctx.cfg["snapshots"]["omnivoice"]["dir_name"])
    if not model_dir.is_dir():
        raise DriverError(f"local OmniVoice snapshot dir missing: {model_dir}")
    effective_path = ctx.run_dir / "effective_recipe.json"
    write_effective_recipe(
        ctx.cfg, ctx.train_dir, effective_path, model_dir=model_dir, resume_from=resume_path
    )
    effective_sha = sha256_file(effective_path)
    data_config = ctx.data_v3 / "data_config.json"
    if not data_config.is_file():
        raise DriverError(f"v3 data_config missing: {data_config}")
    cmd = build_train_cmd(
        ctx.cfg, effective_recipe=effective_path, data_config=data_config, run_dir=ctx.run_dir
    )
    log_path = ctx.log_path("train_train.log")
    previous_summary = load_json(summary_path) if summary_path.is_file() else None
    prev_cumulative = 0.0
    history: list[dict[str, Any]] = []
    if isinstance(previous_summary, dict):
        prev_cumulative = float(previous_summary.get("cumulative_train_elapsed_s", 0.0) or 0.0)
        history = list(previous_summary.get("history") or [])
        history.append({
            "start_step": previous_summary.get("start_step"),
            "end_step": previous_summary.get("end_step"),
            "stop_reason": previous_summary.get("stop_reason"),
            "elapsed_s": previous_summary.get("invocation_elapsed_s"),
        })
    launch = launch_training_with_time_cap(
        cmd, env=ctx.env, cwd=ctx.train_dir, log_path=log_path, timeout_s=max_minutes * 60.0
    )
    complete2, quarantined2 = scan_checkpoints(ctx.run_dir, quarantine_incomplete=True)
    quarantined = quarantined + quarantined2
    if not launch["timed_out"] and launch["returncode"] != 0:
        raise DriverError(
            f"training failed rc={launch['returncode']}; log: {log_path}\n"
            f"last output: {_tail_text(log_path)}"
        )
    end_step = max(complete2) if complete2 else 0
    if end_step < start_step:
        raise DriverError(f"training checkpoint regressed: {start_step} -> {end_step}")
    if not launch["timed_out"] and launch["returncode"] == 0 and end_step < target:
        raise DriverError(
            f"trainer exited rc=0 but latest complete checkpoint is step {end_step} < {target}; "
            "refusing to guess; inspect logs"
        )
    losses = parse_losses_from_log(log_path)
    new_steps = end_step - start_step
    if end_step >= target:
        status, stop_reason = "ok", "max_steps"
    else:
        status, stop_reason = "incomplete", "time_budget"
    recipe = validate_recipe(ctx.cfg, ctx.train_dir)
    summary = {
        "schema_version": 1,
        "created_utc": utc_now(),
        "status": status,
        "stop_reason": stop_reason,
        "start_step": start_step,
        "end_step": end_step,
        "new_steps": new_steps,
        "max_steps": target,
        "schedule_steps": target,
        "save_every": save_every,
        "logging_steps": int(recipe.get("logging_steps", 10)),
        "time_cap_minutes": max_minutes,
        "timed_out": bool(launch["timed_out"]),
        "returncode": int(launch["returncode"]),
        "invocation_elapsed_s": launch["elapsed_s"],
        "cumulative_train_elapsed_s": round(prev_cumulative + float(launch["elapsed_s"]), 2),
        "losses": losses["losses"],
        "loss_steps": losses["loss_steps"],
        "first_step_loss": losses["first_step_loss"],
        "last_step_loss": losses["last_step_loss"],
        "nonfinite_losses": losses["nonfinite_losses"],
        "parse_errors": losses["parse_errors"],
        "checkpoint_steps": sorted(complete2),
        "quarantined": quarantined,
        "resumed_from": str(resume_path) if resume_path else None,
        "effective_recipe": str(effective_path),
        "effective_recipe_sha256": effective_sha,
        "source_recipe_sha256": ctx.cfg["training"]["recipe_sha256"],
        "data_config": str(data_config),
        "train_log": str(log_path),
        "gpu_name": (report.get("runtime") or {}).get("gpu_name"),
        "history": history,
    }
    check_training_summary(summary, expected_start=start_step)
    atomic_write_json(summary_path, summary)
    export_grid_adapters(ctx, report, complete2)
    report["training"]["run"] = _summary_brief(summary, summary_path)
    log(
        f"training run done: step {start_step}->{end_step}/{target} "
        f"reason={stop_reason} elapsed={launch['elapsed_s']}s"
    )
    return summary, end_step


def _tail_text(path: pathlib.Path, n: int = 20) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n:])
    except Exception:
        return ""


def read_probe_ids(path: pathlib.Path) -> list[str]:
    probes = load_json(path)
    if not isinstance(probes, list) or not probes:
        raise DriverError(f"probes file empty or not a list: {path}")
    ids: list[str] = []
    for p in probes:
        if not isinstance(p, dict) or not p.get("id"):
            raise DriverError(f"probe entry missing id in {path}")
        ids.append(str(p["id"]))
    if len(set(ids)) != len(ids):
        raise DriverError(f"duplicate probe ids in {path}")
    return ids


def ckpt_tag(step: int) -> str:
    return f"ckpt_step_{int(step)}"


def verify_synth_complete(
    outdir: pathlib.Path, expected_ids: list[str], *, expected_engine: str | None = None,
    expected_probes_sha: str | None = None, expected_adapter_sha: dict[str, str] | None = None,
) -> bool:
    report_path = outdir / "synth_report.json"
    if not report_path.is_file():
        return False
    try:
        report = load_json(report_path)
    except Exception:
        return False
    if int(report.get("failed", 1)) != 0:
        return False
    if int(report.get("total", -1)) != len(expected_ids):
        return False
    if int(report.get("done", 0)) + int(report.get("skipped_existing", 0)) != len(expected_ids):
        return False
    if expected_engine is not None and report.get("engine") != expected_engine:
        return False
    if expected_probes_sha is not None and report.get("probes_sha256") != expected_probes_sha:
        return False
    if expected_adapter_sha is not None and report.get("lora_adapter_sha256") != expected_adapter_sha:
        return False
    if expected_engine == "omnivoice_zero_shot" and report.get("lora_adapter") is not None:
        return False
    for pid in expected_ids:
        wav = outdir / f"{pid}.wav"
        meta = outdir / f"{pid}.json"
        if not wav.is_file() or wav.stat().st_size <= 1000 or not meta.is_file():
            return False
    return True


def _probe_language_count(probes_path: pathlib.Path) -> dict[str, int]:
    probes = load_json(probes_path)
    counts: dict[str, int] = {}
    if isinstance(probes, list):
        for p in probes:
            lang = str((p or {}).get("language") or (p or {}).get("lang") or "?")
            counts[lang] = counts.get(lang, 0) + 1
    return counts


# --------------------------------------------------------------------------- #
# Dev synthesis + v3 grading + selection
# --------------------------------------------------------------------------- #


def run_dev_pipeline(ctx: "Ctx", report: dict[str, Any], *, end_step: int) -> dict[str, Any]:
    probes_path = ctx.data_dir / "dev" / "dev_probes.json"
    if not probes_path.is_file():
        raise DriverError(f"dev probes missing: {probes_path}")
    expected_ids = read_probe_ids(probes_path)
    probes_sha = sha256_file(probes_path)
    complete, _quar = scan_checkpoints(ctx.run_dir, quarantine_incomplete=False)
    grid = sorted(int(x) for x in ctx.cfg["training"]["dev_eval_steps"])
    steps = [s for s in grid if s <= int(end_step)]
    if not steps:
        raise DriverError(f"no dev grid steps available for end_step={end_step}")
    model_dir = ctx.workdir / "models" / str(ctx.cfg["snapshots"]["omnivoice"]["dir_name"])
    if not model_dir.is_dir():
        raise DriverError(f"local OmniVoice snapshot dir missing: {model_dir}")
    tags = [BASE_TAG] + [ckpt_tag(s) for s in steps]
    adapter_dirs: dict[str, pathlib.Path | None] = {BASE_TAG: None}
    adapter_hashes: dict[str, dict[str, str] | None] = {BASE_TAG: None}
    export_manifests: dict[str, Any] = {}
    for s in steps:
        tag = ckpt_tag(s)
        export_dir = ctx.exports_dir / tag
        try:
            if (export_dir / "export_manifest.json").is_file():
                man = verify_export_adapter(export_dir)
            elif s in complete:
                man = export_adapter(export_dir, complete[s], tag=tag, step=s)
            else:
                raise DriverError(f"no complete checkpoint or verified adapter export for {tag}")
        except DriverError:
            if verify_synth_complete(ctx.dev_outputs / tag, expected_ids, expected_engine="omnivoice_v3_lora", expected_probes_sha=probes_sha):
                adapter_dirs[tag] = None
                adapter_hashes[tag] = None
                export_manifests[tag] = {"tag": tag, "checkpoint_step": s, "note": "dev outputs reused"}
                log(f"dev synth already complete for {tag}; adapter not needed for grading")
                continue
            raise
        adapter_dirs[tag] = export_dir
        adapter_hashes[tag] = man["adapter_files_sha256"]
        export_manifests[tag] = man

    for tag in tags:
        outdir = ctx.dev_outputs / tag
        if tag == BASE_TAG:
            engine = "omnivoice_zero_shot"
            exp_adapter = None
            adapter_dir = None
        else:
            engine = "omnivoice_v3_lora"
            exp_adapter = adapter_hashes.get(tag)
            adapter_dir = adapter_dirs.get(tag)
        if verify_synth_complete(
            outdir, expected_ids, expected_engine=engine, expected_probes_sha=probes_sha,
            expected_adapter_sha=exp_adapter,
        ):
            log(f"dev synth already complete: {tag}")
            continue
        if tag != BASE_TAG and adapter_dir is None:
            raise DriverError(f"dev synth for {tag} missing outputs and no adapter dir available")
        t0 = time.monotonic()
        cmd = build_synth_cmd(
            ctx.train_dir, ctx.cfg, model_dir=model_dir, eval_dir=ctx.data_dir,
            probes=probes_path, outputs_dir=ctx.dev_outputs, tag=tag, lora_adapter=adapter_dir,
        )
        run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"synth_dev_{tag}.log"))
        if not verify_synth_complete(
            outdir, expected_ids, expected_engine=engine, expected_probes_sha=probes_sha,
            expected_adapter_sha=exp_adapter,
        ):
            raise DriverError(f"dev synth incomplete/invalid after run: {outdir}")
        report.setdefault("dev_synth_s", {})[tag] = round(time.monotonic() - t0, 2)

    v2_cfg = _repo_path(ctx.train_dir, V2_CONFIG_REL)
    asr_dirs = ctx.asr_dirs()
    grade_out = ctx.workdir / "reports" / "dev_grade_selection.json"
    decision_out = ctx.workdir / "reports" / "dev_decision_selection.json"
    validation_out = ctx.workdir / "reports" / "asr_validation_dev.json"
    grade_reuse = False
    if grade_out.is_file():
        try:
            old = load_json(grade_out)
            if (
                old.get("report_kind") == "dev"
                and set((old.get("models") or {}).keys()) == set(tags)
                and old.get("probes_sha256") == probes_sha
                and old.get("pipeline") == "v3_omnivoice_lora"
            ):
                grade_reuse = True
                log(f"dev grade already complete for models={tags}; reusing {grade_out.name}")
        except Exception:
            grade_reuse = False
    if not grade_reuse:
        t0 = time.monotonic()
        cmd = build_grade_cmd(
            ctx.train_dir, ctx.cfg, v2_config_path=v2_cfg, v3_config_path=ctx.config_path,
            eval_dir=ctx.eval_dir, probes=probes_path, outputs_dir=ctx.dev_outputs,
            models=tags, base_model=BASE_TAG, candidate_model=None, report_kind="dev",
            out=grade_out, validation_out=validation_out, grade_cache_dir=ctx.grade_cache_dir,
            asr_dirs=asr_dirs,
        )
        run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("grade_dev.log"), allowed=(0,))
        report.setdefault("stages", {})["grade_dev"] = {"elapsed_s": round(time.monotonic() - t0, 2)}
    grade_report = load_json(grade_out)
    if grade_report.get("report_kind") != "dev":
        raise DriverError(f"dev grade report kind unexpected: {grade_report.get('report_kind')}")
    if grade_report.get("probes_sha256") != probes_sha:
        raise DriverError("dev grade report probes_sha256 mismatch")
    if set((grade_report.get("models") or {}).keys()) != set(tags):
        raise DriverError(f"dev grade report models mismatch: {sorted((grade_report.get('models') or {}).keys())}")

    t0 = time.monotonic()
    run_cmd(
        build_select_dev_cmd(ctx.train_dir, report=grade_out, out=decision_out, mode="selection", base_model=BASE_TAG),
        env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("select_dev_selection.log"),
    )
    report.setdefault("stages", {})["select_dev"] = {"elapsed_s": round(time.monotonic() - t0, 2)}
    decision = load_json(decision_out)
    selected = decision.get("selected_model")
    selected_step: int | None = None
    selected_manifest: dict[str, Any] | None = None
    if decision.get("verdict") == "promote_candidate":
        if not selected or selected == BASE_TAG:
            raise DriverError(f"promote_candidate verdict with invalid selected_model {selected!r}")
        tag_to_step = {ckpt_tag(s): s for s in steps}
        if selected not in tag_to_step:
            raise DriverError(f"selected model {selected!r} not in dev grid tags {tags}")
        selected_step = tag_to_step[selected]
        selected_export_dir = ctx.exports_dir / str(selected)
        if (selected_export_dir / "export_manifest.json").is_file():
            selected_manifest = verify_export_adapter(selected_export_dir)
        elif selected_step in complete:
            selected_manifest = export_adapter(selected_export_dir, complete[selected_step], tag=str(selected), step=selected_step)
        else:
            raise DriverError(f"selected adapter export missing and checkpoint {selected_step} unavailable")
    elif decision.get("verdict") == "keep_base":
        selected = None
        log("dev selection verdict=keep_base; no candidate exported")
    else:
        raise DriverError(f"unexpected dev selection verdict: {decision.get('verdict')!r}")

    brief_models = {
        m: {"summary": ((grade_report.get("models") or {}).get(m) or {}).get("summary")}
        for m in tags
    }
    report.setdefault("decisions", {})["selection"] = {
        "grade_report": str(grade_out),
        "decision_path": str(decision_out),
        "validation_report": str(validation_out),
        "tags": tags,
        "steps": steps,
        "end_step": int(end_step),
        "verdict": decision.get("verdict"),
        "selected_model": selected,
        "selected_step": selected_step,
        "candidates": {
            k: {"eligible": v.get("eligible"), "reasons": v.get("reasons")}
            for k, v in (decision.get("candidates") or {}).items()
        },
        "model_summaries": brief_models,
        "exports": export_manifests,
    }
    if selected_manifest is not None:
        report["decisions"]["selection"]["selected_export"] = selected_manifest
    log(
        f"dev selection: verdict={decision.get('verdict')} selected={selected} "
        f"steps={steps}"
    )
    return {
        "grade_report": str(grade_out),
        "decision_path": str(decision_out),
        "decision": decision,
        "selected_model": selected,
        "selected_step": selected_step,
        "selected_export_dir": str(ctx.exports_dir / str(selected)) if selected else None,
        "selected_manifest": selected_manifest,
        "tags": tags,
        "steps": steps,
        "probes_sha256": probes_sha,
    }


# --------------------------------------------------------------------------- #
# Frozen fresh/spot pipeline + blind kit + final verdict
# --------------------------------------------------------------------------- #


def verify_frozen_report(
    report: dict[str, Any], *, kind: str, probes_path: pathlib.Path, probes_sha: str,
    cfg: dict[str, Any], freeze_info: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    if not isinstance(report, dict):
        raise DriverError(f"{kind} grade report is not an object")
    if report.get("pipeline") != "v3_omnivoice_lora":
        errors.append(f"pipeline={report.get('pipeline')!r}")
    if report.get("report_kind") != kind:
        errors.append(f"report_kind={report.get('report_kind')!r} != {kind!r}")
    if report.get("probes_sha256") != probes_sha:
        errors.append("probes_sha256 mismatch")
    if report.get("freeze_sha256") != freeze_info.get("freeze_sha256"):
        errors.append("freeze_sha256 mismatch")
    if report.get("v2_config_sha256") != freeze_info.get("config_sha256"):
        errors.append("v2_config_sha256 mismatch")
    if report.get("base_model") != BASE_TAG:
        errors.append(f"base_model={report.get('base_model')!r} != {BASE_TAG!r}")
    if report.get("candidate_model") != CANDIDATE_TAG:
        errors.append(f"candidate_model={report.get('candidate_model')!r} != {CANDIDATE_TAG!r}")
    gates = report.get("gates")
    gate_key = "fresh_gates" if kind == "fresh" else "retention_gates"
    if kind == "fresh" and report.get("fresh_gates") != gates:
        errors.append("fresh_gates != gates")
    if kind == "spotcheck" and report.get("retention_gates") != gates:
        errors.append("retention_gates != gates")
    if not isinstance(gates, dict):
        errors.append(f"{kind} report gates missing")
        gates = {}
    passed = gates.get("passed")
    if not isinstance(passed, bool):
        errors.append("gates.passed must be boolean")
    if gates.get("verdict") != ("PASS" if passed else "FAIL"):
        errors.append(f"gates.verdict {gates.get('verdict')!r} inconsistent with passed={passed!r}")
    checks = gates.get("checks")
    failed_expected = None
    if isinstance(checks, list):
        failed_expected = sorted(str(c.get("name")) for c in checks if isinstance(c, dict) and not c.get("passed"))
        if sorted(str(x) for x in (gates.get("failed") or [])) != failed_expected:
            errors.append("gates.failed does not match failed checks")
    else:
        errors.append("gates.checks missing/not a list")
    validation = report.get("asr_validation")
    if not isinstance(validation, dict) or not validation:
        errors.append("asr_validation missing")
        validation = {}
    for key, expected in (
        ("probes_sha256", probes_sha),
        ("freeze_sha256", freeze_info.get("freeze_sha256")),
        ("v2_config_sha256", freeze_info.get("config_sha256")),
    ):
        if validation.get(key) != expected:
            errors.append(f"asr_validation.{key} mismatch")
    if not isinstance(validation.get("trusted_languages"), list):
        errors.append("asr_validation.trusted_languages missing/not a list")
    if not isinstance(validation.get("untrusted_languages"), list):
        errors.append("asr_validation.untrusted_languages missing/not a list")
    if not isinstance(validation.get("per_language"), dict):
        errors.append("asr_validation.per_language missing/not an object")
    if not isinstance(validation.get("thresholds"), dict):
        errors.append("asr_validation.thresholds missing/not an object")
    expected_ids = read_probe_ids(probes_path)
    models = report.get("models")
    if not isinstance(models, dict):
        errors.append("models missing/not an object")
    else:
        for model in (BASE_TAG, CANDIDATE_TAG):
            if model not in models:
                errors.append(f"models missing {model}")
    if errors:
        raise DriverError(f"{kind} grade report verification FAILED: " + "; ".join(errors))
    return {
        "report_kind": kind,
        "passed": bool(gates.get("passed")),
        "verdict": gates.get("verdict"),
        "failed": list(gates.get("failed") or []),
        "probe_count": len(expected_ids),
        "trusted_languages": list(validation.get("trusted_languages") or []),
        "untrusted_languages": list(validation.get("untrusted_languages") or []),
        "gates": gates,
    }


def gate_brief(report_obj: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(report_obj, dict):
        return None
    gates = report_obj.get("gates")
    if not isinstance(gates, dict):
        return None
    return {
        "verdict": gates.get("verdict"),
        "passed": gates.get("passed"),
        "failed": list(gates.get("failed") or []),
        "checks": gates.get("checks"),
        "v3_asr_validation": gates.get("v3_asr_validation"),
    }


def _run_synth_if_needed(
    ctx: "Ctx", report: dict[str, Any], *, kind: str, probes_path: pathlib.Path,
    eval_dir: pathlib.Path, outputs_root: pathlib.Path, tag: str, adapter_dir: pathlib.Path | None,
    adapter_sha: dict[str, str] | None, expected_ids: list[str], probes_sha: str,
) -> None:
    model_dir = ctx.workdir / "models" / str(ctx.cfg["snapshots"]["omnivoice"]["dir_name"])
    engine = "omnivoice_zero_shot" if tag == BASE_TAG else "omnivoice_v3_lora"
    outdir = outputs_root / tag
    if verify_synth_complete(
        outdir, expected_ids, expected_engine=engine, expected_probes_sha=probes_sha,
        expected_adapter_sha=adapter_sha,
    ):
        log(f"{kind} synth already complete: {tag}")
        return
    if tag != BASE_TAG and adapter_dir is None:
        raise DriverError(f"{kind} synth {tag} missing outputs and no adapter dir")
    t0 = time.monotonic()
    cmd = build_synth_cmd(
        ctx.train_dir, ctx.cfg, model_dir=model_dir, eval_dir=eval_dir, probes=probes_path,
        outputs_dir=outputs_root, tag=tag, lora_adapter=adapter_dir if tag != BASE_TAG else None,
    )
    run_cmd(
        cmd, env=ctx.env, cwd=ctx.train_dir,
        log_path=ctx.log_path(f"synth_{kind}_{tag}.log"),
    )
    if not verify_synth_complete(
        outdir, expected_ids, expected_engine=engine, expected_probes_sha=probes_sha,
        expected_adapter_sha=adapter_sha,
    ):
        raise DriverError(f"{kind} synth incomplete/invalid after run: {outdir}")
    report.setdefault("stages", {})[f"synth_{kind}_{tag}"] = {
        "elapsed_s": round(time.monotonic() - t0, 2), "tag": tag,
        "engine": engine, "probes": len(expected_ids),
    }


def _run_frozen_kind(
    ctx: "Ctx", report: dict[str, Any], *, kind: str, probes_rel: str,
    outputs_root: pathlib.Path, adapter_dir: pathlib.Path,
    adapter_manifest: dict[str, Any], freeze_info: dict[str, Any],
) -> dict[str, Any]:
    probes_path = ctx.eval_dir / probes_rel
    if not probes_path.is_file():
        raise DriverError(f"{kind} probes missing: {probes_path}")
    expected_id_list = read_probe_ids(probes_path)
    probes_sha = sha256_file(probes_path)
    if kind == "fresh" and probes_sha != ctx.cfg["freeze"]["probes_sha256"]:
        raise DriverError("fresh probes SHA does not match pinned freeze.probes_sha256")
    if kind == "spotcheck" and probes_sha != ctx.cfg["freeze"]["spotcheck_probes_sha256"]:
        raise DriverError("spotcheck probes SHA does not match pinned freeze.spotcheck_probes_sha256")
    adapter_sha = adapter_manifest["adapter_files_sha256"]
    _run_synth_if_needed(
        ctx, report, kind=kind, probes_path=probes_path, eval_dir=ctx.eval_dir,
        outputs_root=outputs_root, tag=BASE_TAG, adapter_dir=None, adapter_sha=None,
        expected_ids=expected_id_list, probes_sha=probes_sha,
    )
    _run_synth_if_needed(
        ctx, report, kind=kind, probes_path=probes_path, eval_dir=ctx.eval_dir,
        outputs_root=outputs_root, tag=CANDIDATE_TAG, adapter_dir=adapter_dir,
        adapter_sha=adapter_sha, expected_ids=expected_id_list, probes_sha=probes_sha,
    )
    v2_config_path = _repo_path(ctx.train_dir, V2_CONFIG_REL)
    out_report = ctx.workdir / "reports" / f"{kind}_grade.json"
    validation_out = ctx.workdir / "reports" / f"asr_validation_{kind}.json"
    cache_dir = ctx.grade_cache_dir / kind
    t0 = time.monotonic()
    cmd = build_grade_cmd(
        ctx.train_dir, ctx.cfg, v2_config_path=v2_config_path, v3_config_path=ctx.config_path,
        eval_dir=ctx.eval_dir, probes=probes_path, outputs_dir=outputs_root,
        models=[BASE_TAG, CANDIDATE_TAG], base_model=BASE_TAG, candidate_model=CANDIDATE_TAG,
        report_kind=kind, out=out_report, validation_out=validation_out,
        grade_cache_dir=cache_dir, asr_dirs=ctx.asr_dirs(),
    )
    res = run_cmd(
        cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path(f"grade_{kind}.log"),
        allowed=(0, 2),
    )
    report.setdefault("stages", {})[f"grade_{kind}"] = {
        "returncode": res["returncode"], "elapsed_s": res["elapsed_s"],
    }
    grade_report = load_json(out_report)
    verified = verify_frozen_report(
        grade_report, kind=kind, probes_path=probes_path, probes_sha=probes_sha,
        cfg=ctx.cfg, freeze_info=freeze_info,
    )
    passed = bool(verified["passed"])
    if passed and res["returncode"] != 0:
        raise DriverError(
            f"{kind} gates passed but v3_eval grade exited rc={res['returncode']}; refusing inconsistent result"
        )
    if (not passed) and res["returncode"] != 2:
        raise DriverError(
            f"{kind} gates failed but v3_eval grade exited rc={res['returncode']} (expected 2)"
        )
    if not validation_out.is_file():
        raise DriverError(f"{kind} ASR validation report missing after grade: {validation_out}")
    val_report = load_json(validation_out)
    if val_report.get("probes_sha256") != probes_sha or val_report.get("freeze_sha256") != freeze_info["freeze_sha256"]:
        raise DriverError(f"{kind} ASR validation report binding mismatch: {validation_out}")
    brief = {
        "report_path": str(out_report),
        "report_sha256": sha256_file(out_report),
        "validation_report": str(validation_out),
        "validation_sha256": sha256_file(validation_out),
        "grade_returncode": int(res["returncode"]),
        "passed": passed,
        "verdict": verified["verdict"],
        "failed": verified["failed"],
        "probe_count": verified["probe_count"],
        "trusted_languages": verified["trusted_languages"],
        "untrusted_languages": verified["untrusted_languages"],
        "probes_path": str(probes_path),
        "probes_sha256": probes_sha,
    }
    report.setdefault("frozen", {})[kind] = brief
    log(
        f"{kind} grade: verdict={verified['verdict']} passed={passed} "
        f"failed={verified['failed']} trusted={verified['trusted_languages']}"
    )
    return {"brief": brief, "report": grade_report, "gates": verified.get("gates")}


def _build_kit_if_needed(
    ctx: "Ctx", report: dict[str, Any], *, probes_path: pathlib.Path,
    fresh_outputs: pathlib.Path,
) -> dict[str, Any]:
    ev = ctx.cfg["eval"]
    kit_dir = ctx.workdir / "listener_kit_v3"
    if (kit_dir / "build_report.json").is_file() and (kit_dir / "ab_answer_key.json").is_file():
        log(f"blind kit already complete: {kit_dir}")
        report["listener_kit"] = {"dir": str(kit_dir), "reused": True}
        return {"dir": str(kit_dir), "reused": True}
    force = kit_dir.exists() and any(kit_dir.iterdir())
    v2_config_path = _repo_path(ctx.train_dir, V2_CONFIG_REL)
    arm_a = str(ev.get("kit_arm_a_label") or BASE_TAG)
    arm_b = str(ev.get("kit_arm_b_label") or CANDIDATE_TAG)
    t0 = time.monotonic()
    cmd = build_kit_cmd(
        ctx.train_dir, ctx.cfg, v2_config_path=v2_config_path, v3_config_path=ctx.config_path,
        eval_dir=ctx.eval_dir, probes=probes_path,
        base_dir=fresh_outputs / BASE_TAG, cand_dir=fresh_outputs / CANDIDATE_TAG,
        out_dir=kit_dir, arm_a_label=arm_a, arm_b_label=arm_b,
        kinds=str(ev["kit_kinds"]), title=str(ev["kit_title"]), salt=str(ev["kit_salt"]),
        force=force,
    )
    run_cmd(cmd, env=ctx.env, cwd=ctx.train_dir, log_path=ctx.log_path("kit_fresh.log"))
    if not (kit_dir / "build_report.json").is_file() or not (kit_dir / "ab_answer_key.json").is_file():
        raise DriverError(f"blind kit outputs missing after build: {kit_dir}")
    build_report = load_json(kit_dir / "build_report.json")
    info = {
        "dir": str(kit_dir),
        "reused": False,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "build_report": build_report,
        "note": "Blind A/B kit is R&D-only; no native-listener ratings have been collected.",
    }
    report["listener_kit"] = info
    report.setdefault("stages", {})["kit_fresh"] = {
        "elapsed_s": info["elapsed_s"], "items": build_report.get("items_built"),
    }
    log(f"blind kit built: {kit_dir}")
    return info


def write_final_verdict(
    ctx: "Ctx", report: dict[str, Any], *, selection: dict[str, Any],
    fresh: dict[str, Any] | None, spot: dict[str, Any] | None,
    kit: dict[str, Any] | None,
) -> dict[str, Any]:
    blockers: list[str] = list(ctx.cfg.get("blockers") or [])
    dynamic: list[str] = []
    if selection.get("verdict") != "promote_candidate":
        verdict = "keep_base_rnd_only"
        dynamic.append("Dev selection did not promote a LoRA candidate; base remains serving default.")
    else:
        fresh_passed = bool(fresh and fresh["brief"]["passed"])
        spot_passed = bool(spot and spot["brief"]["passed"])
        if fresh_passed and spot_passed:
            verdict = "candidate_passed_asr_gates_pending_native_listeners_and_licenses"
            dynamic.append(
                "Native-listener non-inferiority ratings not collected; blind A/B kit is local R&D-only."
            )
            dynamic.append(
                "License clearance pending: OmniVoice weights CC-BY-NC; bundled Higgs audio tokenizer "
                "has separate community-license terms; IndicF5 serving default unchanged."
            )
        else:
            verdict = "candidate_failed_frozen_gates_rnd_only"
            if fresh and not fresh["brief"]["passed"]:
                dynamic.append("Fresh gate failed: " + ", ".join(fresh["brief"]["failed"]))
            if spot and not spot["brief"]["passed"]:
                dynamic.append("Retention/spotcheck gate failed: " + ", ".join(spot["brief"]["failed"]))
        for kind in ("fresh", "spotcheck"):
            obj = fresh if kind == "fresh" else spot
            if obj:
                untrusted = obj["brief"].get("untrusted_languages") or []
                if untrusted:
                    dynamic.append(
                        f"Routed ASR untrusted for {kind}: {untrusted} (no CER/script claims for those languages)."
                    )
    all_blockers = blockers + [b for b in dynamic if b not in blockers]
    final = {
        "schema_version": 1,
        "pipeline": "v3_omnivoice_lora",
        "created_utc": utc_now(),
        "candidate_label": ctx.cfg["candidate_label"],
        "serving_default_remains": ctx.cfg.get("base_model", {}).get("serving_default")
        or ctx.cfg.get("base_model", {}).get("repo_id"),
        "release_ready": False,
        "verdict": verdict,
        "candidate_selected": selection.get("verdict") == "promote_candidate",
        "selection": {
            "verdict": selection.get("verdict"),
            "selected_model": selection.get("selected_model"),
            "selected_step": selection.get("selected_step"),
            "selected_export_dir": selection.get("selected_export_dir"),
            "selected_export_manifest": selection.get("selected_manifest"),
            "grade_report": selection.get("grade_report"),
            "decision_path": selection.get("decision_path"),
            "decision": selection.get("decision"),
        },
        "fresh": fresh["brief"] if fresh else None,
        "spotcheck": spot["brief"] if spot else None,
        "asr_gates_passed": bool(
            fresh and spot and fresh["brief"]["passed"] and spot["brief"]["passed"]
        ),
        "listener_kit": kit,
        "native_listener_ratings": None,
        "blockers": all_blockers,
        "note": (
            "R&D-only v3 OmniVoice LoRA result. No weights/audio uploaded or committed; "
            "release_ready is always false until native-listener non-inferiority and license clearance pass."
        ),
    }
    final_path = ctx.workdir / "reports" / "final_verdict.json"
    atomic_write_json(final_path, final)
    report["final_verdict"] = {
        "path": str(final_path),
        "sha256": sha256_file(final_path),
        "verdict": verdict,
        "release_ready": False,
        "candidate_selected": final["candidate_selected"],
        "asr_gates_passed": final["asr_gates_passed"],
        "blockers": all_blockers,
        "listener_kit": kit,
    }
    log(f"final verdict: {verdict} (release_ready=false; R&D-only)")
    return final


def run_frozen_pipeline(
    ctx: "Ctx", report: dict[str, Any], *, selection: dict[str, Any], freeze_info: dict[str, Any]
) -> dict[str, Any]:
    if selection.get("verdict") != "promote_candidate":
        final = write_final_verdict(
            ctx, report, selection=selection, fresh=None, spot=None, kit=None
        )
        return {"report_status": "ok", "needs_resume": False, "final_verdict": final["verdict"]}
    selected = selection.get("selected_model")
    export_dir = ctx.exports_dir / str(selected)
    manifest = verify_export_adapter(export_dir)
    if selected != selection.get("selected_model"):
        raise DriverError("selection selected_model changed unexpectedly")
    if selection.get("selected_manifest") and selection["selected_manifest"].get("adapter_files_sha256") != manifest["adapter_files_sha256"]:
        raise DriverError("selected adapter export manifest changed since dev selection")
    ev = ctx.cfg["eval"]
    fresh = _run_frozen_kind(
        ctx, report, kind="fresh", probes_rel=str(ev["fresh_probes_rel"]),
        outputs_root=ctx.eval_outputs_fresh, adapter_dir=export_dir,
        adapter_manifest=manifest, freeze_info=freeze_info,
    )
    spot = _run_frozen_kind(
        ctx, report, kind="spotcheck", probes_rel=str(ev["spotcheck_probes_rel"]),
        outputs_root=ctx.eval_outputs_spot, adapter_dir=export_dir,
        adapter_manifest=manifest, freeze_info=freeze_info,
    )
    kit = None
    if fresh["brief"]["passed"] and spot["brief"]["passed"]:
        fresh_probes = ctx.eval_dir / str(ev["fresh_probes_rel"])
        kit = _build_kit_if_needed(ctx, report, probes_path=fresh_probes, fresh_outputs=ctx.eval_outputs_fresh)
    else:
        log("ASR gates did not both pass; blind listener kit not built")
    final = write_final_verdict(
        ctx, report, selection=selection, fresh=fresh, spot=spot, kit=kit
    )
    return {
        "report_status": "ok",
        "needs_resume": False,
        "final_verdict": final["verdict"],
        "fresh_passed": fresh["brief"]["passed"],
        "spotcheck_passed": spot["brief"]["passed"],
        "listener_kit": kit,
    }


# --------------------------------------------------------------------------- #
# Snapshots, session context, sessions
# --------------------------------------------------------------------------- #


def _iter_files(root: pathlib.Path) -> list[pathlib.Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.rglob("*") if p.is_file())


def snapshot_plan(workdir: pathlib.Path, session: int) -> list[pathlib.Path]:
    files: list[pathlib.Path] = []
    for dname in (
        "reports", "eval_frozen", "dev_outputs", "eval_outputs_fresh",
        "eval_outputs_spot", "listener_kit_v3",
    ):
        files += _iter_files(workdir / dname)
    run_dir = workdir / "run"
    for pat in ("run_summary.json", "effective_recipe.json", "train.log"):
        p = run_dir / pat
        if p.is_file():
            files.append(p)
    exports_dir = workdir / "exports"
    if exports_dir.exists():
        for tag_dir in sorted(exports_dir.glob("ckpt_step_*")):
            if (tag_dir / "export_manifest.json").is_file():
                files += _iter_files(tag_dir)
    # Include latest complete checkpoint for resume on a fresh runtime (large; local snapshot only).
    if run_dir.is_dir() and session >= 1:
        complete, _quar = scan_checkpoints(run_dir, quarantine_incomplete=False)
        if complete:
            latest = complete[max(complete)]
            files += _iter_files(latest)
    seen: set[pathlib.Path] = set()
    out: list[pathlib.Path] = []
    for p in files:
        rp = p.resolve()
        if rp not in seen and rp.is_file():
            seen.add(rp)
            out.append(rp)
    return out


def create_snapshot(workdir: pathlib.Path, session: int, out_zip: pathlib.Path | None = None) -> dict[str, Any]:
    out_zip = pathlib.Path(out_zip) if out_zip else (workdir / "snapshots" / f"voxforge_v3_session{session}.zip")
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
    info = {
        "path": str(out_zip), "files": len(files),
        "uncompressed_bytes": total, "zip_bytes": out_zip.stat().st_size,
    }
    log(
        f"snapshot ready: {out_zip} files={len(files)} "
        f"size={out_zip.stat().st_size / (1024**2):.1f} MiB"
    )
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
        self.data_v3 = self.workdir / "data_v3"
        self.run_dir = self.workdir / "run"
        self.exports_dir = self.workdir / "exports"
        self.dev_outputs = self.workdir / "dev_outputs"
        self.eval_outputs_fresh = self.workdir / "eval_outputs_fresh"
        self.eval_outputs_spot = self.workdir / "eval_outputs_spot"
        self.grade_cache_dir = self.workdir / "grade_cache"

    def log_path(self, name: str) -> pathlib.Path:
        return self.workdir / "logs" / name

    def asr_dirs(self) -> dict[str, pathlib.Path]:
        snaps = self.cfg["snapshots"]
        return {
            "vegam_ml": (self.workdir / "models" / str(snaps["vegam_ml"]["dir_name"])).resolve(),
            "aksabar_odia": (self.workdir / "models" / str(snaps["aksabar_odia"]["dir_name"])).resolve(),
            "systran_medium": (self.workdir / "models" / str(snaps["systran_medium"]["dir_name"])).resolve(),
        }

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


def _selection_from_disk(ctx: Ctx) -> dict[str, Any] | None:
    grade_path = ctx.workdir / "reports" / "dev_grade_selection.json"
    decision_path = ctx.workdir / "reports" / "dev_decision_selection.json"
    if not grade_path.is_file() or not decision_path.is_file():
        return None
    try:
        grade_report = load_json(grade_path)
        decision = load_json(decision_path)
    except DriverError:
        return None
    if decision.get("report_sha256") != sha256_file(grade_path):
        log("existing dev decision is stale vs dev grade report; rerunning selection")
        return None
    if grade_report.get("pipeline") != "v3_omnivoice_lora" or grade_report.get("report_kind") != "dev":
        return None
    verdict = decision.get("verdict")
    selected = decision.get("selected_model")
    selected_step: int | None = None
    manifest: dict[str, Any] | None = None
    export_dir_str: str | None = None
    tags = sorted((grade_report.get("models") or {}).keys())
    if verdict == "promote_candidate":
        if not selected or selected == BASE_TAG or selected not in tags:
            log(f"existing dev decision invalid selected_model={selected!r}; rerunning selection")
            return None
        m = re.fullmatch(r"ckpt_step_(\d+)", str(selected))
        if not m:
            log(f"existing dev decision selected_model {selected!r} is not a ckpt_step tag; rerunning")
            return None
        selected_step = int(m.group(1))
        export_dir = ctx.exports_dir / str(selected)
        try:
            manifest = verify_export_adapter(export_dir)
        except DriverError:
            log(f"selected adapter export missing/invalid: {export_dir}")
            return None
        export_dir_str = str(export_dir)
    elif verdict == "keep_base":
        selected = None
    else:
        log(f"existing dev decision verdict {verdict!r} unexpected; rerunning selection")
        return None
    return {
        "grade_report": str(grade_path),
        "decision_path": str(decision_path),
        "decision": decision,
        "selected_model": selected,
        "selected_step": selected_step,
        "selected_export_dir": export_dir_str,
        "selected_manifest": manifest,
        "tags": [BASE_TAG] + tags,
        "steps": sorted(int(m.group(1)) for t in tags if (m := re.fullmatch(r"ckpt_step_(\d+)", t))),
        "probes_sha256": grade_report.get("probes_sha256"),
        "reused": True,
    }


def load_or_run_selection(ctx: "Ctx", report: dict[str, Any], *, end_step: int) -> dict[str, Any]:
    cached = _selection_from_disk(ctx)
    if cached is not None:
        log(
            f"dev selection reused from disk: verdict={cached['decision'].get('verdict')} "
            f"selected={cached['selected_model']}"
        )
        sel = cached["decision"]
        report.setdefault("decisions", {})["selection"] = {
            "grade_report": cached["grade_report"],
            "decision_path": cached["decision_path"],
            "verdict": sel.get("verdict"),
            "selected_model": cached["selected_model"],
            "selected_step": cached["selected_step"],
            "reused": True,
        }
        return cached
    sel = run_dev_pipeline(ctx, report, end_step=end_step)
    sel["reused"] = False
    return sel


def session0(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    # Pinned OmniVoice source is installed in main before runtime preflight.
    ensure_snapshots(ctx, report)
    ensure_frozen_eval(ctx, report)
    report_save(ctx, report)
    return {
        "report_status": "ok",
        "snapshots": sorted(REQUIRED_SNAPSHOT_KEYS),
        "frozen_eval": report.get("eval_freeze"),
        "omnivoice_source": report.get("stages", {}).get("omnivoice_source"),
    }


def session1(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    freeze_info = ensure_frozen_eval(ctx, report)
    ensure_snapshots(ctx, report)
    report_save(ctx, report)
    freeze_man = freeze_info["manifest"]
    ensure_v2_data(ctx, report, freeze_man)
    report_save(ctx, report)
    v3_manifest = ensure_v3_manifest(ctx, report)
    report_save(ctx, report)
    ensure_tokenization(ctx, report, v3_manifest)
    report_save(ctx, report)
    summary, end_step = run_training_to_schedule(ctx, report)
    target = int(ctx.cfg["training"]["schedule_steps"])
    report_save(ctx, report)
    if end_step < target:
        log(
            f"session 1 stopped at step {end_step}/{target} due to time budget; "
            "run session 2 on a T4 runtime to resume and finish frozen eval"
        )
        return {
            "report_status": "needs_resume",
            "needs_resume": True,
            "end_step": end_step,
            "target_steps": target,
            "summary": _summary_brief(summary, ctx.run_dir / "run_summary.json"),
        }
    selection = load_or_run_selection(ctx, report, end_step=end_step)
    report_save(ctx, report)
    return {
        "report_status": "ok",
        "needs_resume": False,
        "end_step": end_step,
        "target_steps": target,
        "selection": {
            "verdict": selection["decision"].get("verdict"),
            "selected_model": selection["selected_model"],
            "selected_step": selection["selected_step"],
        },
    }


def session2(ctx: Ctx, report: dict[str, Any]) -> dict[str, Any]:
    freeze_info = ensure_frozen_eval(ctx, report)
    ensure_snapshots(ctx, report)
    report_save(ctx, report)
    freeze_man = freeze_info["manifest"]
    ensure_v2_data(ctx, report, freeze_man)
    report_save(ctx, report)
    v3_manifest = ensure_v3_manifest(ctx, report)
    report_save(ctx, report)
    ensure_tokenization(ctx, report, v3_manifest)
    report_save(ctx, report)
    summary, end_step = run_training_to_schedule(ctx, report)
    target = int(ctx.cfg["training"]["schedule_steps"])
    report_save(ctx, report)
    if end_step < target:
        log(
            f"session 2 also stopped at step {end_step}/{target}; "
            "needs another T4 session to resume training"
        )
        return {
            "report_status": "needs_resume",
            "needs_resume": True,
            "end_step": end_step,
            "target_steps": target,
            "summary": _summary_brief(summary, ctx.run_dir / "run_summary.json"),
        }
    selection = load_or_run_selection(ctx, report, end_step=end_step)
    report_save(ctx, report)
    frozen = run_frozen_pipeline(
        ctx, report, selection=selection, freeze_info=freeze_info
    )
    report_save(ctx, report)
    return {
        "report_status": frozen.get("report_status", "ok"),
        "needs_resume": False,
        "end_step": end_step,
        "selection": {
            "verdict": selection["decision"].get("verdict"),
            "selected_model": selection["selected_model"],
            "selected_step": selection["selected_step"],
        },
        "frozen": frozen,
    }


def dry_run_plan(ctx: Ctx, session: int) -> dict[str, Any]:
    tr = ctx.cfg["training"]
    plan = {
        "dry_run": True,
        "session": session,
        "config": str(ctx.config_path),
        "config_sha256": ctx.config_sha,
        "workdir": str(ctx.workdir),
        "candidate_label": ctx.cfg["candidate_label"],
        "install": (
            "skipped" if ctx.args.skip_install
            else "pip install -r train/requirements-v3.txt (no torch/torchaudio pins) + "
                 "verify/extract pinned OmniVoice master archive and pip install --no-deps --no-build-isolation"
        ),
        "actions": [],
        "note": "Dry run performs no downloads, installs, GPU work, training, synthesis, upload, or writes.",
    }
    if session == 0:
        plan["actions"] = [
            "validate v3 pre-registered config pins + pinned LoRA recipe keys/hash",
            "install v3 requirements + pinned OmniVoice master source (LoRA support)",
            "preflight imports (CPU-safe session 0; no CUDA requirement)",
            "download missing pinned snapshot files; verify every file size + SHA-256",
            "build pinned v2 frozen eval if missing (refuse overwrite), verify frozen eval binding",
            "write reports/session0_report.json + local snapshot zip",
        ]
    elif session == 1:
        plan["actions"] = [
            "validate pins + pinned recipe; install deps/source; preflight imports + CUDA",
            "verify frozen eval binding + pinned snapshots",
            "verify/build v2 data with pinned exclusions and audit; require pinned data_sha256",
            "build + verify v3 manifest (expected rows/hours, audio hashes)",
            "extract pinned audio tokens for train/dev with local Higgs tokenizer snapshot",
            f"train LoRA: schedule_steps={tr['schedule_steps']} save_every={tr['save_every']} "
            f"time_cap={tr['max_minutes']} min; rescue complete checkpoints, quarantine incomplete, write run_summary.json",
            "if short of schedule, return needs_resume for session 2",
            f"else dev synth/grade/selection on grid {tr['dev_eval_steps']} via routed validated ASR (dev only)",
            "write reports/session1_report.json + local snapshot zip (incl. latest complete checkpoint + exported adapters)",
        ]
    elif session == 2:
        plan["actions"] = [
            "validate pins + recipe; install deps/source; preflight imports + CUDA",
            "verify frozen eval binding + snapshots + v2 data + v3 manifest/tokenization",
            "resume LoRA training from latest complete checkpoint if short; finish schedule",
            "dev synth/grade/selection on pre-registered grid if selection not already done",
            "require selected exported adapter only if dev verdict=promote_candidate",
            "synthesize base + selected adapter on frozen fresh probes and other-language spotcheck probes",
            "grade fresh + retention/spotcheck with routed validated ASR (fail-closed trust/coverage)",
            "build local blind A/B listener kit only if both ASR gates pass",
            "write reports/final_verdict.json (release_ready=false; listeners + licenses pending) + snapshot zip",
        ]
    return plan


# --------------------------------------------------------------------------- #
# CPU self-test (synthetic, no network, no GPU)
# --------------------------------------------------------------------------- #


def self_test() -> int:
    import io

    # 1) token redaction
    red = redact_args({"token": "hf_SECRET", "hf_token": "x", "workdir": "/w"})
    assert "hf_SECRET" not in json.dumps(red) and red["workdir"] == "/w"

    with tempfile.TemporaryDirectory(prefix="v3_driver_selftest_") as td:
        root = pathlib.Path(td)

        # 2) source archive tree hash + safe extraction + traversal rejection
        src = root / "src"
        (src / "pkg").mkdir(parents=True)
        (src / "pkg" / "mod.py").write_text("print('hi')\n", encoding="utf-8")
        (src / "README.md").write_text("doc\n", encoding="utf-8")
        archive_root = "pkg-abc123"
        archive = root / "src.tar.gz"
        with tarfile.open(archive, "w:gz") as tf:
            def _add_bytes(rel: str, data: bytes) -> None:
                ti = tarfile.TarInfo(f"{archive_root}/{rel}")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            ti = tarfile.TarInfo(archive_root)
            ti.type = tarfile.DIRTYPE
            tf.addfile(ti)
            for rel in ("pkg/mod.py", "README.md"):
                _add_bytes(rel, (src / rel).read_bytes())
        files = inspect_source_archive(archive, archive_root)
        assert set(files) == {"pkg/mod.py", "README.md"}, files
        tree_sha = _canonical_tree_hash({k: v["sha256"] for k, v in files.items()})
        dest = root / "extracted"
        extract_source_archive(archive, archive_root, dest)
        verify_extracted_source(dest, files, tree_sha256=tree_sha)
        assert (dest / "pkg" / "mod.py").read_text(encoding="utf-8") == "print('hi')\n"
        evil = root / "evil.tar.gz"
        with tarfile.open(evil, "w:gz") as tf:
            ti = tarfile.TarInfo(f"{archive_root}/../escape.txt")
            data = b"boom"
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        try:
            inspect_source_archive(evil, archive_root)
        except DriverError as exc:
            assert "unsafe member" in str(exc)
        else:
            raise AssertionError("unsafe source archive member should fail")

        # 3) recipe validation rejects unknown keys; overrides local paths only
        recipe_src = HERE / "omnivoice_v3" / "train_config_lora.json"
        recipe = load_json(recipe_src)
        assert set(recipe) == set(RECIPE_REQUIRED_FIELDS)
        rcfg = {
            "seed": recipe["seed"],
            "training": {
                "recipe_rel": "omnivoice_v3/train_config_lora.json",
                "recipe_sha256": sha256_file(recipe_src),
                "schedule_steps": recipe["steps"],
                "save_every": recipe["save_steps"],
            },
        }
        assert validate_recipe(rcfg, HERE)["use_lora"] is True
        bad_recipe = dict(recipe, unknown_master_key=1)
        bad_repo = root / "repo"
        (bad_repo / "train" / "omnivoice_v3").mkdir(parents=True)
        bad_recipe_path = bad_repo / "train" / "omnivoice_v3" / "train_config_lora.json"
        atomic_write_json(bad_recipe_path, bad_recipe)
        bad_cfg = {
            "seed": recipe["seed"],
            "training": {
                "recipe_rel": "omnivoice_v3/train_config_lora.json",
                "recipe_sha256": sha256_file(bad_recipe_path),
                "schedule_steps": recipe["steps"],
                "save_every": recipe["save_steps"],
            },
        }
        try:
            validate_recipe(bad_cfg, bad_repo / "train")
        except DriverError as exc:
            assert "unknown to master TrainingConfig" in str(exc)
        else:
            raise AssertionError("unknown recipe key should fail")
        effective = apply_recipe_overrides(
            recipe, model_dir=root / "local_omni", resume_from=root / "ckpt"
        )
        assert effective["init_from_checkpoint"] == str(root / "local_omni")
        assert effective["llm_name_or_path"] == str(root / "local_omni")
        assert effective["resume_from_checkpoint"] == str(root / "ckpt")
        assert recipe["init_from_checkpoint"] == "k2-fsa/OmniVoice"
        assert recipe["resume_from_checkpoint"] is None
        eff2 = apply_recipe_overrides(recipe, model_dir=root / "local_omni", resume_from=None)
        assert eff2["resume_from_checkpoint"] is None

        # 4) main config shape validates and rejects ASR-validation drift
        if DEFAULT_CONFIG.is_file():
            cfg = load_json(DEFAULT_CONFIG)
            validate_config(cfg)
            bad_cfg_shape = json.loads(json.dumps(cfg))
            bad_cfg_shape["gates"]["asr_validation"]["unexpected_key"] = 1
            try:
                validate_config(bad_cfg_shape)
            except DriverError as exc:
                assert "asr_validation unknown" in str(exc)
            else:
                raise AssertionError("unknown asr_validation key should fail")
            no_asr = json.loads(json.dumps(cfg))
            no_asr["gates"].pop("asr_validation")
            try:
                validate_config(no_asr)
            except DriverError as exc:
                assert "asr_validation" in str(exc)
            else:
                raise AssertionError("missing gates.asr_validation should fail")
            # command builders
            cmd_data = build_data_cmd(
                HERE, cfg, root / "v2.json", root / "eval", root / "data",
            )
            joined_data = " ".join(str(x) for x in cmd_data)
            assert "--expected-train-rows" not in joined_data
            assert "v2_data_sha256" not in joined_data
            assert "--stage-a-langs" in joined_data and "--total-max-hours" in joined_data
            cmd_train = build_train_cmd(
                cfg, effective_recipe=root / "eff.json",
                data_config=root / "data_config.json", run_dir=root / "run",
                prefix=["accelerate", "launch"],
            )
            joined_train = " ".join(str(x) for x in cmd_train)
            for needle in ("--train_config", "--data_config", "--output_dir", "omnivoice.cli.train", "--gpu_ids 0"):
                assert needle in joined_train, (needle, joined_train)
            synth_cmd = build_synth_cmd(
                HERE, cfg, model_dir=root / "omni", eval_dir=root / "eval",
                probes=root / "p.json", outputs_dir=root / "out", tag=BASE_TAG,
            )
            assert "--lora-adapter" not in synth_cmd
            synth_lora = build_synth_cmd(
                HERE, cfg, model_dir=root / "omni", eval_dir=root / "eval",
                probes=root / "p.json", outputs_dir=root / "out", tag=CANDIDATE_TAG,
                lora_adapter=root / "adapter",
            )
            assert synth_lora[synth_lora.index("--lora-adapter") + 1] == root / "adapter"
            grade_cmd = build_grade_cmd(
                HERE, cfg, v2_config_path=root / "v2.json", v3_config_path=root / "v3.json",
                eval_dir=root / "eval", probes=root / "p.json", outputs_dir=root / "out",
                models=[BASE_TAG, CANDIDATE_TAG], base_model=BASE_TAG,
                candidate_model=CANDIDATE_TAG, report_kind="fresh",
                out=root / "grade.json", validation_out=root / "val.json",
                grade_cache_dir=root / "cache",
                asr_dirs={
                    "vegam_ml": root / "veg", "aksabar_odia": root / "ak",
                    "systran_medium": root / "sy",
                },
            )
            joined_grade = " ".join(str(x) for x in grade_cmd)
            assert "--report-kind fresh" in joined_grade and "--v3-config" in joined_grade
            kit_cmd = build_kit_cmd(
                HERE, cfg, v2_config_path=root / "v2.json", v3_config_path=root / "v3.json",
                eval_dir=root / "eval", probes=root / "p.json",
                base_dir=root / "base", cand_dir=root / "cand", out_dir=root / "kit",
                arm_a_label=BASE_TAG, arm_b_label=CANDIDATE_TAG, kinds="style,clone",
                title="t", salt="s",
            )
            kit_idx = kit_cmd.index("--make-ab-script")
            assert pathlib.Path(kit_cmd[kit_idx + 1]) == HERE.parent / "eval_indic_mio" / "make_ab_sheet.py"

        # 5) checkpoint completeness / quarantine
        run = root / "run"
        run.mkdir()
        c1 = run / "checkpoint-250"
        c1.mkdir()
        for name in CKPT_REQUIRED_FILES:
            if name == "train_config.json":
                continue
            (c1 / name).write_text("{}" if name.endswith(".json") else "data", encoding="utf-8")
        ok, reasons = checkpoint_complete(c1)
        assert not ok and any("train_config.json" in r for r in reasons), reasons
        (c1 / "train_config.json").write_text(json.dumps({"steps": 1500}), encoding="utf-8")
        ok, reasons = checkpoint_complete(c1)
        assert ok, reasons
        c2 = run / "checkpoint-500"
        c2.mkdir()
        (c2 / "adapter_config.json").write_text("{}", encoding="utf-8")
        complete, quarantined = scan_checkpoints(run, quarantine_incomplete=True)
        assert sorted(complete) == [250], complete
        assert quarantined and (run / "checkpoint-500.incomplete").is_dir()
        assert not c2.exists()

        # 6) log parsing + training summary gates
        tlog = root / "train.log"
        tlog.write_text(
            "noise\nStep 10 | train/loss: 2.5 | lr: 1e-4\n"
            "Step 20 | train/loss: 2.25 | lr: 1e-4\n",
            encoding="utf-8",
        )
        parsed = parse_losses_from_log(tlog)
        assert parsed["losses"] == [2.5, 2.25] and parsed["nonfinite_losses"] == 0
        good_summary = {
            "status": "ok", "stop_reason": "max_steps", "start_step": 0, "end_step": 250,
            "new_steps": 250, "schedule_steps": 1500, "save_every": 250, "logging_steps": 10,
            "losses": [2.5, 2.25], "nonfinite_losses": 0, "parse_errors": 0,
        }
        # end_step 250 != target 1500 -> max_steps must fail; use incomplete for time cap
        bad_summary = dict(good_summary)
        try:
            check_training_summary(bad_summary)
        except DriverError as exc:
            assert "max_steps summary must have status=ok and end_step=schedule_steps" in str(exc)
        else:
            raise AssertionError("inconsistent max_steps summary should fail")
        incomplete_summary = dict(
            good_summary, status="incomplete", stop_reason="time_budget"
        )
        check_training_summary(incomplete_summary, expected_start=0)
        full_summary = dict(
            good_summary, end_step=1500, new_steps=1500
        )
        check_training_summary(full_summary, expected_start=0)
        bad_nonfinite = dict(incomplete_summary, nonfinite_losses=1)
        try:
            check_training_summary(bad_nonfinite)
        except DriverError as exc:
            assert "nonfinite_losses" in str(exc)
        else:
            raise AssertionError("nonfinite summary should fail")
        bad_boundary = dict(
            good_summary, status="incomplete", stop_reason="time_budget", end_step=251, new_steps=251
        )
        try:
            check_training_summary(bad_boundary, expected_start=0)
        except DriverError as exc:
            assert "not a saved checkpoint boundary" in str(exc)
        else:
            raise AssertionError("non-boundary end_step should fail")

        # 7) synth completeness
        out = root / "out"
        out.mkdir()
        ids = ["p1", "p2"]
        for pid in ids:
            (out / f"{pid}.wav").write_bytes(b"0" * 2000)
            (out / f"{pid}.json").write_text("{}", encoding="utf-8")
        assert not verify_synth_complete(out, ids)
        atomic_write_json(out / "synth_report.json", {
            "total": 2, "done": 2, "skipped_existing": 0, "failed": 0,
            "engine": "omnivoice_zero_shot", "lora_adapter": None,
            "probes_sha256": "a" * 64,
        })
        assert verify_synth_complete(
            out, ids, expected_engine="omnivoice_zero_shot", expected_probes_sha="a" * 64
        )
        atomic_write_json(out / "synth_report.json", {
            "total": 2, "done": 1, "skipped_existing": 0, "failed": 1,
            "engine": "omnivoice_zero_shot",
        })
        assert not verify_synth_complete(out, ids)

        # 8) snapshot roundtrip + unsafe zip rejection
        wd = root / "wd"
        (wd / "reports").mkdir(parents=True)
        (wd / "reports" / "r.txt").write_text("hello", encoding="utf-8")
        snap = create_snapshot(wd, 0)
        assert snap["files"] == 1 and snap["zip_bytes"] > 0
        wd2 = root / "wd2"
        res = restore_snapshot(pathlib.Path(snap["path"]), wd2)
        assert res["files"] == 1 and (wd2 / "reports" / "r.txt").read_text(encoding="utf-8") == "hello"
        evil_zip = root / "evil.zip"
        with zipfile.ZipFile(evil_zip, "w") as zf:
            zf.writestr("../escape.txt", "boom")
        try:
            restore_snapshot(evil_zip, root / "wd3")
        except DriverError as exc:
            assert "unsafe path" in str(exc)
        else:
            raise AssertionError("path traversal snapshot should fail")

        # 9) frozen report fail-closed verification
        probes_path = root / "probes.json"
        atomic_write_json(probes_path, [{"id": "p1", "language": "ml"}])
        probes_sha = sha256_file(probes_path)
        freeze_info = {"freeze_sha256": "b" * 64, "config_sha256": "c" * 64}
        good_gates = {
            "passed": True, "verdict": "PASS", "failed": [],
            "checks": [{"name": "x", "passed": True}],
        }
        good_validation = {
            "probes_sha256": probes_sha, "freeze_sha256": "b" * 64,
            "v2_config_sha256": "c" * 64, "trusted_languages": ["ml"],
            "untrusted_languages": [], "per_language": {"ml": {"trusted": True, "reason": "ok"}},
            "thresholds": {}, "backend": {},
        }
        report_obj = {
            "pipeline": "v3_omnivoice_lora", "report_kind": "fresh",
            "probes_sha256": probes_sha, "freeze_sha256": "b" * 64,
            "v2_config_sha256": "c" * 64, "base_model": BASE_TAG,
            "candidate_model": CANDIDATE_TAG, "gates": good_gates,
            "fresh_gates": good_gates, "asr_validation": good_validation,
            "models": {BASE_TAG: {"summary": {}}, CANDIDATE_TAG: {"summary": {}}},
        }
        verified = verify_frozen_report(
            report_obj, kind="fresh", probes_path=probes_path, probes_sha=probes_sha,
            cfg={}, freeze_info=freeze_info,
        )
        assert verified["passed"] is True
        bad_report = json.loads(json.dumps(report_obj))
        bad_report["freeze_sha256"] = "d" * 64
        try:
            verify_frozen_report(
                bad_report, kind="fresh", probes_path=probes_path, probes_sha=probes_sha,
                cfg={}, freeze_info=freeze_info,
            )
        except DriverError as exc:
            assert "freeze_sha256 mismatch" in str(exc)
        else:
            raise AssertionError("mismatched frozen report should fail")

    print(
        "SELF-TEST OK: driver recipe/config gates, source archive safety, checkpoints, "
        "logs, train/synth/grade/kit cmds, synth completeness, snapshots, frozen report verified."
    )
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", choices=["0", "1", "2"], default=None)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--train-dir", default=str(HERE))
    ap.add_argument("--workdir", default="/content/voxforge-v3")
    ap.add_argument("--token", default=None, help="Read-only HF token; prefer HF_TOKEN env/Colab secret (never printed)")
    ap.add_argument("--skip-install", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--restore-from", default=None, help="Extract a previous session snapshot into --workdir first")
    ap.add_argument("--restore-overwrite", action="store_true")
    ap.add_argument("--no-snapshot", action="store_true")
    ap.add_argument("--snapshot-out", default=None)
    ap.add_argument("--max-minutes-train", type=float, default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    if args.self_test:
        return self_test()
    if args.session is None:
        raise SystemExit("ERROR: pass --session 0|1|2 or --self-test")
    session = int(args.session)
    train_dir = pathlib.Path(args.train_dir).resolve()
    config_path = pathlib.Path(args.config).resolve()
    if not config_path.is_file():
        raise DriverError(f"v3 pre-registered config not found: {config_path}")
    cfg = load_json(config_path)
    validate_config(cfg)
    repo_dir = train_dir.parent
    verify_config_pins(config_path, repo_dir, train_dir)
    validate_recipe(cfg, train_dir)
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
        report_save(ctx, report)
        ensure_omnivoice_source(ctx, report)
        report_save(ctx, report)
        runtime = check_runtime(session, log_path=ctx.log_path(f"session{session}_runtime.log"))
        report["runtime"] = runtime
        report_save(ctx, report)
        if session == 0:
            result = session0(ctx, report)
        elif session == 1:
            result = session1(ctx, report)
        else:
            result = session2(ctx, report)
        report["result"] = result
        report["status"] = (result.get("report_status", "ok") if isinstance(result, dict) else "ok")
        report_save(ctx, report)
        if not args.no_snapshot:
            snap = create_snapshot(
                ctx.workdir, session,
                pathlib.Path(args.snapshot_out).resolve() if args.snapshot_out else None,
            )
            report["snapshot"] = snap
            report_save(ctx, report)
        report["finished_utc"] = utc_now()
        report_save(ctx, report)
        log(f"session {session} complete; report: {ctx.workdir / 'reports' / f'session{session}_report.json'}")
        if report["status"] == "needs_resume":
            log("session status needs_resume: run the next T4 session to continue training")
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
