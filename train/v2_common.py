#!/usr/bin/env python3
"""Shared helpers for the pre-registered IndicF5 fine-tune v2 pipeline.

No secrets are logged or written. Everything here is pure Python + numpy /
soundfile / scipy, so the freeze/data scripts can be self-tested without a GPU
or Hugging Face token.
"""
from __future__ import annotations

import hashlib
import io
import json
import math
import os
import pathlib
import re
import sys
import time
import unicodedata
from collections import Counter
from typing import Any, Iterable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 24000
STYLES = ["HAPPY", "ANGER", "SAD", "FEAR", "SURPRISE", "DISGUST", "CONV", "NEWS", "WIKI", "BOOK"]
GENDERS = ["Female", "Male"]
OTHER_LANG_CODES = ["hi", "ta", "te", "bn", "kn", "mr", "gu", "pa", "or", "as"]

# IndicF5's 11 scheduled-language configs (matches train/slice_manifest.json).
LANG_BY_CODE: dict[str, dict[str, str]] = {
    "as": {"name": "Assamese", "config": "Assamese"},
    "bn": {"name": "Bengali", "config": "Bengali"},
    "gu": {"name": "Gujarati", "config": "Gujarati"},
    "hi": {"name": "Hindi", "config": "Hindi"},
    "kn": {"name": "Kannada", "config": "Kannada"},
    "ml": {"name": "Malayalam", "config": "Malayalam"},
    "mr": {"name": "Marathi", "config": "Marathi"},
    "or": {"name": "Odia", "config": "Odia"},
    "pa": {"name": "Punjabi", "config": "Punjabi"},
    "ta": {"name": "Tamil", "config": "Tamil"},
    "te": {"name": "Telugu", "config": "Telugu"},
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_text(text: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(text or ""))).strip()


def text_hash(text: Any) -> str:
    """Full SHA-256 of NFC-normalized, whitespace-collapsed text."""
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with pathlib.Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def compute_freeze_sha256(
    *,
    files_sha256: dict[str, str],
    config: dict[str, Any],
    counts: dict[str, Any],
    source_revisions: dict[str, Any],
    frozen_config_sha256: str | None,
) -> str:
    """Canonical checksum used by train/freeze_v2_eval.py and verified by build_v2_data.py."""
    return canonical_sha256(
        {
            "files_sha256": files_sha256,
            "config": config,
            "counts": counts,
            "source_revisions": source_revisions,
            "frozen_config_sha256": frozen_config_sha256,
        }
    )


def freeze_manifest_checksum_payload(manifest: dict[str, Any]) -> dict[str, Any]:
    frozen_cfg = manifest.get("frozen_config") or {}
    return {
        "files_sha256": manifest["files_sha256"],
        "config": manifest["config"],
        "counts": manifest["counts"],
        "source_revisions": manifest["source_revisions"],
        "frozen_config_sha256": frozen_cfg.get("sha256"),
    }


def verify_eval_freeze(
    eval_dir: pathlib.Path | str,
    frozen_config_path: pathlib.Path | str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify a frozen v2 eval directory and return (exclusions, manifest).

    Checks every listed file hash, recomputes the canonical freeze checksum, and
    (when frozen_config_path is given) refuses a freeze created against a
    different pre-registered config file.
    """
    eval_dir = pathlib.Path(eval_dir)
    manifest_path = eval_dir / "freeze_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"freeze_manifest.json not found in {eval_dir}")
    manifest = load_json(manifest_path)
    for key in ("files_sha256", "config", "counts", "source_revisions", "freeze_sha256"):
        if key not in manifest:
            raise ValueError(f"freeze_manifest missing {key!r}: {manifest_path}")
    for name, expected in manifest["files_sha256"].items():
        p = eval_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"frozen eval file missing: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise RuntimeError(f"frozen eval file hash mismatch for {name}: {actual} != {expected}")
    recomputed = compute_freeze_sha256(
        **{k: v for k, v in freeze_manifest_checksum_payload(manifest).items()}
    )
    if recomputed != manifest["freeze_sha256"]:
        raise RuntimeError(
            f"freeze_sha256 mismatch: recomputed {recomputed} != recorded {manifest['freeze_sha256']}"
        )
    if frozen_config_path is not None:
        cfg_path = pathlib.Path(frozen_config_path)
        cfg_sha = sha256_file(cfg_path)
        fc = manifest.get("frozen_config") or {}
        if fc.get("sha256") != cfg_sha:
            raise RuntimeError(
                "frozen config hash mismatch: eval freeze was not created against this config file "
                f"(freeze={fc.get('sha256')}, config={cfg_sha}); do not mix a pre-registration with a new freeze"
            )
    ex_path = eval_dir / "exclusions.json"
    if not ex_path.is_file():
        raise FileNotFoundError(f"exclusions.json missing in frozen eval dir: {eval_dir}")
    return load_json(ex_path), manifest


def atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def atomic_write_text(path: pathlib.Path, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: pathlib.Path, obj: Any, *, indent: int = 2) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent) + "\n")


def load_json(path: pathlib.Path | str) -> Any:
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def load_jsonl(path: pathlib.Path | str) -> list[dict[str, Any]]:
    p = pathlib.Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSONL file not found: {p}")
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
    return rows


def write_jsonl(path: pathlib.Path, rows: Iterable[dict[str, Any]]) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    atomic_write_text(path, text)


def get_token(required: bool = True) -> str | None:
    for env_name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    try:
        from huggingface_hub import get_token as hf_get_token

        val = hf_get_token()
        if val:
            return val
    except Exception:
        pass
    if required:
        raise SystemExit(
            "ERROR: HF token missing. Set Colab Secret HF_TOKEN (read-only; Rasa + "
            "IndicVoices-R gated terms accepted) or pass --source-dir for cached shards."
        )
    return None


def extract_audio_bytes(audio_obj: Any) -> bytes | None:
    if isinstance(audio_obj, dict):
        if audio_obj.get("bytes") is not None:
            return bytes(audio_obj["bytes"])
        path = audio_obj.get("path")
        if path and os.path.exists(str(path)):
            return pathlib.Path(str(path)).read_bytes()
        return None
    if isinstance(audio_obj, (bytes, bytearray)):
        return bytes(audio_obj)
    if isinstance(audio_obj, str) and os.path.exists(audio_obj):
        return pathlib.Path(audio_obj).read_bytes()
    return None


def decode_to_mono_24k(data: bytes) -> np.ndarray:
    with sf.SoundFile(io.BytesIO(data)) as handle:
        sr = int(handle.samplerate)
        audio = handle.read(dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    if mono.size == 0:
        raise RuntimeError("empty audio clip")
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    if peak < 1e-4 or rms < 1e-4:
        raise RuntimeError("silent audio clip")
    return np.asarray(mono, dtype=np.float32)


def write_wav_from_bytes(path: pathlib.Path, data: bytes) -> tuple[float, str]:
    """Decode to 24 kHz mono PCM16 WAV (reuse if valid) and return (duration_s, sha256)."""
    path = pathlib.Path(path)
    if path.exists() and path.stat().st_size > 1000:
        info = sf.info(str(path))
        if info.samplerate != TARGET_SR or info.channels != 1:
            raise RuntimeError(f"existing WAV has wrong format: {path}")
        return round(info.frames / float(info.samplerate), 3), sha256_file(path)
    mono = decode_to_mono_24k(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    sf.write(str(tmp), mono, TARGET_SR, subtype="PCM_16", format="WAV")
    os.replace(tmp, path)
    return round(len(mono) / float(TARGET_SR), 3), sha256_file(path)


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
    if not m:
        return None
    try:
        val = float(m.group(0))
    except ValueError:
        return None
    return None if (math.isnan(val) or math.isinf(val)) else val


def load_slice_manifest(path: pathlib.Path | str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    m = load_json(path)
    for key in ("schema_version", "datasets", "profiles", "heldout_rules", "languages"):
        if key not in m:
            raise ValueError(f"slice manifest missing key {key!r}: {path}")
    by_code = {str(e["code"]): e for e in m["languages"]}
    if len(by_code) != 11:
        raise ValueError(f"expected 11 languages in slice manifest, got {len(by_code)}")
    return m, by_code


# --------------------------------------------------------------------------- #
# Exclusion sets / audits
# --------------------------------------------------------------------------- #


def old_exclusions(
    old_probes_path: pathlib.Path | str,
    old_train_hashes_path: pathlib.Path | str,
) -> dict[str, Any]:
    """Text/speaker/clip exclusions derived from the committed v1 112-probe set and training hashes."""
    old_probes = load_json(old_probes_path)
    if not isinstance(old_probes, list) or not old_probes:
        raise ValueError(f"old probes must be a non-empty list: {old_probes_path}")
    hashes: set[str] = set()
    probe_ids: set[str] = set()
    clone_speakers: set[str] = set()
    clip_hints: set[str] = set()
    for p in old_probes:
        probe_ids.add(str(p["id"]))
        for field in ("ref_text", "target_text"):
            if p.get(field):
                hashes.add(text_hash(p[field]))
        if p.get("kind") == "clone" and p.get("speaker_id"):
            clone_speakers.add(str(p["speaker_id"]))
        for field in ("ref_audio", "target_wav"):
            if p.get(field):
                clip_hints.add(pathlib.Path(str(p[field])).name)
    raw_hashes = load_json(old_train_hashes_path)
    if isinstance(raw_hashes, dict):
        train_hashes = set(str(x) for x in raw_hashes.get("all", []))
        for v in raw_hashes.values():
            if isinstance(v, list):
                train_hashes.update(str(x) for x in v)
    elif isinstance(raw_hashes, list):
        train_hashes = set(str(x) for x in raw_hashes)
    else:
        raise ValueError(f"unsupported old train hashes format: {old_train_hashes_path}")
    if len(hashes) < len(old_probes):
        raise ValueError("old probes contain empty ref/target text")
    return {
        "text_hashes": hashes,
        "train_text_hashes": train_hashes,
        "probe_ids": probe_ids,
        "clone_speakers": clone_speakers,
        "clip_hints": clip_hints,
        "sources": {
            "old_probes": str(old_probes_path),
            "old_probes_sha256": sha256_file(pathlib.Path(old_probes_path)),
            "old_train_hashes": str(old_train_hashes_path),
            "old_train_hashes_sha256": sha256_file(pathlib.Path(old_train_hashes_path)),
        },
        "counts": {
            "old_probes": len(old_probes),
            "old_probe_text_hashes": len(hashes),
            "old_train_text_hashes": len(train_hashes),
            "old_clone_speakers": len(clone_speakers),
        },
    }


def load_eval_exclusions(eval_dir: pathlib.Path | str) -> dict[str, Any]:
    path = pathlib.Path(eval_dir) / "exclusions.json"
    data = load_json(path)
    for key in (
        "all_eval_text_hashes",
        "forbidden_stage_a_speakers",
        "eval_clip_ids",
        "eval_malayalam_probe_text_hashes",
        "old_text_hashes",
        "old_clone_speakers",
    ):
        if key not in data:
            raise ValueError(f"eval exclusions missing {key!r}: {path}")
    return data


def audit_eval_probes(
    probes: list[dict[str, Any]],
    spotcheck: list[dict[str, Any]],
    old: dict[str, Any],
    audio_root: pathlib.Path | str | None = None,
) -> dict[str, Any]:
    """Fail loudly if the frozen eval set leaks v1 or is internally inconsistent."""
    errors: list[str] = []
    old_all = set(old["text_hashes"]) | set(old["train_text_hashes"])
    old_clone = set(old["clone_speakers"])

    def check_set(items: list[dict[str, Any]], label: str, *, require_clone: bool) -> None:
        ids: set[str] = set()
        hashes: set[str] = set()
        clip_ids: set[str] = set()
        for p in items:
            pid = str(p.get("id", ""))
            if not pid:
                errors.append(f"{label}: missing id")
                continue
            if pid in ids:
                errors.append(f"{label}: duplicate probe id {pid}")
            ids.add(pid)
            for field in ("ref_text", "target_text"):
                txt = norm_text(p.get(field, ""))
                if not txt:
                    errors.append(f"{label}:{pid}: empty {field}")
                    continue
                h = text_hash(txt)
                if h in old_all:
                    errors.append(f"{label}:{pid}: {field} overlaps old probes/train ({h[:12]})")
                if h in hashes:
                    errors.append(f"{label}:{pid}: {field} text reused inside eval ({h[:12]})")
                hashes.add(h)
            for field in ("ref_clip_id", "target_clip_id"):
                cid = str(p.get(field, ""))
                if not cid:
                    errors.append(f"{label}:{pid}: missing {field}")
                elif cid in clip_ids:
                    errors.append(f"{label}:{pid}: clip reused inside eval {cid}")
                else:
                    clip_ids.add(cid)
            if audio_root is not None:
                for field in ("ref_audio_rel", "target_audio_rel"):
                    rel = p.get(field)
                    if not rel or not (pathlib.Path(audio_root) / rel).exists():
                        errors.append(f"{label}:{pid}: missing audio file {field}={rel}")
            if require_clone and p.get("kind") == "clone":
                spk = str(p.get("speaker_id", ""))
                if not spk:
                    errors.append(f"{label}:{pid}: clone missing speaker_id")
                if spk in old_clone:
                    errors.append(f"{label}:{pid}: clone speaker overlaps old probe speakers: {spk}")
                if p.get("kind") == "clone" and p.get("ref_text") == p.get("target_text"):
                    errors.append(f"{label}:{pid}: ref_text == target_text")
        if len(ids) != len(items):
            errors.append(f"{label}: duplicate ids")

    check_set(probes, "malayalam", require_clone=True)
    check_set(spotcheck, "spotcheck", require_clone=False)

    ml_clone = [p for p in probes if p.get("kind") == "clone"]
    ml_style = [p for p in probes if p.get("kind") == "style"]
    speakers = {str(p.get("speaker_id")) for p in ml_clone}
    spk_gender: dict[str, str] = {}
    for p in ml_clone:
        spk = str(p.get("speaker_id"))
        g = str(p.get("gender"))
        if spk in spk_gender and spk_gender[spk] != g:
            errors.append(f"malayalam:{p.get('id')}: speaker {spk} has inconsistent gender")
        spk_gender[spk] = g
    by_gender = Counter(spk_gender.values())
    styles = {str(p.get("style")) for p in ml_style}
    return {
        "ok": not errors,
        "errors": errors,
        "n_malayalam_probes": len(probes),
        "n_clone_probes": len(ml_clone),
        "n_style_probes": len(ml_style),
        "clone_speakers": len(speakers),
        "clone_speakers_by_gender": dict(by_gender),
        "style_names": sorted(styles),
        "n_spotcheck_probes": len(spotcheck),
        "spotcheck_languages": sorted({str(p.get("language")) for p in spotcheck}),
        "old_text_hash_count": len(old_all),
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    hours = sum(float(r.get("duration") or 0.0) for r in rows) / 3600.0
    return {
        "rows": len(rows),
        "hours": round(hours, 4),
        "unique_speakers": len({str(r.get("speaker_id")) for r in rows if r.get("speaker_id")}),
        "languages": dict(Counter(str(r.get("language")) for r in rows if r.get("language"))),
        "styles": dict(Counter(str(r.get("style")) for r in rows if r.get("style"))),
        "genders": dict(Counter(str(r.get("gender")) for r in rows if r.get("gender"))),
    }


if __name__ == "__main__":
    # Tiny guard for accidental direct execution: this is a library, not a CLI task.
    if "--help" in sys.argv:
        print(__doc__)
        raise SystemExit(0)
    raise SystemExit("v2_common.py is a helper library; import it from the v2 scripts.")
