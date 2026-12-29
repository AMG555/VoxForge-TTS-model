#!/usr/bin/env python3
"""VoxForge v3 OmniVoice LoRA R&D evaluation (routed, validation-gated ASR).

Why a separate v3 evaluator:
  * The v2 frozen evaluation and its pinned scripts stay untouched.
  * v2 grading used Whisper `medium`, which emitted wrong scripts for most
    Malayalam clips and cannot represent Odia at all. v3 routes ASR
    (`ml -> vegam_ct2`, `or -> aksabar_hf`, others -> `systran_ct2`) and only
    makes CER/script claims for languages whose engine passes a real-audio
    validation gate (`v3_asr.validate_asr_languages`).
  * Fresh Malayalam gates are valid only when Malayalam is ASR-trusted.
  * Other-language retention grading uses only routed trusted languages and
    reports untrusted languages explicitly as ASR-unaudited (audio health,
    speaker and prosody only).

Subcommands:
  validate-asr  Validate routed ASR engines on real reference/target audio.
  grade         Grade base + candidate outputs, apply v2 gate rules + v3 ASR
                trust checks; writes fresh / spotcheck / dev reports.
  select-dev    Apply the pinned v2 pure selection rule to a v3 dev report.
  kit           Thin wrapper around the pinned v2 blind listener-kit builder.

Does not upload anything, never reads/prints tokens, never edits v2 files.
`--self-test` runs on CPU with fake engines and synthetic audio.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import shutil
import sys
import tempfile
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from v2_common import atomic_write_json, load_json, log, sha256_file, verify_eval_freeze  # noqa: E402
from v2_grade_common import (  # noqa: E402
    BOOT_N_DEFAULT,
    BOOT_SEED_DEFAULT,
    GradingBackend,
    add_clone_top1,
    grade_probe_pair,
    summarize_rows,
)
from v3_asr import (  # noqa: E402
    ENGINE_MODEL_KEYS,
    ROUTE_DEFAULT,
    ROUTE_ML,
    ROUTE_OR,
    VALIDATION_DEFAULTS,
    RoutedASRBackend,
    validate_asr_languages,
)

import v2_eval as ev2  # noqa: E402
import v2_dev_eval as dev2  # noqa: E402

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GRADE_CACHE_SCHEMA = "v3_resume_v1"
PINNED_PROBE_FILES = ("probes.json", "spotcheck_probes.json")


# --------------------------------------------------------------------------- #
# Config pin verification (read-only; v3 config pins v2 + v3 files)
# --------------------------------------------------------------------------- #


def _is_sha256_hex(value: Any) -> bool:
    return isinstance(value, str) and bool(SHA256_RE.fullmatch(value))


def _safe_pin_path(repo_dir: pathlib.Path, rel: Any) -> pathlib.Path:
    if not isinstance(rel, str) or not rel.strip():
        raise ValueError("pin path must be a non-empty string")
    if "\\" in rel or ":" in rel:
        raise ValueError(f"unsafe pin path (use relative posix path): {rel!r}")
    p = pathlib.PurePosixPath(rel)
    if p.is_absolute() or any(part in ("", ".", "..") for part in p.parts) or not p.parts:
        raise ValueError(f"unsafe pin path: {rel!r}")
    path = (repo_dir / pathlib.Path(*p.parts)).resolve()
    if path != repo_dir and repo_dir not in path.parents:
        raise ValueError(f"pin path escapes repo: {rel!r}")
    return path


def verify_config_pins(
    config_path: pathlib.Path | str,
    *,
    repo_dir: pathlib.Path | str = REPO,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every SHA-256 pin + required config blocks in the v3 config."""
    config_path = pathlib.Path(config_path).resolve()
    repo_dir = pathlib.Path(repo_dir).resolve()
    cfg = load_json(config_path)
    if not isinstance(cfg, dict):
        raise SystemExit(f"ERROR: v3 config must be a JSON object: {config_path}")
    pins = cfg.get("frozen_files_sha256")
    if not isinstance(pins, dict) or not pins:
        raise SystemExit(f"ERROR: v3 config has no frozen_files_sha256: {config_path}")
    errors: list[str] = []
    verified: list[str] = []
    for rel, expected in sorted(pins.items()):
        try:
            path = _safe_pin_path(repo_dir, rel)
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if not _is_sha256_hex(expected):
            errors.append(f"pin for {rel} is not a lowercase 64-hex SHA-256: {expected!r}")
            continue
        if not path.is_file():
            errors.append(f"pinned file missing: {rel} ({path})")
            continue
        actual = sha256_file(path)
        if actual != expected:
            errors.append(f"pin mismatch for {rel}: actual {actual} != expected {expected}")
        else:
            verified.append(rel)
    driver_rel = "train/v3_colab_driver.py"
    if driver_rel not in pins:
        errors.append(f"v3 config does not pin the driver ({driver_rel})")
    freeze = cfg.get("freeze")
    if not isinstance(freeze, dict):
        errors.append("v3 config missing freeze block")
    else:
        for key in ("v2_config_sha256", "freeze_sha256", "probes_sha256", "spotcheck_probes_sha256"):
            if not _is_sha256_hex(freeze.get(key)):
                errors.append(f"freeze.{key} must be a lowercase 64-hex SHA-256 pin")
    gates = cfg.get("gates")
    if not isinstance(gates, dict) or not isinstance(gates.get("asr_validation"), dict) or not gates["asr_validation"]:
        errors.append("v3 config must define a non-empty gates.asr_validation object")
    if errors:
        raise SystemExit("ERROR: v3 config pin verification FAILED:\n  " + "\n  ".join(errors))
    return cfg, {"verified_files": len(verified), "pins": dict(sorted(pins.items()))}


def verify_frozen_eval_binding(
    cfg: dict[str, Any] | None,
    *,
    eval_dir: pathlib.Path,
    frozen_config_path: pathlib.Path,
) -> dict[str, Any]:
    """Verify the pinned v2 frozen eval dir and bind it to the v3 config pins."""
    if not isinstance(cfg, dict):
        raise SystemExit("ERROR: v3 config required to bind frozen eval (fail closed)")
    fz = cfg.get("freeze")
    if not isinstance(fz, dict):
        raise SystemExit("ERROR: v3 config missing freeze block")
    for key in ("v2_config_sha256", "freeze_sha256", "probes_sha256", "spotcheck_probes_sha256"):
        if not _is_sha256_hex(fz.get(key)):
            raise SystemExit(f"ERROR: v3 config freeze.{key} missing/invalid")
    try:
        _excl, manifest = verify_eval_freeze(eval_dir, frozen_config_path)
    except Exception as exc:
        raise SystemExit(f"ERROR: v2 frozen eval verification failed: {type(exc).__name__}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise SystemExit("ERROR: frozen eval manifest invalid")
    if not (manifest.get("audit") or {}).get("ok"):
        raise SystemExit("ERROR: frozen eval manifest audit.ok is not true")
    config_sha = sha256_file(frozen_config_path)
    freeze_sha = str(manifest.get("freeze_sha256") or "")
    if config_sha != fz["v2_config_sha256"]:
        raise SystemExit(
            f"ERROR: v2 frozen config SHA mismatch: actual {config_sha} != v3 pin {fz['v2_config_sha256']}"
        )
    if freeze_sha != fz["freeze_sha256"]:
        raise SystemExit(
            f"ERROR: frozen eval freeze_sha256 mismatch: actual {freeze_sha} != v3 pin {fz['freeze_sha256']}"
        )
    bound = (manifest.get("frozen_config") or {}).get("sha256")
    if bound != config_sha:
        raise SystemExit(
            f"ERROR: frozen eval manifest is bound to config {bound}, not {config_sha}"
        )
    files = manifest.get("files_sha256")
    if not isinstance(files, dict):
        raise SystemExit("ERROR: frozen eval manifest missing files_sha256")
    for name, pin_key in (("probes.json", "probes_sha256"), ("spotcheck_probes.json", "spotcheck_probes_sha256")):
        expected = files.get(name)
        if not _is_sha256_hex(expected):
            raise SystemExit(f"ERROR: frozen eval manifest missing {name} hash")
        if expected != fz[pin_key]:
            raise SystemExit(
                f"ERROR: frozen eval {name} hash {expected} != v3 pin {fz[pin_key]}"
            )
    return {"freeze_sha256": freeze_sha, "config_sha256": config_sha, "manifest": manifest}


# --------------------------------------------------------------------------- #
# ASR validation + gate composition (pure)
# --------------------------------------------------------------------------- #

VALIDATION_THRESHOLD_KEYS = (
    "min_script_ok_rate", "max_mean_cer", "min_clips", "max_probes_per_language",
)


def validate_validation_shape(validation: Any, *, probe_languages: list[str] | None = None) -> None:
    """Fail-closed structural validation of an ASR validation object.

    Gate reports must carry a complete, internally consistent validation
    object: thresholds, non-overlapping trusted/untrusted language lists, and
    a per-language decision with boolean trust and a non-empty reason for
    every probe language. Missing/inconsistent trust data is rejected.
    """
    if not isinstance(validation, dict):
        raise ValueError("ASR validation must be a JSON object")
    thr = validation.get("thresholds")
    if not isinstance(thr, dict):
        raise ValueError("ASR validation missing thresholds object")
    for key in VALIDATION_THRESHOLD_KEYS:
        if key not in thr:
            raise ValueError(f"ASR validation thresholds missing {key}")
        try:
            float(thr[key])
        except Exception as exc:
            raise ValueError(f"ASR validation threshold {key} is not numeric: {thr[key]!r}") from exc
    trusted = validation.get("trusted_languages")
    untrusted = validation.get("untrusted_languages")
    per_lang = validation.get("per_language")
    if not isinstance(trusted, list) or not all(isinstance(x, str) and x for x in trusted):
        raise ValueError("ASR validation trusted_languages must be a list of non-empty strings")
    if not isinstance(untrusted, list) or not all(isinstance(x, str) and x for x in untrusted):
        raise ValueError("ASR validation untrusted_languages must be a list of non-empty strings")
    trusted_set = set(trusted)
    untrusted_set = set(untrusted)
    if len(trusted_set) != len(trusted) or len(untrusted_set) != len(untrusted):
        raise ValueError("ASR validation language lists contain duplicates")
    if trusted_set & untrusted_set:
        raise ValueError("ASR validation trusted/untrusted languages overlap")
    if not isinstance(per_lang, dict) or not per_lang:
        raise ValueError("ASR validation per_language missing or empty")
    listed = trusted_set | untrusted_set
    if set(per_lang) != listed:
        raise ValueError("ASR validation per_language keys do not match trusted/untrusted lists")
    for lang in sorted(listed):
        info = per_lang.get(lang)
        if not isinstance(info, dict):
            raise ValueError(f"ASR validation per_language.{lang} must be an object")
        flag = info.get("trusted")
        if not isinstance(flag, bool):
            raise ValueError(f"ASR validation per_language.{lang}.trusted must be boolean")
        if flag != (lang in trusted_set):
            raise ValueError(
                f"ASR validation per_language.{lang}.trusted inconsistent with trusted_languages"
            )
        if not isinstance(info.get("reason"), str) or not info["reason"].strip():
            raise ValueError(f"ASR validation per_language.{lang}.reason missing/empty")
    if probe_languages is not None:
        probe_set = {str(x) for x in probe_languages if str(x)}
        if not probe_set:
            raise ValueError("probe_languages must be non-empty")
        missing = sorted(probe_set - listed)
        extra = sorted(listed - probe_set)
        if missing:
            raise ValueError(f"ASR validation missing trust decision for probe language(s): {missing}")
        if extra:
            raise ValueError(f"ASR validation includes non-probe language(s): {extra}")


def _require_freeze_info(freeze_info: Any, *, required: bool) -> dict[str, Any] | None:
    if freeze_info is None:
        if required:
            raise ValueError("freeze_info with pinned eval freeze/config SHA-256 is required")
        return None
    if not isinstance(freeze_info, dict):
        raise ValueError("freeze_info must be an object")
    for key in ("freeze_sha256", "config_sha256"):
        if not _is_sha256_hex(freeze_info.get(key)):
            raise ValueError(f"freeze_info.{key} must be a lowercase 64-hex SHA-256")
    return freeze_info


def run_asr_validation(
    backend: RoutedASRBackend,
    probes: list[dict[str, Any]],
    eval_dir: pathlib.Path | str,
    cfg: dict[str, Any] | None = None,
    *,
    languages: list[str] | None = None,
) -> dict[str, Any]:
    eval_path = pathlib.Path(eval_dir)

    def resolver(probe: dict[str, Any], which: str) -> pathlib.Path:
        return ev2.resolve_probe_audio(probe, which, eval_path)

    return validate_asr_languages(backend, probes, resolver, cfg, languages=languages)


def _finish_gates(gates: dict[str, Any], extra_checks: list[dict[str, Any]], validation: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(gates))
    out.setdefault("checks", []).extend(extra_checks)
    out["failed"] = [c["name"] for c in out["checks"] if not c["passed"]]
    out["passed"] = not out["failed"]
    out["verdict"] = "PASS" if out["passed"] else "FAIL"
    per_lang = validation.get("per_language") or {}
    out["v3_asr_validation"] = {
        "trusted_languages": list(validation.get("trusted_languages") or []),
        "untrusted_languages": list(validation.get("untrusted_languages") or []),
        "thresholds": dict(validation.get("thresholds") or {}),
        "reasons": {
            str(lang): str((per_lang.get(lang) or {}).get("reason") or "")
            for lang in sorted(per_lang)
        },
    }
    return out


def evaluate_fresh_gates_with_trust(
    base_summary: dict[str, Any],
    cand_summary: dict[str, Any],
    paired: dict[str, Any],
    *,
    validation: dict[str, Any],
    probe_languages: list[str],
    thresholds: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """v2 fresh gates + mandatory explicit routed-ASR trust/coverage checks."""
    validate_validation_shape(validation, probe_languages=probe_languages)
    gates = ev2.evaluate_fresh_gates(base_summary, cand_summary, paired, thresholds)
    trusted = {str(x) for x in (validation.get("trusted_languages") or [])}
    probe_langs = sorted({str(x) for x in probe_languages if str(x)})
    per_lang = validation.get("per_language") or {}

    def lang_reason(lang: str) -> str:
        return str((per_lang.get(lang) or {}).get("reason") or "missing_validation")

    missing = [l for l in probe_langs if l not in trusted]
    detail_missing = "; ".join(f"{l}: {lang_reason(l)}" for l in missing)
    extra: list[dict[str, Any]] = [{
        "name": "asr_probe_languages_trusted",
        "passed": bool(probe_langs) and not missing,
        "detail": (
            f"trusted={sorted(trusted)} probe_languages={probe_langs}"
            + (f" untrusted: {detail_missing}" if missing else "")
        ),
    }]
    c_n_probes = int(cand_summary.get("n_probes") or 0)
    c_n_asr = int(cand_summary.get("n_asr_graded") or 0)
    b_n_usable = int(base_summary.get("n_outputs_usable") or 0)
    b_n_asr = int(base_summary.get("n_asr_graded") or 0)
    extra.append({
        "name": "asr_all_candidate_probes_graded",
        "passed": c_n_probes > 0 and c_n_asr == c_n_probes,
        "detail": f"candidate ASR-graded={c_n_asr} probes={c_n_probes}",
    })
    extra.append({
        "name": "asr_all_base_usable_graded",
        "passed": b_n_usable > 0 and b_n_asr == b_n_usable,
        "detail": f"base ASR-graded={b_n_asr} usable={b_n_usable}",
    })
    return _finish_gates(gates, extra, validation)


def evaluate_retention_gates_with_trust(
    base_summary: dict[str, Any],
    cand_summary: dict[str, Any],
    paired: dict[str, Any],
    paired_by_language: dict[str, Any],
    *,
    validation: dict[str, Any],
    probe_languages: list[str],
    supported_langs: set[str] | None = None,
    thresholds: dict[str, Any] | None = None,
    base_by_language: dict[str, Any] | None = None,
    cand_by_language: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """v2 retention gates restricted to routed-ASR-trusted languages only."""
    validate_validation_shape(validation, probe_languages=probe_languages)
    trusted = {str(x) for x in (validation.get("trusted_languages") or [])}
    if supported_langs is None:
        supported = set(trusted)
    else:
        supported = {str(x) for x in supported_langs} & trusted
    gates = ev2.evaluate_retention_gates(
        base_summary,
        cand_summary,
        paired,
        paired_by_language,
        probe_languages=list(probe_languages),
        supported_langs=supported,
        thresholds=thresholds,
    )
    unsupported = list(gates.get("asr_unsupported_languages") or [])
    gates["asr_note"] = (
        "Routed ASR validation trusted only "
        f"{sorted(gates.get('supported_asr_languages') or [])}; "
        f"untrusted/unvalidated probe languages {unsupported} were NOT ASR-graded "
        "(no CER/script claim; audio health/speaker/prosody only). "
        "Fresh Malayalam gates require Malayalam ASR trust separately."
    )
    extra: list[dict[str, Any]] = []
    if base_by_language is not None and cand_by_language is not None:
        for lang in gates.get("supported_asr_languages") or []:
            b = (base_by_language.get(lang) or {}).get("summary") or {}
            c = (cand_by_language.get(lang) or {}).get("summary") or {}
            b_usable = int(b.get("n_outputs_usable") or 0)
            b_asr = int(b.get("n_asr_graded") or 0)
            c_usable = int(c.get("n_outputs_usable") or 0)
            c_asr = int(c.get("n_asr_graded") or 0)
            extra.append({
                "name": f"asr_graded_supported_{lang}",
                "passed": (
                    b_usable > 0 and c_usable > 0
                    and b_asr == b_usable and c_asr == c_usable
                ),
                "detail": (
                    f"{lang}: base {b_asr}/{b_usable} cand {c_asr}/{c_usable} "
                    "usable outputs ASR-graded"
                ),
            })
    return _finish_gates(gates, extra, validation)


# --------------------------------------------------------------------------- #
# Grade report construction (resumable per-probe cache)
# --------------------------------------------------------------------------- #


def _grade_cache_file(cache_dir: pathlib.Path | str, model: str, probe_id: str) -> pathlib.Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", str(probe_id))[:80] or "probe"
    digest = hashlib.sha1(str(probe_id).encode("utf-8")).hexdigest()[:10]
    return pathlib.Path(cache_dir) / str(model) / f"{safe}_{digest}.json"


def _grade_cache_key(
    *,
    model: str,
    probe: dict[str, Any],
    probes_sha256: str,
    gen_wav: pathlib.Path,
    asr_enabled: bool,
) -> dict[str, Any]:
    return {
        "schema": GRADE_CACHE_SCHEMA,
        "model": str(model),
        "probe_id": str(probe["id"]),
        "probes_sha256": str(probes_sha256),
        "gen_wav_sha256": sha256_file(gen_wav) if gen_wav.is_file() else None,
        "language": str(probe.get("language") or "ml"),
        "kind": probe.get("kind"),
        "target_text": str(probe.get("target_text") or ""),
        "ref_text": str(probe.get("ref_text") or ""),
        "asr_enabled": bool(asr_enabled),
    }


def _grade_models_resumable(
    probes: list[dict[str, Any]],
    *,
    outputs_dir: pathlib.Path,
    models: list[str],
    eval_dir: pathlib.Path | None,
    backend: GradingBackend,
    supported: set[str],
    probes_sha256: str,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Grade each model per probe, reusing hash-matched per-probe cache rows."""

    def resolver(probe: dict[str, Any], which: str) -> pathlib.Path:
        return ev2.resolve_probe_audio(probe, which, eval_dir)

    out: dict[str, dict[str, Any]] = {}
    for model in models:
        model_dir = pathlib.Path(outputs_dir) / model
        if not model_dir.is_dir():
            raise SystemExit(f"ERROR: model output dir missing: {model_dir}")
        rows: list[dict[str, Any]] = []
        cache_hits = 0
        for probe in probes:
            wav = model_dir / f"{probe['id']}.wav"
            language = str(probe.get("language") or "ml")
            asr_enabled = bool(
                backend.enable_asr
                and getattr(backend, "whisper_model", None) is not None
                and language in supported
            )
            key = _grade_cache_key(
                model=model, probe=probe, probes_sha256=probes_sha256,
                gen_wav=wav, asr_enabled=asr_enabled,
            )
            cache_path = _grade_cache_file(cache_dir, model, probe["id"]) if cache_dir else None
            row: dict[str, Any] | None = None
            if cache_path is not None and cache_path.is_file():
                try:
                    cached = load_json(cache_path)
                    if (
                        isinstance(cached, dict)
                        and cached.get("key") == key
                        and isinstance(cached.get("row"), dict)
                        and cached["row"].get("probe_id") == probe["id"]
                        and cached["row"].get("language") == language
                    ):
                        row = cached["row"]
                        cache_hits += 1
                except Exception:
                    row = None
            if row is None:
                row = grade_probe_pair(
                    probe,
                    gen_wav=wav,
                    backend=backend,
                    audio_resolver=resolver,
                    supported_langs=supported,
                )
                if cache_path is not None:
                    atomic_write_json(cache_path, {"key": key, "row": row})
            if row.get("output_usable"):
                row["_gen_path"] = str(wav)
            else:
                row.pop("_gen_path", None)
            rows.append(row)
            log(
                f"grade {model}: {probe['id']} kind={probe.get('kind')} "
                f"cer={row.get('asr_cer')} usable={row.get('output_usable')}"
            )
        add_clone_top1(rows, probes, backend, resolver)
        clean_rows = [{k: v for k, v in r.items() if not str(k).startswith("_")} for r in rows]
        by_lang: dict[str, dict[str, Any]] = {}
        for lang in sorted({str(p.get("language") or "") for p in probes}):
            lang_rows = [r for r in rows if str(r.get("language") or "") == lang]
            by_lang[lang] = summarize_rows(lang_rows)
        out[model] = {
            "summary": summarize_rows(rows),
            "by_language": by_lang,
            "rows": clean_rows,
            "cache_hits": cache_hits,
            "cache_total": len(rows),
        }
        if cache_dir is not None:
            log(f"grade {model}: per-probe cache hits {cache_hits}/{len(rows)}")
    return out


def build_grade_report(
    probes: list[dict[str, Any]],
    *,
    outputs_dir: pathlib.Path,
    models: list[str],
    eval_dir: pathlib.Path | None,
    backend: GradingBackend,
    supported: set[str],
    base_model: str,
    candidate_model: str | None,
    seed: int,
    n_boot: int,
    validation: dict[str, Any],
    report_kind: str,
    probes_path: pathlib.Path | None = None,
    freeze_info: dict[str, Any] | None = None,
    asr_label: str | None = None,
    speaker_label: str | None = None,
    asr_config: dict[str, Any] | None = None,
    cache_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Grade all requested models and assemble the v3 report.

    Fail-closed checks: explicit, internally consistent ASR validation that
    covers every probe language; an existing probes file hashed into the
    report (and matched against validation's probes hash when present); and
    pinned freeze/config SHA-256 info for fresh/spotcheck reports.
    """
    if report_kind not in {"fresh", "spotcheck", "dev"}:
        raise ValueError(f"unknown report_kind: {report_kind!r}")
    if not isinstance(probes, list) or not probes or not all(isinstance(p, dict) for p in probes):
        raise ValueError("probes must be a non-empty list of probe objects")
    if not models or any(not isinstance(m, str) or not m for m in models):
        raise ValueError("models must be a non-empty list of names")
    if len(set(models)) != len(models):
        raise ValueError("models contains duplicates")
    if base_model not in models:
        raise ValueError(f"base model {base_model!r} missing from models")
    if report_kind != "dev":
        if not candidate_model or candidate_model not in models or candidate_model == base_model:
            raise ValueError(f"candidate model {candidate_model!r} must be in models and differ from base")
    elif candidate_model is not None and (candidate_model not in models or candidate_model == base_model):
        raise ValueError(f"candidate model {candidate_model!r} must be in models and differ from base")
    probe_ids = [str(p.get("id") or "") for p in probes]
    if any(not pid for pid in probe_ids) or len(set(probe_ids)) != len(probe_ids):
        raise ValueError("probes must have unique non-empty ids")
    probe_languages = sorted({str(p.get("language") or "") for p in probes})
    if any(not lang for lang in probe_languages):
        raise ValueError("every probe must have a non-empty language")
    validate_validation_shape(validation, probe_languages=probe_languages)
    if probes_path is None:
        raise ValueError("probes_path is required to bind the probe hash into the report")
    probes_path = pathlib.Path(probes_path)
    if not probes_path.is_file():
        raise ValueError(f"probes file missing: {probes_path}")
    probes_sha = sha256_file(probes_path)
    val_probes_sha = validation.get("probes_sha256")
    if val_probes_sha is not None and val_probes_sha != probes_sha:
        raise ValueError(
            f"ASR validation probes_sha256 {val_probes_sha} != probes file {probes_sha}"
        )
    freeze_ok = _require_freeze_info(freeze_info, required=(report_kind != "dev"))
    if freeze_ok is not None:
        val_freeze_sha = validation.get("freeze_sha256")
        if val_freeze_sha is not None and val_freeze_sha != freeze_ok["freeze_sha256"]:
            raise ValueError(
                f"ASR validation freeze_sha256 {val_freeze_sha} != "
                f"freeze_info {freeze_ok['freeze_sha256']}"
            )
    validation_sha = hashlib.sha256(
        json.dumps(validation, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()

    model_reports = _grade_models_resumable(
        probes,
        outputs_dir=outputs_dir,
        models=models,
        eval_dir=eval_dir,
        backend=backend,
        supported=supported,
        probes_sha256=probes_sha,
        cache_dir=cache_dir,
    )
    if report_kind == "dev" and candidate_model is None:
        paired, paired_by_lang = None, None
    else:
        paired, paired_by_lang = ev2._load_grade_context(
            probes=probes,
            models=model_reports,
            base_model=base_model,
            candidate_model=str(candidate_model),
            seed=seed,
            n_boot=n_boot,
        )
    thresholds_cfg = asr_config or {}
    report: dict[str, Any] = {
        "schema_version": 1,
        "pipeline": "v3_omnivoice_lora",
        "report_kind": report_kind,
        "probes": str(probes_path),
        "probes_sha256": probes_sha,
        "eval_dir": str(eval_dir) if eval_dir is not None else None,
        "freeze_sha256": (freeze_ok or {}).get("freeze_sha256"),
        "v2_config_sha256": (freeze_ok or {}).get("config_sha256"),
        "base_model": base_model,
        "candidate_model": candidate_model,
        "probe_languages": probe_languages,
        "asr_supported_langs": sorted(supported),
        "asr_unsupported_langs": sorted([l for l in probe_languages if l not in supported]),
        "asr_validation": validation,
        "asr_validation_sha256": validation_sha,
        "boot_seed": seed,
        "boot_n": n_boot,
        "backend": {
            "asr": asr_label or getattr(backend, "asr_label", "unknown"),
            "speaker": speaker_label or getattr(backend, "speaker_label", "unknown"),
            "whisper_model": getattr(backend, "whisper_model", None),
        },
        "grade_cache": (
            {"schema": GRADE_CACHE_SCHEMA, "dir": str(cache_dir)}
            if cache_dir is not None else None
        ),
        "models": model_reports,
        "paired": paired,
        "paired_by_language": paired_by_lang,
    }
    if report_kind == "dev" and candidate_model is None:
        report["gates"] = None
        report["note"] = "Dev report for selection only; fresh/spot gates are not applied here."
        return report
    base_summary = model_reports[base_model]["summary"]
    cand_summary = model_reports[str(candidate_model)]["summary"]
    fresh_thr = (thresholds_cfg.get("fresh_thresholds") if thresholds_cfg else None)
    retention_thr = (thresholds_cfg.get("retention_thresholds") if thresholds_cfg else None)
    if report_kind == "fresh":
        gates = evaluate_fresh_gates_with_trust(
            base_summary,
            cand_summary,
            paired,
            validation=validation,
            probe_languages=probe_languages,
            thresholds=fresh_thr,
        )
        report["fresh_gates"] = gates
        report["gates"] = gates
    elif report_kind == "spotcheck":
        gates = evaluate_retention_gates_with_trust(
            base_summary,
            cand_summary,
            paired,
            paired_by_lang,
            validation=validation,
            probe_languages=probe_languages,
            supported_langs=supported,
            thresholds=retention_thr,
            base_by_language=model_reports[base_model].get("by_language"),
            cand_by_language=model_reports[str(candidate_model)].get("by_language"),
        )
        report["retention_gates"] = gates
        report["gates"] = gates
    else:
        report["gates"] = None
        report["note"] = "Dev report for selection only; fresh/spot gates are not applied here."
    return report


# --------------------------------------------------------------------------- #
# CLI commands
# --------------------------------------------------------------------------- #


def _model_dirs_from_args(args: argparse.Namespace) -> dict[str, pathlib.Path]:
    dirs = {
        "vegam_ml": pathlib.Path(args.vegam_dir).resolve(),
        "aksabar_odia": pathlib.Path(args.aksabar_dir).resolve(),
        "systran_medium": pathlib.Path(args.systran_dir).resolve(),
    }
    missing = [f"{k}={v}" for k, v in dirs.items() if not v.is_dir()]
    if missing:
        raise SystemExit("ERROR: ASR model snapshot dir(s) missing: " + ", ".join(missing))
    return dirs


def _build_backend(args: argparse.Namespace, *, enable_speaker: bool) -> RoutedASRBackend:
    return RoutedASRBackend(
        _model_dirs_from_args(args),
        asr_device=args.asr_device,
        asr_compute_type=args.asr_compute_type,
        speaker_device=args.speaker_device,
        enable_asr=True,
        enable_speaker=enable_speaker,
        beam_size=5,
    )


def _require_pinned_inputs(args: argparse.Namespace, *, eval_dir: pathlib.Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Require + verify the pinned v3 config and pinned v2 frozen eval binding."""
    if not getattr(args, "v3_config", None):
        raise SystemExit("ERROR: --v3-config is required (fail closed: pinned v3 config)")
    if not getattr(args, "frozen_config", None):
        raise SystemExit("ERROR: --frozen-config is required (fail closed: pinned v2 frozen config)")
    cfg, pins = verify_config_pins(args.v3_config)
    log(f"verified v3 config pins: {args.v3_config} ({pins['verified_files']} files)")
    freeze_info = verify_frozen_eval_binding(
        cfg, eval_dir=eval_dir, frozen_config_path=pathlib.Path(args.frozen_config).resolve()
    )
    log(f"verified v2 frozen eval: freeze_sha256={freeze_info['freeze_sha256'][:16]}...")
    return cfg, freeze_info


def cmd_validate_asr(args: argparse.Namespace) -> int:
    eval_dir = pathlib.Path(args.eval_dir).resolve()
    cfg, freeze_info = _require_pinned_inputs(args, eval_dir=eval_dir)
    probes_path = pathlib.Path(args.probes).resolve() if args.probes else (eval_dir / "probes.json")
    if not probes_path.is_file():
        raise SystemExit(f"ERROR: probes file missing: {probes_path}")
    probes = load_json(probes_path)
    if not isinstance(probes, list) or not probes:
        raise SystemExit(f"ERROR: probes file empty or not a list: {probes_path}")
    backend = _build_backend(args, enable_speaker=False)
    validation_cfg = cfg["gates"]["asr_validation"]
    languages = [x.strip() for x in args.languages.split(",") if x.strip()] if args.languages else None
    validation = run_asr_validation(backend, probes, eval_dir, validation_cfg, languages=languages)
    validation["probes"] = str(probes_path)
    validation["probes_sha256"] = sha256_file(probes_path)
    validation["freeze_sha256"] = freeze_info["freeze_sha256"]
    validation["v2_config_sha256"] = freeze_info["config_sha256"]
    validation["v3_config_sha256"] = sha256_file(pathlib.Path(args.v3_config).resolve())
    validation["backend"] = {"asr": backend.asr_label, "whisper_model": backend.whisper_model}
    if args.out:
        out = pathlib.Path(args.out).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out, validation)
        log(f"wrote ASR validation report: {out}")
    print(json.dumps({
        "trusted_languages": validation["trusted_languages"],
        "untrusted_languages": validation["untrusted_languages"],
        "per_language": {
            k: {"trusted": v.get("trusted"), "reason": v.get("reason"), "mean_cer": v.get("mean_cer")}
            for k, v in validation["per_language"].items()
        },
    }, ensure_ascii=False, indent=2))
    return 0


def cmd_grade(args: argparse.Namespace) -> int:
    eval_dir = pathlib.Path(args.eval_dir).resolve()
    cfg, freeze_info = _require_pinned_inputs(args, eval_dir=eval_dir)
    probes_path = pathlib.Path(args.probes).resolve() if args.probes else (eval_dir / "probes.json")
    if not probes_path.is_file():
        raise SystemExit(f"ERROR: probes file missing: {probes_path}")
    probes_sha = sha256_file(probes_path)
    if args.report_kind == "fresh":
        expected_probes_sha = cfg["freeze"]["probes_sha256"]
        if probes_sha != expected_probes_sha:
            raise SystemExit(
                f"ERROR: fresh grade probes {probes_path} sha256 {probes_sha} != pinned {expected_probes_sha}"
            )
    elif args.report_kind == "spotcheck":
        expected_probes_sha = cfg["freeze"]["spotcheck_probes_sha256"]
        if probes_sha != expected_probes_sha:
            raise SystemExit(
                f"ERROR: spotcheck grade probes {probes_path} sha256 {probes_sha} != pinned {expected_probes_sha}"
            )
    probes = load_json(probes_path)
    if not isinstance(probes, list) or not probes:
        raise SystemExit(f"ERROR: probes file empty or not a list: {probes_path}")
    outputs_dir = pathlib.Path(args.outputs_dir).resolve()
    models = (
        [m.strip() for m in args.models.split(",") if m.strip()]
        if args.models else sorted(p.name for p in outputs_dir.iterdir() if p.is_dir())
    )
    if args.base_model not in models:
        raise SystemExit(f"ERROR: base model {args.base_model!r} not in models {models}")
    candidate = args.candidate_model
    others = [m for m in models if m != args.base_model]
    if not candidate and args.report_kind != "dev":
        if len(others) != 1:
            raise SystemExit(f"ERROR: pass --candidate-model; non-base models are {others}")
        candidate = others[0]
    if candidate is not None and (candidate not in models or candidate == args.base_model):
        raise SystemExit(f"ERROR: candidate {candidate!r} must be in models and differ from base {args.base_model!r}")
    if args.report_kind == "dev" and candidate is None and not others:
        raise SystemExit("ERROR: dev grading needs at least one non-base model")
    cache_dir: pathlib.Path | None = None
    if args.grade_cache_dir:
        cache_dir = pathlib.Path(args.grade_cache_dir).resolve()
        if cache_dir.exists() and not cache_dir.is_dir():
            raise SystemExit(f"ERROR: --grade-cache-dir is not a directory: {cache_dir}")

    backend = _build_backend(args, enable_speaker=True)
    validation_cfg = cfg["gates"]["asr_validation"]
    languages = [x.strip() for x in args.validate_languages.split(",") if x.strip()] if args.validate_languages else None
    validation = run_asr_validation(backend, probes, eval_dir, validation_cfg, languages=languages)
    validation["probes"] = str(probes_path)
    validation["probes_sha256"] = probes_sha
    validation["freeze_sha256"] = freeze_info["freeze_sha256"]
    validation["v2_config_sha256"] = freeze_info["config_sha256"]
    validation["v3_config_sha256"] = sha256_file(pathlib.Path(args.v3_config).resolve())
    validation["backend"] = {"asr": backend.asr_label, "whisper_model": backend.whisper_model}
    if args.validation_out:
        vout = pathlib.Path(args.validation_out).resolve()
        vout.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(vout, validation)
        log(f"wrote ASR validation report: {vout}")
    trusted = sorted(set(validation.get("trusted_languages") or []))
    log(
        f"routed ASR validation: trusted={trusted} "
        f"untrusted={validation.get('untrusted_languages')}"
    )
    supported = set(trusted)
    report = build_grade_report(
        probes,
        outputs_dir=outputs_dir,
        models=models,
        eval_dir=eval_dir,
        backend=backend,
        supported=supported,
        base_model=args.base_model,
        candidate_model=candidate,
        seed=args.boot_seed,
        n_boot=args.boot_n,
        validation=validation,
        report_kind=args.report_kind,
        probes_path=probes_path,
        freeze_info=freeze_info,
        asr_label=backend.asr_label,
        speaker_label=backend.speaker_label,
        asr_config=cfg.get("gates"),
        cache_dir=cache_dir,
    )
    out = pathlib.Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, report)
    log(f"wrote {args.report_kind} grade report: {out}")
    gates = report.get("gates")
    if gates is None:
        log("dev report: no fresh/spot gate applied (selection uses dev rule)")
        return 0
    log(f"gates: {gates['verdict']} failed={gates['failed']}")
    return 0 if gates["passed"] else 2


def cmd_select_dev(args: argparse.Namespace) -> int:
    report = load_json(args.report)
    decision = dev2.select_candidate(report, mode=args.mode, base_model=args.base_model)
    decision["report"] = str(pathlib.Path(args.report).resolve())
    decision["report_sha256"] = sha256_file(args.report)
    out = pathlib.Path(args.out).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, decision)
    print(json.dumps({
        "mode": decision.get("mode"),
        "verdict": decision.get("verdict"),
        "selected_model": decision.get("selected_model"),
        "pilot_signal_any": decision.get("pilot_signal_any"),
        "candidates": {
            m: {"eligible": c.get("eligible"), "reasons": c.get("reasons")}
            for m, c in (decision.get("candidates") or {}).items()
        },
    }, ensure_ascii=False, indent=2))
    log(f"wrote dev decision: {out} verdict={decision.get('verdict')}")
    return 0


def cmd_kit(args: argparse.Namespace) -> int:
    eval_dir = pathlib.Path(args.eval_dir).resolve()
    cfg, _freeze_info = _require_pinned_inputs(args, eval_dir=eval_dir)
    probes_path = pathlib.Path(args.probes).resolve() if args.probes else (eval_dir / "probes.json")
    if not probes_path.is_file():
        raise SystemExit(f"ERROR: kit probes file missing: {probes_path}")
    expected_probes_sha = cfg["freeze"]["probes_sha256"]
    actual_probes_sha = sha256_file(probes_path)
    if actual_probes_sha != expected_probes_sha:
        raise SystemExit(
            f"ERROR: kit probes {probes_path} sha256 {actual_probes_sha} != pinned {expected_probes_sha}"
        )
    ns = argparse.Namespace(
        eval_dir=args.eval_dir,
        frozen_config=args.frozen_config,
        probes=args.probes,
        kinds=args.kinds,
        probe_ids=args.probe_ids,
        base_dir=args.base_dir,
        cand_dir=args.cand_dir,
        out_dir=args.out_dir,
        arm_a_label=args.arm_a_label,
        arm_b_label=args.arm_b_label,
        title=args.title,
        salt=args.salt,
        make_ab_script=args.make_ab_script,
        force=args.force,
    )
    return ev2.cmd_kit(ns)


# --------------------------------------------------------------------------- #
# CPU self-test (synthetic audio, fake backend, no network/models)
# --------------------------------------------------------------------------- #


def self_test() -> int:
    import numpy as np
    import soundfile as sf

    def make_wav(path: pathlib.Path, freq: float = 220.0, seconds: float = 0.6) -> None:
        sr = 16000
        t = np.arange(int(sr * seconds), dtype=np.float32) / sr
        y = 0.25 * np.sin(2 * np.pi * freq * t)
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(path), y, sr, format="WAV", subtype="PCM_16")

    # ---- pure gates: fresh trust requirement + coverage ----
    base_summary = {
        "n_probes": 4, "n_outputs_usable": 4, "n_outputs_unusable": 0, "n_asr_graded": 4,
        "cer_mean": 0.30, "speaker_cos_gen_ref_mean": 0.85,
        "speaker_cos_gen_target_real_mean": 0.84, "clone_top1_correct_n": 2,
        "style_abs_f0_std_st": 0.6, "style_abs_energy_std_db": 0.6,
        "clipped_clips": 0, "non_expected_script_clips": 0,
    }
    cand_summary = dict(base_summary, cer_mean=0.10, clone_top1_correct_n=2)
    good_paired = {
        "all": {"cer": {"mean_delta": -0.02, "ci95_high": -0.01}},
        "clone": {"speaker_cos_gen_target_real": {"mean_delta": 0.001, "ci95_low": -0.003}},
        "style": {
            "cer": {"mean_delta": -0.02},
            "abs_f0_std_st": {"mean_delta": 0.0},
            "abs_energy_std_db": {"mean_delta": 0.0},
        },
        "clone_top1": {"base_correct": 2, "cand_correct": 2, "n": 2},
    }
    good_thresholds = {
        "min_script_ok_rate": 0.8, "max_mean_cer": 0.35,
        "min_clips": 4, "max_probes_per_language": 4,
    }
    good_validation = {
        "thresholds": dict(good_thresholds),
        "trusted_languages": ["ml"], "untrusted_languages": [],
        "per_language": {"ml": {"reason": "ok", "trusted": True}},
    }
    freeze_info = {"freeze_sha256": "a" * 64, "config_sha256": "b" * 64}
    g = evaluate_fresh_gates_with_trust(
        base_summary, cand_summary, good_paired,
        validation=good_validation, probe_languages=["ml"],
    )
    assert g["passed"] and g["verdict"] == "PASS", g
    no_trust = {
        "thresholds": dict(good_thresholds), "trusted_languages": [], "untrusted_languages": ["ml"],
        "per_language": {"ml": {"reason": "script_ok_rate(0.5<0.8)", "trusted": False}},
    }
    g2 = evaluate_fresh_gates_with_trust(
        base_summary, cand_summary, good_paired,
        validation=no_trust, probe_languages=["ml"],
    )
    assert not g2["passed"] and "asr_probe_languages_trusted" in g2["failed"], g2
    g3 = evaluate_fresh_gates_with_trust(
        base_summary, dict(cand_summary, n_asr_graded=2), good_paired,
        validation=good_validation, probe_languages=["ml"],
    )
    assert not g3["passed"] and "asr_all_candidate_probes_graded" in g3["failed"], g3

    # ---- validation shape rejects incomplete/inconsistent trust data ----
    bad_shapes = [
        None,
        {},
        {"thresholds": {}, "trusted_languages": [], "untrusted_languages": ["ml"],
         "per_language": {"ml": {"reason": "x", "trusted": False}}},
        {"thresholds": dict(good_thresholds), "trusted_languages": ["ml"], "untrusted_languages": ["ml"],
         "per_language": {"ml": {"reason": "x", "trusted": True}}},
        {"thresholds": dict(good_thresholds), "trusted_languages": ["ml"], "untrusted_languages": [],
         "per_language": {"ml": {"reason": "x", "trusted": False}}},
        {"thresholds": dict(good_thresholds), "trusted_languages": ["ml"], "untrusted_languages": [],
         "per_language": {"ml": {"reason": "", "trusted": True}}},
        {"thresholds": dict(good_thresholds), "trusted_languages": ["hi"], "untrusted_languages": [],
         "per_language": {"hi": {"reason": "ok", "trusted": True}}},
    ]
    for bad in bad_shapes:
        try:
            validate_validation_shape(bad, probe_languages=["ml"])
            raise AssertionError(f"bad validation shape should fail: {bad!r}")
        except ValueError:
            pass

    # ---- pure gates: retention only trusted languages + untrusted audit ----
    rbase = {"n_outputs_usable": 15, "n_outputs_unusable": 0, "n_asr_graded": 10,
             "non_expected_script_clips": 0}
    rcand = dict(rbase)
    paired_spot = {"all": {"cer": {"mean_delta": 0.0, "ci95_high": 0.01}}}
    pbl = {
        "hi": {"all": {"cer": {"mean_delta": -0.01, "ci95_high": 0.01}}},
        "mr": {"all": {"cer": {"mean_delta": 0.01, "ci95_high": 0.02}}},
    }
    val_spot = {
        "thresholds": dict(good_thresholds), "trusted_languages": ["hi", "mr"],
        "untrusted_languages": ["or"],
        "per_language": {
            "hi": {"reason": "ok", "trusted": True},
            "mr": {"reason": "ok", "trusted": True},
            "or": {"reason": "mean_cer(0.4>0.35)", "trusted": False},
        },
    }
    rg = evaluate_retention_gates_with_trust(
        rbase, rcand, paired_spot, pbl,
        validation=val_spot, probe_languages=["hi", "mr", "or"],
        supported_langs={"hi", "mr", "or"},  # or intersects out
    )
    assert rg["passed"] and rg["asr_unsupported_languages"] == ["or"], rg
    assert "Routed ASR validation" in rg["asr_note"] and "or" in rg["asr_note"]
    assert rg["v3_asr_validation"]["trusted_languages"] == ["hi", "mr"]
    by_base = {"hi": {"summary": {"n_outputs_usable": 5, "n_asr_graded": 5}},
               "mr": {"summary": {"n_outputs_usable": 5, "n_asr_graded": 5}}}
    by_cand = {"hi": {"summary": {"n_outputs_usable": 5, "n_asr_graded": 5}},
               "mr": {"summary": {"n_outputs_usable": 5, "n_asr_graded": 4}}}
    rg2 = evaluate_retention_gates_with_trust(
        rbase, rcand, paired_spot, pbl,
        validation=val_spot, probe_languages=["hi", "mr", "or"],
        base_by_language=by_base, cand_by_language=by_cand,
    )
    assert not rg2["passed"] and "asr_graded_supported_mr" in rg2["failed"], rg2
    bad_pbl = json.loads(json.dumps(pbl))
    bad_pbl["mr"]["all"]["cer"]["mean_delta"] = 0.031
    assert not evaluate_retention_gates_with_trust(
        rbase, rcand, paired_spot, bad_pbl,
        validation=val_spot, probe_languages=["hi", "mr", "or"],
    )["passed"]

    # ---- end-to-end synthetic fresh report with fake backend ----
    with tempfile.TemporaryDirectory(prefix="v3_eval_selftest_") as td:
        tmp = pathlib.Path(td)
        eval_dir = tmp / "eval_frozen"
        probes = []
        probe_targets: dict[str, str] = {}
        for j in range(2):
            ref = eval_dir / "audio" / f"p{j}_ref.wav"
            tgt = eval_dir / "audio" / f"p{j}_tgt.wav"
            make_wav(ref, 180 + j * 10)
            make_wav(tgt, 200 + j * 10)
            pid = f"v3_test_{j}"
            probes.append({
                "id": pid, "kind": "style", "language": "ml", "style": "HAPPY",
                "gender": "Female", "speaker_id": f"S{j}",
                "ref_audio_rel": f"audio/p{j}_ref.wav",
                "target_audio_rel": f"audio/p{j}_tgt.wav",
                "ref_audio": str(ref.resolve()), "target_wav": str(tgt.resolve()),
                "ref_text": "പരീക്ഷണം ഒന്ന്", "target_text": "പരീക്ഷണം രണ്ട്",
            })
            probe_targets[pid] = "പരീക്ഷണം രണ്ട്"
        for j in range(2):
            pid = f"v3_clone_{j}"
            probes.append({
                "id": pid, "kind": "clone", "language": "ml", "style": "Extempore",
                "gender": "Female", "speaker_id": f"S{j}",
                "ref_audio_rel": f"audio/p{j}_ref.wav",
                "target_audio_rel": f"audio/p{j}_tgt.wav",
                "ref_audio": str((eval_dir / "audio" / f"p{j}_ref.wav").resolve()),
                "target_wav": str((eval_dir / "audio" / f"p{j}_tgt.wav").resolve()),
                "ref_text": "പരീക്ഷണം ഒന്ന്", "target_text": "പരീക്ഷണം മൂന്ന്",
            })
            probe_targets[pid] = "പരീക്ഷണം മൂന്ന്"
        probes_path = eval_dir / "probes.json"
        probes_path.write_text(json.dumps(probes, ensure_ascii=False), encoding="utf-8")

        outputs_dir = tmp / "outputs"
        for model, freq in (("base", 220.0), ("cand", 260.0)):
            mdir = outputs_dir / model
            mdir.mkdir(parents=True)
            for p in probes:
                make_wav(mdir / f"{p['id']}.wav", freq)

        class FakeBackend:
            whisper_model = "routed:v3"
            enable_asr = True
            asr_label = "fake:routed"
            speaker_label = "fake"

            def embed(self, path):
                # same speaker vector for ref/target/gen by speaker? Use path hash-ish.
                s = str(path)
                v = np.array([1.0, 0.0] if ("p0" in s or "S0" in s) else [0.0, 1.0], dtype=np.float32)
                if "clone" in s:
                    v = np.array([1.0, 0.0], dtype=np.float32)
                if "p1_" in s and "clone" not in s:
                    v = np.array([0.0, 1.0], dtype=np.float32)
                return v

            def feats(self, path):
                return {
                    "duration_s": 0.6, "rms_dbfs": -20.0, "peak": 0.25,
                    "clipped_samples": 0, "speech_frame_ratio": 0.8,
                    "energy_std_db": 2.0, "energy_range_db": 4.0,
                    "f0_mean_hz": 200.0, "f0_mean_st": 0.0, "f0_std_st": 0.5,
                    "f0_range_st": 1.0, "voiced_frame_ratio": 0.7,
                }

            def transcribe(self, path, language):
                p = pathlib.Path(path)
                pid = p.stem
                if p.parent.name == "base":
                    return "wrong"  # base gets wrong transcript -> worse CER
                return probe_targets.get(pid, "")

            @staticmethod
            def cos(a, b):
                denom = float(np.linalg.norm(a) * np.linalg.norm(b))
                return float(np.dot(a, b) / denom) if denom else 0.0

        base_summary = {
            "n_probes": 4, "n_outputs_usable": 4, "n_outputs_unusable": 0, "n_asr_graded": 4,
            "cer_mean": 0.30, "speaker_cos_gen_ref_mean": 0.85,
            "speaker_cos_gen_target_real_mean": 0.84, "clone_top1_correct_n": 2,
            "style_abs_f0_std_st": 0.6, "style_abs_energy_std_db": 0.6,
            "clipped_clips": 0, "non_expected_script_clips": 0,
        }
        cand_summary = dict(base_summary, cer_mean=0.10, clone_top1_correct_n=2)
        good_paired = {
            "all": {"cer": {"mean_delta": -0.02, "ci95_high": -0.01}},
            "clone": {"speaker_cos_gen_target_real": {"mean_delta": 0.001, "ci95_low": -0.003}},
            "style": {
                "cer": {"mean_delta": -0.02},
                "abs_f0_std_st": {"mean_delta": 0.0},
                "abs_energy_std_db": {"mean_delta": 0.0},
            },
            "clone_top1": {"base_correct": 2, "cand_correct": 2, "n": 2},
        }
        good_validation = {
            "thresholds": dict(good_thresholds),
            "trusted_languages": ["ml"], "untrusted_languages": [],
            "per_language": {"ml": {"reason": "ok", "trusted": True}},
        }
        no_trust = {
            "thresholds": dict(good_thresholds), "trusted_languages": [], "untrusted_languages": ["ml"],
            "per_language": {"ml": {"reason": "script_ok_rate(0.5<0.8)", "trusted": False}},
        }
        report = build_grade_report(
            probes,
            outputs_dir=outputs_dir,
            models=["base", "cand"],
            eval_dir=eval_dir,
            backend=FakeBackend(),
            supported={"ml"},
            base_model="base",
            candidate_model="cand",
            seed=BOOT_SEED_DEFAULT,
            n_boot=200,
            validation=good_validation,
            report_kind="fresh",
            probes_path=probes_path,
            freeze_info=freeze_info,
        )
        assert report["gates"]["passed"], report["gates"]
        assert report["freeze_sha256"] == freeze_info["freeze_sha256"]
        assert report["models"]["cand"]["summary"]["cer_mean"] < report["models"]["base"]["summary"]["cer_mean"]
        assert report["models"]["cand"]["summary"]["non_expected_script_clips"] == 0
        # Same outputs but untrusted Malayalam must fail the fresh gate.
        report_bad = build_grade_report(
            probes,
            outputs_dir=outputs_dir,
            models=["base", "cand"],
            eval_dir=eval_dir,
            backend=FakeBackend(),
            supported=set(),
            base_model="base",
            candidate_model="cand",
            seed=BOOT_SEED_DEFAULT,
            n_boot=200,
            validation=no_trust,
            report_kind="fresh",
            probes_path=probes_path,
            freeze_info=freeze_info,
        )
        assert not report_bad["gates"]["passed"]
        assert "asr_probe_languages_trusted" in report_bad["gates"]["failed"]
        # Fail-closed report preconditions: missing freeze info / probes / bad cache key.
        for bad_kwargs in (
            {"freeze_info": None},
            {"probes_path": tmp / "missing_probes.json"},
            {"freeze_info": {"freeze_sha256": "nope", "config_sha256": "b" * 64}},
        ):
            kwargs = dict(
                probes=probes, outputs_dir=outputs_dir, models=["base", "cand"],
                eval_dir=eval_dir, backend=FakeBackend(), supported={"ml"},
                base_model="base", candidate_model="cand", seed=BOOT_SEED_DEFAULT,
                n_boot=50, validation=good_validation, report_kind="fresh",
                probes_path=probes_path, freeze_info=freeze_info,
            )
            kwargs.update(bad_kwargs)
            try:
                build_grade_report(**kwargs)
                raise AssertionError(f"bad report kwargs should fail: {list(bad_kwargs)}")
            except ValueError:
                pass
        # Resumable grade cache: same wav/probe hashes reuse rows; changed wav invalidates.
        cache_dir = tmp / "grade_cache"
        rep1 = build_grade_report(
            probes, outputs_dir=outputs_dir, models=["base", "cand"], eval_dir=eval_dir,
            backend=FakeBackend(), supported={"ml"}, base_model="base", candidate_model="cand",
            seed=BOOT_SEED_DEFAULT, n_boot=50, validation=good_validation,
            report_kind="fresh", probes_path=probes_path, freeze_info=freeze_info,
            cache_dir=cache_dir,
        )
        assert rep1["models"]["base"]["cache_hits"] == 0
        rep2 = build_grade_report(
            probes, outputs_dir=outputs_dir, models=["base", "cand"], eval_dir=eval_dir,
            backend=FakeBackend(), supported={"ml"}, base_model="base", candidate_model="cand",
            seed=BOOT_SEED_DEFAULT, n_boot=50, validation=good_validation,
            report_kind="fresh", probes_path=probes_path, freeze_info=freeze_info,
            cache_dir=cache_dir,
        )
        assert rep2["models"]["base"]["cache_hits"] == len(probes), rep2["models"]["base"]
        (outputs_dir / "base" / f"{probes[0]['id']}.wav").write_bytes(b"changed")
        rep3 = build_grade_report(
            probes, outputs_dir=outputs_dir, models=["base"], eval_dir=eval_dir,
            backend=FakeBackend(), supported={"ml"}, base_model="base", candidate_model=None,
            seed=BOOT_SEED_DEFAULT, n_boot=50, validation=good_validation,
            report_kind="dev", probes_path=probes_path, freeze_info=freeze_info,
            cache_dir=cache_dir,
        )
        assert rep3["models"]["base"]["cache_hits"] == len(probes) - 1, rep3["models"]["base"]
        # Dev report keeps v2-compatible models summaries and select-dev can read it.
        dev_report = build_grade_report(
            probes,
            outputs_dir=outputs_dir,
            models=["base", "cand"],
            eval_dir=eval_dir,
            backend=FakeBackend(),
            supported={"ml"},
            base_model="base",
            candidate_model="cand",
            seed=BOOT_SEED_DEFAULT,
            n_boot=200,
            validation=good_validation,
            report_kind="dev",
            probes_path=probes_path,
            freeze_info=freeze_info,
        )
        assert dev_report["gates"] is None
        dev_path = tmp / "dev_report.json"
        atomic_write_json(dev_path, dev_report)
        dec_path = tmp / "dev_decision.json"
        rc = cmd_select_dev(argparse.Namespace(
            report=str(dev_path), out=str(dec_path), mode="pilot", base_model="base",
        ))
        assert rc == 0
        decision = load_json(dec_path)
        assert decision["verdict"] in {"continue_to_full_run", "stop_keep_base"}
        assert decision["selected_model"] is None

        # Pin verification: good pins pass, tampered file fails.
        root = tmp / "repo"
        (root / "train").mkdir(parents=True)
        (root / "train" / "v3_colab_driver.py").write_text("# driver\n", encoding="utf-8")
        (root / "train" / "x.py").write_text("print(1)\n", encoding="utf-8")
        cfg_path = root / "cfg.json"
        base_cfg = {
            "frozen_files_sha256": {
                "train/v3_colab_driver.py": sha256_file(root / "train" / "v3_colab_driver.py"),
                "train/x.py": sha256_file(root / "train" / "x.py"),
            },
            "freeze": {
                "v2_config_sha256": "a" * 64,
                "freeze_sha256": "b" * 64,
                "probes_sha256": "c" * 64,
                "spotcheck_probes_sha256": "d" * 64,
            },
            "gates": {"asr_validation": dict(good_thresholds)},
        }
        atomic_write_json(cfg_path, base_cfg)
        _cfg, info = verify_config_pins(cfg_path, repo_dir=root)
        assert info["verified_files"] == 2
        (root / "train" / "x.py").write_text("tampered\n", encoding="utf-8")
        try:
            verify_config_pins(cfg_path, repo_dir=root)
            raise AssertionError("tampered pin should fail")
        except SystemExit as exc:
            assert "pin mismatch" in str(exc)
        # Missing frozen_files_sha256 / freeze block / unsafe pin paths fail closed.
        for bad_cfg in (
            {"freeze": base_cfg["freeze"], "gates": base_cfg["gates"]},
            dict(base_cfg, frozen_files_sha256={"train/v3_colab_driver.py": "a" * 64}),
            dict(base_cfg, frozen_files_sha256={
                "train/v3_colab_driver.py": sha256_file(root / "train" / "v3_colab_driver.py"),
                "../escape.py": "a" * 64,
            }),
            {k: v for k, v in base_cfg.items() if k != "gates"},
            dict(base_cfg, freeze={k: v for k, v in base_cfg["freeze"].items() if k != "freeze_sha256"}),
        ):
            bad_path = root / "bad_cfg.json"
            atomic_write_json(bad_path, bad_cfg)
            try:
                verify_config_pins(bad_path, repo_dir=root)
                raise AssertionError(f"bad v3 config should fail: {list(bad_cfg)}")
            except SystemExit:
                pass
        # Required pinned config flags fail closed on CLI commands.
        for fn, extra in (
            (cmd_grade, {"outputs_dir": str(outputs_dir), "out": str(tmp / "r.json")}),
            (cmd_validate_asr, {}),
            (cmd_kit, {"base_dir": str(outputs_dir / "base"), "cand_dir": str(outputs_dir / "cand"),
                       "out_dir": str(tmp / "kit")}),
        ):
            ns = argparse.Namespace(eval_dir=str(eval_dir), v3_config=None, frozen_config=None, **extra)
            try:
                fn(ns)
                raise AssertionError(f"{fn.__name__} should require --v3-config/--frozen-config")
            except SystemExit as exc:
                assert "required" in str(exc)
        # Bind verification rejects a fake eval dir / wrong frozen config.
        try:
            verify_frozen_eval_binding(
                dict(base_cfg), eval_dir=eval_dir,
                frozen_config_path=root / "cfg.json",
            )
            raise AssertionError("unbound frozen eval should fail")
        except SystemExit:
            pass
        # Missing/unverifiable pinned config rejected by _require_pinned_inputs.
        for ns in (
            argparse.Namespace(v3_config=None, frozen_config=str(root / "cfg.json")),
            argparse.Namespace(v3_config=str(cfg_path), frozen_config=None),
        ):
            try:
                _require_pinned_inputs(ns, eval_dir=eval_dir)
                raise AssertionError("missing pinned config should fail")
            except SystemExit:
                pass

    print("v3_eval self-test OK")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command")

    def add_model_dirs(p: argparse.ArgumentParser) -> None:
        p.add_argument("--vegam-dir", default="/content/voxforge-v3/models/asr/vegam_ml")
        p.add_argument("--aksabar-dir", default="/content/voxforge-v3/models/asr/aksabar_odia")
        p.add_argument("--systran-dir", default="/content/voxforge-v3/models/asr/systran_medium")
        p.add_argument("--asr-device", default="cuda")
        p.add_argument("--asr-compute-type", default="int8")
        p.add_argument("--speaker-device", default="cuda")

    v = sub.add_parser("validate-asr", help="Validate routed ASR on real reference/target audio")
    v.add_argument("--eval-dir", default="/content/voxforge-v3/eval_frozen")
    v.add_argument("--probes", default=None)
    v.add_argument("--out", default=None)
    v.add_argument("--v3-config", default=None, help="Required: pinned v3 config (path)")
    v.add_argument("--frozen-config", default=None, help="Required: pinned v2 frozen config (path)")
    v.add_argument("--languages", default=None, help="Optional comma list; default all probe languages")
    add_model_dirs(v)

    g = sub.add_parser("grade", help="Grade fresh / spotcheck / dev outputs with routed ASR")
    g.add_argument("--eval-dir", default="/content/voxforge-v3/eval_frozen")
    g.add_argument("--probes", default=None)
    g.add_argument("--outputs-dir", required=True)
    g.add_argument("--models", default=None)
    g.add_argument("--base-model", default="omnivoice_zs")
    g.add_argument("--candidate-model", default=None)
    g.add_argument("--report-kind", choices=["fresh", "spotcheck", "dev"], default="fresh")
    g.add_argument("--out", required=True)
    g.add_argument("--validation-out", default=None)
    g.add_argument("--validate-languages", default=None)
    g.add_argument("--grade-cache-dir", default=None, help="Optional dir for resumable per-probe grade rows")
    g.add_argument("--v3-config", default=None, help="Required: pinned v3 config (path)")
    g.add_argument("--frozen-config", default=None, help="Required: pinned v2 frozen config (path)")
    g.add_argument("--boot-seed", type=int, default=BOOT_SEED_DEFAULT)
    g.add_argument("--boot-n", type=int, default=BOOT_N_DEFAULT)
    add_model_dirs(g)

    d = sub.add_parser("select-dev", help="Apply v2 pre-registered selection rule to a v3 dev report")
    d.add_argument("--report", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--mode", choices=["pilot", "selection"], default="pilot")
    d.add_argument("--base-model", default="omnivoice_zs")

    k = sub.add_parser("kit", help="Build blind A/B listener kit (pinned v2 builder)")
    k.add_argument("--eval-dir", default="/content/voxforge-v3/eval_frozen")
    k.add_argument("--frozen-config", default=None, help="Required: pinned v2 frozen config (path)")
    k.add_argument("--v3-config", default=None, help="Required: pinned v3 config (path)")
    k.add_argument("--probes", default=None)
    k.add_argument("--kinds", default="style,clone")
    k.add_argument("--probe-ids", default=None)
    k.add_argument("--base-dir", required=True)
    k.add_argument("--cand-dir", required=True)
    k.add_argument("--out-dir", required=True)
    k.add_argument("--arm-a-label", default="omnivoice_zs")
    k.add_argument("--arm-b-label", default="omnivoice_lora")
    k.add_argument("--title", default="VoxForge OmniVoice LoRA v3 blind A/B listening kit (R&D-only)")
    k.add_argument("--salt", default="voxforge-v3-omnivoice-lora-20261228")
    k.add_argument("--make-ab-script", default=str(REPO / "eval_indic_mio" / "make_ab_sheet.py"))
    k.add_argument("--force", action="store_true")

    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        args.command = "self-test"
    if not args.self_test and not args.command:
        ap.error("a subcommand is required (or pass --self-test)")
    return args


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args(argv)
    if args.command == "self-test":
        return self_test()
    if args.command == "validate-asr":
        return cmd_validate_asr(args)
    if args.command == "grade":
        return cmd_grade(args)
    if args.command == "select-dev":
        return cmd_select_dev(args)
    if args.command == "kit":
        return cmd_kit(args)
    raise SystemExit(f"ERROR: unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
