#!/usr/bin/env python3
"""Frozen fine-tune v2 evaluation: synth, grade, gates and blind listener kit.

Works on the frozen v2 eval layout (probes.json + spotcheck_probes.json with
ref_audio_rel/target_audio_rel relative to the frozen eval directory) and on
absolute-path probe lists such as dev probes.

Subcommands:
  synth   POST /synthesize on a running VoxForge neural sidecar for every probe
          (resumable; one tag directory per model/checkpoint).
  grade   Grade base + one candidate on fresh Malayalam or spot-check probes
          (Whisper medium where supported, Resemblyzer speaker cosine, clone
          top-1, F0/energy/health, paired bootstrap CIs) and apply the
          pre-registered gates.
  gate    Re-apply fresh or retention gates to an existing grade report.
  kit     Build a blind A/B listening kit with eval_indic_mio/make_ab_sheet.py.
  --self-test  CPU-only synthetic test (no network, no GPU, no token).

Nothing here looks at target-real audio during synthesis; it is used only at
grading time. No uploads; output WAVs stay local (do not commit or redistribute
evaluation audio from CC-BY-4.0 datasets).
"""
from __future__ import annotations

import argparse
import base64
import json
import pathlib
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

from v2_common import (  # noqa: E402
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    load_json,
    log,
    sha256_file,
    verify_eval_freeze,
)
from v2_grade_common import (  # noqa: E402
    BOOT_N_DEFAULT,
    BOOT_SEED_DEFAULT,
    GradingBackend,
    WHISPER_SUPPORTED_LANGS,
    add_clone_top1,
    grade_probe_pair,
    paired_stats,
    summarize_rows,
)

FRESH_GATE_THRESHOLDS: dict[str, float] = {
    "cer_mean_delta_max": 0.0,
    "cer_ci95_high_max": 0.0,
    "clone_target_real_delta_min": 0.0,
    "clone_target_real_ci95_low_min": -0.005,
    "clone_top1_delta_min": 0.0,
    "style_cer_delta_max": 0.0,
    "style_f0_std_delta_max": 0.0,
    "style_energy_std_delta_max": 0.0,
    "clipped_delta_max": 0.0,
    "non_expected_script_max": 0.0,
    "unusable_outputs_max": 0.0,
}

RETENTION_GATE_THRESHOLDS: dict[str, float] = {
    "pooled_supported_cer_delta_max": 0.02,
    "per_language_cer_delta_max": 0.03,
    "non_expected_script_max": 0.0,
    "unusable_outputs_max": 0.0,
}


# --------------------------------------------------------------------------- #
# Probe audio resolution
# --------------------------------------------------------------------------- #


def resolve_probe_audio(probe: dict, which: str, eval_dir: pathlib.Path | str | None = None) -> pathlib.Path:
    """Resolve ref/target audio for a frozen or dev probe.

    Prefers `<eval_dir>/<ref_audio_rel|target_audio_rel>` when an eval dir is
    known, else falls back to the absolute `ref_audio`/`target_wav` path.
    """
    if which not in {"ref", "target"}:
        raise ValueError(f"which must be 'ref' or 'target', got {which!r}")
    rel_key = "ref_audio_rel" if which == "ref" else "target_audio_rel"
    abs_key = "ref_audio" if which == "ref" else "target_wav"
    if eval_dir is not None and probe.get(rel_key):
        p = pathlib.Path(eval_dir) / str(probe[rel_key])
        if p.is_file():
            return p.resolve()
    raw = probe.get(abs_key)
    if raw and pathlib.Path(raw).is_file():
        return pathlib.Path(raw).resolve()
    raise FileNotFoundError(
        f"probe {probe.get('id')}: missing {which} audio "
        f"(rel={rel_key}={probe.get(rel_key)!r}, abs={abs_key}={raw!r}, eval_dir={eval_dir})"
    )


# --------------------------------------------------------------------------- #
# Gate rules (pure)
# --------------------------------------------------------------------------- #


def _num(d: dict | None, key: str) -> float | None:
    if not isinstance(d, dict):
        return None
    value = d.get(key)
    return None if value is None else float(value)


def _paired_val(paired: dict, block: str, metric: str, key: str) -> float | None:
    sub = (paired.get(block) or {}).get(metric)
    return _num(sub, key)


def evaluate_fresh_gates(
    base_summary: dict,
    cand_summary: dict,
    paired: dict,
    thresholds: dict | None = None,
) -> dict:
    """Pre-registered fresh Malayalam pass/fail gates (single checkpoint)."""
    t = dict(FRESH_GATE_THRESHOLDS)
    if thresholds:
        t.update({k: float(v) for k, v in thresholds.items() if k in t})
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    unusable = _num(cand_summary, "n_outputs_unusable")
    add(
        "usable_outputs",
        unusable is not None and unusable <= t["unusable_outputs_max"],
        f"candidate unusable outputs={unusable} (max {t['unusable_outputs_max']})",
    )

    cer_delta = _paired_val(paired, "all", "cer", "mean_delta")
    cer_hi = _paired_val(paired, "all", "cer", "ci95_high")
    add(
        "intelligibility_all_cer",
        cer_delta is not None and cer_hi is not None
        and cer_delta < t["cer_mean_delta_max"] and cer_hi < t["cer_ci95_high_max"],
        f"all CER paired delta={cer_delta} CI95_high={cer_hi} (need delta < {t['cer_mean_delta_max']} and high < {t['cer_ci95_high_max']})",
    )

    tgt_delta = _paired_val(paired, "clone", "speaker_cos_gen_target_real", "mean_delta")
    tgt_lo = _paired_val(paired, "clone", "speaker_cos_gen_target_real", "ci95_low")
    add(
        "clone_target_real_speaker_cosine",
        tgt_delta is not None and tgt_lo is not None
        and tgt_delta >= t["clone_target_real_delta_min"] and tgt_lo >= t["clone_target_real_ci95_low_min"],
        f"clone target-real spk cos delta={tgt_delta} CI95_low={tgt_lo} "
        f"(need delta >= {t['clone_target_real_delta_min']} and low >= {t['clone_target_real_ci95_low_min']})",
    )

    top1 = paired.get("clone_top1") or {}
    b_top = _num(top1, "base_correct")
    c_top = _num(top1, "cand_correct")
    top_n = _num(top1, "n")
    add(
        "clone_top1_not_worse",
        top_n is not None and top_n > 0 and b_top is not None and c_top is not None
        and (c_top - b_top) >= t["clone_top1_delta_min"],
        f"clone top-1 base={b_top} cand={c_top} n={top_n} (need cand - base >= {t['clone_top1_delta_min']})",
    )

    style_cer = _paired_val(paired, "style", "cer", "mean_delta")
    add(
        "style_cer_not_worse",
        style_cer is not None and style_cer <= t["style_cer_delta_max"],
        f"style CER delta={style_cer} (max {t['style_cer_delta_max']})",
    )
    style_f0 = _paired_val(paired, "style", "abs_f0_std_st", "mean_delta")
    add(
        "style_f0_std_dev_not_worse",
        style_f0 is not None and style_f0 <= t["style_f0_std_delta_max"],
        f"style |F0 std| delta={style_f0} (max {t['style_f0_std_delta_max']})",
    )
    style_en = _paired_val(paired, "style", "abs_energy_std_db", "mean_delta")
    add(
        "style_energy_std_dev_not_worse",
        style_en is not None and style_en <= t["style_energy_std_delta_max"],
        f"style |energy std| delta={style_en} (max {t['style_energy_std_delta_max']})",
    )

    b_clip = _num(base_summary, "clipped_clips")
    c_clip = _num(cand_summary, "clipped_clips")
    add(
        "clipped_not_worse",
        b_clip is not None and c_clip is not None and (c_clip - b_clip) <= t["clipped_delta_max"],
        f"clipped clips base={b_clip} cand={c_clip} (delta max {t['clipped_delta_max']})",
    )

    bad_script = _num(cand_summary, "non_expected_script_clips")
    add(
        "no_script_failures",
        bad_script is not None and bad_script <= t["non_expected_script_max"],
        f"candidate non-expected-script clips={bad_script} (max {t['non_expected_script_max']})",
    )

    failed = [c["name"] for c in checks if not c["passed"]]
    return {
        "gate": "fresh_malayalam",
        "thresholds": t,
        "checks": checks,
        "failed": failed,
        "passed": not failed,
        "verdict": "PASS" if not failed else "FAIL",
    }


def evaluate_retention_gates(
    base_summary: dict,
    cand_summary: dict,
    paired: dict,
    paired_by_language: dict,
    *,
    probe_languages: list[str],
    supported_langs: set[str],
    thresholds: dict | None = None,
) -> dict:
    """Pre-registered other-language retention gates for the spot-check.

    ASR classification (CER/script) applies only to Whisper-supported
    languages; unsupported languages (Odia/or by default) are explicitly
    recorded as unaudited for ASR/script and still checked for usable,
    non-silent audio.
    """
    t = dict(RETENTION_GATE_THRESHOLDS)
    if thresholds:
        t.update({k: float(v) for k, v in thresholds.items() if k in t})
    checks: list[dict] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append({"name": name, "passed": bool(passed), "detail": detail})

    unusable = _num(cand_summary, "n_outputs_unusable")
    add(
        "usable_outputs_all_languages",
        unusable is not None and unusable <= t["unusable_outputs_max"],
        f"candidate unusable outputs={unusable} (max {t['unusable_outputs_max']})",
    )

    bad_script = _num(cand_summary, "non_expected_script_clips")
    add(
        "no_script_failures_supported_asr",
        bad_script is not None and bad_script <= t["non_expected_script_max"],
        f"candidate non-expected-script clips={bad_script} (max {t['non_expected_script_max']})",
    )

    pooled = _paired_val(paired, "all", "cer", "mean_delta")
    add(
        "pooled_supported_cer",
        pooled is not None and pooled <= t["pooled_supported_cer_delta_max"],
        f"pooled supported-language CER delta={pooled} (max {t['pooled_supported_cer_delta_max']})",
    )

    unsupported = sorted([l for l in probe_languages if l not in supported_langs])
    supported_present = sorted([l for l in probe_languages if l in supported_langs])
    per_lang: dict[str, dict] = {}
    for lang in supported_present:
        block = paired_by_language.get(lang) or {}
        delta = _paired_val(block, "all", "cer", "mean_delta")
        hi = _paired_val(block, "all", "cer", "ci95_high")
        ok = delta is not None and delta <= t["per_language_cer_delta_max"]
        per_lang[lang] = {"mean_delta": delta, "ci95_high": hi, "passed": ok}
        add(
            f"language_cer_{lang}",
            ok,
            f"{lang} CER delta={delta} CI95_high={hi} (max {t['per_language_cer_delta_max']})",
        )

    failed = [c["name"] for c in checks if not c["passed"]]
    return {
        "gate": "other_language_retention",
        "thresholds": t,
        "checks": checks,
        "per_language": per_lang,
        "supported_asr_languages": supported_present,
        "asr_unsupported_languages": unsupported,
        "asr_note": (
            "Whisper medium does not support these languages; their ASR CER/script was NOT graded. "
            "Only audio health (usable, non-silent, duration) and speaker/style checks apply to them."
            if unsupported
            else "All spot-check languages were ASR-graded."
        ),
        "failed": failed,
        "passed": not failed,
        "verdict": "PASS" if not failed else "FAIL",
    }


# --------------------------------------------------------------------------- #
# Subcommand: synth
# --------------------------------------------------------------------------- #


def _pick_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def cmd_synth(args: argparse.Namespace) -> int:
    eval_dir = pathlib.Path(args.eval_dir).resolve() if args.eval_dir else None
    probes_path = pathlib.Path(args.probes).resolve() if args.probes else (
        (eval_dir / "probes.json") if eval_dir else None
    )
    if probes_path is None or not probes_path.is_file():
        raise SystemExit(f"ERROR: probes file not found: {probes_path}")
    if args.frozen_config:
        if eval_dir is None:
            raise SystemExit("ERROR: --frozen-config requires --eval-dir")
        verify_eval_freeze(eval_dir, args.frozen_config)
        log(f"verified frozen eval against {args.frozen_config}")

    probes = load_json(probes_path)
    if not isinstance(probes, list) or not probes:
        raise SystemExit(f"ERROR: probes file empty or not a list: {probes_path}")
    if args.probe_ids:
        wanted = {x.strip() for x in args.probe_ids.split(",") if x.strip()}
        probes = [p for p in probes if p.get("id") in wanted]
        if not probes:
            raise SystemExit(f"ERROR: no probes matched --probe-ids {sorted(wanted)[:5]}")
    out_root = pathlib.Path(args.outputs_dir).resolve()
    outdir = out_root / args.tag
    outdir.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{args.port}/synthesize"
    logp = outdir / "run.log"
    done = skipped = failed = 0
    t_all = time.time()
    with logp.open("w", encoding="utf-8") as logf:
        for probe in probes:
            pid = str(probe["id"])
            wav_path = outdir / f"{pid}.wav"
            meta_path = outdir / f"{pid}.json"
            if wav_path.exists() and meta_path.exists() and wav_path.stat().st_size > 1000:
                skipped += 1
                logf.write(f"SKIP {pid}\n")
                logf.flush()
                continue
            try:
                ref_path = resolve_probe_audio(probe, "ref", eval_dir)
                ref_bytes = ref_path.read_bytes()
            except Exception as exc:
                failed += 1
                logf.write(f"FAIL {pid} reference error: {type(exc).__name__}: {exc}\n")
                logf.flush()
                log(f"synth FAIL {args.tag} {pid}: reference error {exc}")
                continue
            payload = {
                "text": probe["target_text"],
                "language": str(probe.get("language") or "ml"),
                "reference_audio": base64.b64encode(ref_bytes).decode("ascii"),
                "reference_transcript": probe.get("ref_text") or "",
                "num_step": int(args.steps),
                "seed": int(args.seed),
            }
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            last_err = None
            ok = False
            for attempt in range(max(1, args.retries + 1)):
                req = urllib.request.Request(
                    url,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.perf_counter()
                try:
                    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                        wav_bytes = resp.read()
                        status = resp.status
                        headers = {
                            k.lower(): v for k, v in resp.headers.items()
                            if k.lower().startswith("x-") or k.lower() == "content-type"
                        }
                    elapsed = time.perf_counter() - t0
                    if "audio" not in headers.get("content-type", "").lower():
                        raise RuntimeError(f"unexpected content-type {headers.get('content-type')!r}")
                    if len(wav_bytes) <= 1000:
                        raise RuntimeError(f"response too small ({len(wav_bytes)} bytes)")
                    atomic_write_bytes(wav_path, wav_bytes)
                    meta = {
                        "id": pid,
                        "kind": probe.get("kind"),
                        "tag": args.tag,
                        "status": status,
                        "elapsed_s": round(elapsed, 2),
                        "bytes": len(wav_bytes),
                        "attempt": attempt + 1,
                        "headers": headers,
                        "steps": int(args.steps),
                        "seed": int(args.seed),
                        "language": payload["language"],
                    }
                    atomic_write_json(meta_path, meta)
                    done += 1
                    logf.write(f"OK {pid} {elapsed:.1f}s {len(wav_bytes)}b attempt={attempt + 1}\n")
                    logf.flush()
                    ok = True
                    break
                except Exception as exc:
                    last_err = f"{type(exc).__name__}: {exc}"
                    detail = ""
                    if isinstance(exc, urllib.error.HTTPError):
                        try:
                            detail = exc.read().decode("utf-8", errors="replace")[:400]
                        except Exception:
                            detail = ""
                    logf.write(f"ATTEMPT_FAIL {pid} attempt={attempt + 1} {last_err} {detail}\n")
                    logf.flush()
                    time.sleep(min(2.0, 0.5 * (attempt + 1)))
            if not ok:
                failed += 1
                logf.write(f"FAIL {pid} {last_err}\n")
                logf.flush()
                log(f"synth FAIL {args.tag} {pid}: {last_err}")
        summary = {
            "tag": args.tag,
            "port": args.port,
            "probes": str(probes_path),
            "probes_sha256": sha256_file(probes_path),
            "eval_dir": str(eval_dir) if eval_dir else None,
            "steps": int(args.steps),
            "seed": int(args.seed),
            "total": len(probes),
            "done": done,
            "skipped_existing": skipped,
            "failed": failed,
            "elapsed_s": round(time.time() - t_all, 2),
            "output_dir": str(outdir),
        }
        atomic_write_json(outdir / "synth_report.json", summary)
        logf.write(f"SUMMARY {json.dumps(summary, ensure_ascii=False)}\n")
    log(f"synth {args.tag}: done={done} skipped={skipped} failed={failed} total={len(probes)} elapsed={summary['elapsed_s']}s")
    return 1 if failed else 0


# --------------------------------------------------------------------------- #
# Subcommand: grade
# --------------------------------------------------------------------------- #


def _grade_models(
    probes: list[dict],
    *,
    outputs_dir: pathlib.Path,
    models: list[str],
    eval_dir: pathlib.Path | None,
    backend: GradingBackend,
    supported: set[str],
) -> dict[str, dict]:
    def resolver(probe: dict, which: str) -> pathlib.Path:
        return resolve_probe_audio(probe, which, eval_dir)

    out: dict[str, dict] = {}
    for model in models:
        model_dir = outputs_dir / model
        if not model_dir.is_dir():
            raise SystemExit(f"ERROR: model output dir missing: {model_dir}")
        rows: list[dict] = []
        for probe in probes:
            wav = model_dir / f"{probe['id']}.wav"
            row = grade_probe_pair(
                probe,
                gen_wav=wav,
                backend=backend,
                audio_resolver=resolver,
                supported_langs=supported,
            )
            if row.get("output_usable"):
                row["_gen_path"] = str(wav)
            rows.append(row)
            log(
                f"grade {model}: {probe['id']} kind={probe.get('kind')} "
                f"cer={row.get('asr_cer')} usable={row.get('output_usable')}"
            )
        add_clone_top1(rows, probes, backend, resolver)
        clean_rows = [{k: v for k, v in r.items() if not str(k).startswith("_")} for r in rows]
        by_lang: dict[str, dict] = {}
        for lang in sorted({str(p.get("language") or "") for p in probes}):
            lang_rows = [r for r in rows if str(r.get("language") or "") == lang]
            by_lang[lang] = summarize_rows(lang_rows)
        out[model] = {
            "summary": summarize_rows(rows),
            "by_language": by_lang,
            "rows": clean_rows,
        }
    return out


def _load_grade_context(
    *,
    probes: list[dict],
    models: dict[str, dict],
    base_model: str,
    candidate_model: str,
    seed: int,
    n_boot: int,
) -> tuple[dict, dict[str, dict]]:
    base_rows = models[base_model]["rows"]
    cand_rows = models[candidate_model]["rows"]
    paired = paired_stats(base_rows, cand_rows, seed=seed, n_boot=n_boot)
    paired_by_lang: dict[str, dict] = {}
    for lang in sorted({str(p.get("language") or "") for p in probes}):
        b = [r for r in base_rows if str(r.get("language") or "") == lang]
        c = [r for r in cand_rows if str(r.get("language") or "") == lang]
        if b and c:
            paired_by_lang[lang] = paired_stats(b, c, seed=seed, n_boot=n_boot)
    return paired, paired_by_lang


def cmd_grade(args: argparse.Namespace) -> int:
    eval_dir = pathlib.Path(args.eval_dir).resolve()
    probes_path = pathlib.Path(args.probes).resolve() if args.probes else (eval_dir / "probes.json")
    freeze_manifest = None
    if args.frozen_config:
        _excl, freeze_manifest = verify_eval_freeze(eval_dir, args.frozen_config)
        log(f"verified frozen eval against {args.frozen_config}")
    if not probes_path.is_file():
        raise SystemExit(f"ERROR: probes file missing: {probes_path}")
    probes = load_json(probes_path)
    if not isinstance(probes, list) or not probes:
        raise SystemExit(f"ERROR: probes file empty or not a list: {probes_path}")
    outputs_dir = pathlib.Path(args.outputs_dir).resolve()
    models = [m.strip() for m in args.models.split(",") if m.strip()] if args.models else sorted(
        p.name for p in outputs_dir.iterdir() if p.is_dir()
    )
    if args.base_model not in models:
        raise SystemExit(f"ERROR: base model {args.base_model!r} not in models {models}")
    candidate = args.candidate_model
    if not candidate:
        others = [m for m in models if m != args.base_model]
        if len(others) != 1:
            raise SystemExit(f"ERROR: pass --candidate-model; non-base models are {others}")
        candidate = others[0]
    if candidate not in models or candidate == args.base_model:
        raise SystemExit(f"ERROR: candidate {candidate!r} must be in models and differ from base {args.base_model!r}")
    supported = (
        {c.strip() for c in args.asr_supported_langs.split(",") if c.strip()}
        if args.asr_supported_langs else set(WHISPER_SUPPORTED_LANGS)
    )
    backend = GradingBackend(
        whisper_model=args.asr_model,
        asr_device=args.asr_device,
        asr_compute_type=args.asr_compute_type,
        speaker_device=args.speaker_device,
    )
    model_reports = _grade_models(
        probes,
        outputs_dir=outputs_dir,
        models=models,
        eval_dir=eval_dir,
        backend=backend,
        supported=supported,
    )
    paired, paired_by_lang = _load_grade_context(
        probes=probes,
        models=model_reports,
        base_model=args.base_model,
        candidate_model=candidate,
        seed=args.boot_seed,
        n_boot=args.boot_n,
    )
    probe_languages = sorted({str(p.get("language") or "") for p in probes})
    report: dict = {
        "schema_version": 1,
        "report_kind": args.report_kind,
        "probes": str(probes_path),
        "probes_sha256": sha256_file(probes_path),
        "eval_dir": str(eval_dir),
        "freeze_sha256": freeze_manifest.get("freeze_sha256") if freeze_manifest else None,
        "base_model": args.base_model,
        "candidate_model": candidate,
        "probe_languages": probe_languages,
        "asr_supported_langs": sorted(supported),
        "asr_unsupported_langs": sorted([l for l in probe_languages if l not in supported]),
        "boot_seed": args.boot_seed,
        "boot_n": args.boot_n,
        "backend": {
            "asr": backend.asr_label,
            "speaker": backend.speaker_label,
            "whisper_model": args.asr_model,
        },
        "models": model_reports,
        "paired": paired,
        "paired_by_language": paired_by_lang,
    }
    base_summary = model_reports[args.base_model]["summary"]
    cand_summary = model_reports[candidate]["summary"]
    if args.report_kind == "spotcheck":
        gates = evaluate_retention_gates(
            base_summary,
            cand_summary,
            paired,
            paired_by_lang,
            probe_languages=probe_languages,
            supported_langs=supported,
        )
        report["retention_gates"] = gates
        report["gates"] = gates
    else:
        gates = evaluate_fresh_gates(base_summary, cand_summary, paired)
        report["fresh_gates"] = gates
        report["gates"] = gates
    out = pathlib.Path(args.out).resolve()
    atomic_write_json(out, report)
    log(f"wrote {args.report_kind} grade report: {out}")
    log(f"gates: {gates['verdict']} failed={gates['failed']}")
    return 0 if gates["passed"] else 2


def cmd_gate(args: argparse.Namespace) -> int:
    report = load_json(args.report)
    base = args.base_model or report.get("base_model", "base")
    cand = args.candidate_model or report.get("candidate_model")
    if not cand:
        raise SystemExit("ERROR: candidate model missing from report; pass --candidate-model")
    models = report.get("models") or {}
    if base not in models or cand not in models:
        raise SystemExit(f"ERROR: models {base!r}/{cand!r} missing from report")
    paired = report.get("paired")
    if not paired or report.get("base_model") != base or report.get("candidate_model") != cand:
        # Recompute from stored rows if report pairing differs.
        paired, paired_by_lang = _load_grade_context(
            probes=[{"language": r.get("language")} for r in models[base]["rows"]],
            models=models,
            base_model=base,
            candidate_model=cand,
            seed=args.boot_seed,
            n_boot=args.boot_n,
        )
    else:
        paired_by_lang = report.get("paired_by_language") or {}
    base_summary = models[base]["summary"]
    cand_summary = models[cand]["summary"]
    language = args.language or report.get("report_kind", "fresh")
    if language == "spotcheck":
        probes = load_json(args.probes) if args.probes else None
        if probes:
            probe_langs = sorted({str(p.get("language") or "") for p in probes})
        else:
            probe_langs = report.get("probe_languages") or sorted(paired_by_lang)
        supported = {c.strip() for c in args.asr_supported_langs.split(",") if c.strip()}
        gates = evaluate_retention_gates(
            base_summary,
            cand_summary,
            paired,
            paired_by_lang,
            probe_languages=probe_langs,
            supported_langs=supported,
        )
    else:
        gates = evaluate_fresh_gates(base_summary, cand_summary, paired)
    out = pathlib.Path(args.out).resolve()
    atomic_write_json(out, gates)
    print(json.dumps({"verdict": gates["verdict"], "failed": gates["failed"]}, ensure_ascii=False))
    return 0 if gates["passed"] else 2


# --------------------------------------------------------------------------- #
# Subcommand: kit
# --------------------------------------------------------------------------- #


def cmd_kit(args: argparse.Namespace) -> int:
    eval_dir = pathlib.Path(args.eval_dir).resolve()
    if args.frozen_config:
        verify_eval_freeze(eval_dir, args.frozen_config)
        log(f"verified frozen eval against {args.frozen_config}")
    probes_path = pathlib.Path(args.probes).resolve() if args.probes else (eval_dir / "probes.json")
    probes_all = load_json(probes_path)
    if not isinstance(probes_all, list) or not probes_all:
        raise SystemExit(f"ERROR: probes file empty or not a list: {probes_path}")
    kinds = {k.strip() for k in args.kinds.split(",") if k.strip()} if args.kinds else None
    probes = [p for p in probes_all if kinds is None or p.get("kind") in kinds]
    if args.probe_ids:
        wanted = {x.strip() for x in args.probe_ids.split(",") if x.strip()}
        probes = [p for p in probes if p.get("id") in wanted]
    if not probes:
        raise SystemExit("ERROR: no probes left after filters for listener kit")
    base_dir = pathlib.Path(args.base_dir).resolve()
    cand_dir = pathlib.Path(args.cand_dir).resolve()
    out = pathlib.Path(args.out_dir).resolve()
    if out.exists() and any(p.name != ".gitignore" for p in out.iterdir()) and not args.force:
        raise SystemExit(f"ERROR: kit output dir not empty: {out} (use --force)")
    staging = out.parent / (out.name + "_staging")
    if staging.exists():
        shutil.rmtree(staging)
    refs_dir = staging / "refs"
    tgt_dir = staging / "target_real"
    refs_dir.mkdir(parents=True, exist_ok=True)
    tgt_dir.mkdir(parents=True, exist_ok=True)
    try:
        for p in probes:
            pid = str(p["id"])
            ref_src = resolve_probe_audio(p, "ref", eval_dir)
            tgt_src = resolve_probe_audio(p, "target", eval_dir)
            shutil.copyfile(ref_src, refs_dir / f"{pid}.wav")
            shutil.copyfile(tgt_src, tgt_dir / f"{pid}.wav")
        staged_probes = staging / "probes.json"
        staged_probes.write_text(json.dumps(probes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        make_ab = pathlib.Path(args.make_ab_script).resolve()
        cmd = [
            sys.executable, str(make_ab),
            "--probes", str(staged_probes),
            "--arm-a", f"{args.arm_a_label}={base_dir}",
            "--arm-b", f"{args.arm_b_label}={cand_dir}",
            "--refs-dir", str(refs_dir),
            "--target-real-dir", str(tgt_dir),
            "--out-dir", str(out),
            "--title", args.title,
            "--salt", args.salt,
        ]
        if args.force:
            cmd.append("--force")
        log("kit: " + " ".join(cmd))
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            raise SystemExit(f"ERROR: make_ab_sheet failed rc={proc.returncode}")
    finally:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
    report_path = out / "build_report.json"
    if not report_path.is_file() or not (out / "ab_answer_key.json").is_file():
        raise SystemExit(f"ERROR: kit outputs missing after build: {out}")
    report = load_json(report_path)
    log(
        f"kit built: items={report.get('items_built')} clone={report.get('clone_items')} "
        f"style={report.get('style_items')} refs={report.get('refs_available')} -> {out}"
    )
    return 0


# --------------------------------------------------------------------------- #
# CPU self-test
# --------------------------------------------------------------------------- #


def self_test() -> int:
    import tempfile
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    import numpy as np
    import soundfile as sf

    def wav_bytes(freq: float = 220.0, seconds: float = 1.0, sr: int = 16000) -> bytes:
        import io

        t = np.arange(int(sr * seconds), dtype=np.float32) / sr
        wave = 0.25 * np.sin(2 * np.pi * freq * t)
        buf = io.BytesIO()
        sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    # ---- gates: pass and each fail mode ----
    base_summary = {
        "n_outputs_unusable": 0, "n_asr_graded": 20, "cer_mean": 0.10,
        "speaker_cos_gen_ref_mean": 0.85, "speaker_cos_gen_target_real_mean": 0.84,
        "clone_top1_correct_n": 10, "style_abs_f0_std_st": 0.6, "style_abs_energy_std_db": 0.6,
        "clipped_clips": 0, "non_expected_script_clips": 0,
    }
    cand_summary = dict(base_summary, n_outputs_unusable=0, clipped_clips=0, non_expected_script_clips=0, clone_top1_correct_n=11)
    good_paired = {
        "all": {"cer": {"mean_delta": -0.01, "ci95_high": -0.002}},
        "clone": {"speaker_cos_gen_target_real": {"mean_delta": 0.001, "ci95_low": -0.003}},
        "style": {
            "cer": {"mean_delta": -0.002},
            "abs_f0_std_st": {"mean_delta": -0.01},
            "abs_energy_std_db": {"mean_delta": -0.02},
        },
        "clone_top1": {"base_correct": 10, "cand_correct": 11, "n": 20},
    }
    g = evaluate_fresh_gates(base_summary, cand_summary, good_paired)
    assert g["passed"] and g["verdict"] == "PASS", g
    bad_cer = json.loads(json.dumps(good_paired))
    bad_cer["all"]["cer"] = {"mean_delta": -0.01, "ci95_high": 0.001}
    assert not evaluate_fresh_gates(base_summary, cand_summary, bad_cer)["passed"]
    bad_spk = json.loads(json.dumps(good_paired))
    bad_spk["clone"]["speaker_cos_gen_target_real"] = {"mean_delta": 0.001, "ci95_low": -0.006}
    assert not evaluate_fresh_gates(base_summary, cand_summary, bad_spk)["passed"]
    bad_top1 = json.loads(json.dumps(good_paired))
    bad_top1["clone_top1"]["cand_correct"] = 9
    assert not evaluate_fresh_gates(base_summary, cand_summary, bad_top1)["passed"]
    bad_style = json.loads(json.dumps(good_paired))
    bad_style["style"]["cer"]["mean_delta"] = 0.001
    assert not evaluate_fresh_gates(base_summary, cand_summary, bad_style)["passed"]
    bad_clip = dict(cand_summary, clipped_clips=1)
    assert not evaluate_fresh_gates(base_summary, bad_clip, good_paired)["passed"]
    bad_unusable = dict(cand_summary, n_outputs_unusable=1)
    assert not evaluate_fresh_gates(base_summary, bad_unusable, good_paired)["passed"]
    missing = evaluate_fresh_gates(base_summary, cand_summary, {"all": {}, "clone": {}, "style": {}})
    assert not missing["passed"]

    # ---- retention gates: pass with unsupported or, fail per-language regression ----
    rbase = dict(base_summary, n_asr_graded=9)
    rcand = dict(base_summary, n_asr_graded=9)
    paired_spot = {"all": {"cer": {"mean_delta": 0.005, "ci95_high": 0.02}}}
    pbl = {
        "hi": {"all": {"cer": {"mean_delta": -0.01, "ci95_high": 0.01}}},
        "mr": {"all": {"cer": {"mean_delta": 0.02, "ci95_high": 0.03}}},
    }
    rg = evaluate_retention_gates(
        rbase, rcand, paired_spot, pbl,
        probe_languages=["hi", "mr", "or"],
        supported_langs={"hi", "mr", "ml", "ta"},  # or unsupported
    )
    assert rg["passed"] and rg["asr_unsupported_languages"] == ["or"], rg
    bad_pbl = json.loads(json.dumps(pbl))
    bad_pbl["mr"]["all"]["cer"]["mean_delta"] = 0.031
    assert not evaluate_retention_gates(
        rbase, rcand, paired_spot, bad_pbl,
        probe_languages=["hi", "mr", "or"], supported_langs={"hi", "mr"},
    )["passed"]
    assert not evaluate_retention_gates(
        rbase, dict(rcand, non_expected_script_clips=1), paired_spot, pbl,
        probe_languages=["hi", "mr", "or"], supported_langs={"hi", "mr"},
    )["passed"]
    assert not evaluate_retention_gates(
        rbase, rcand, {"all": {"cer": {"mean_delta": 0.03, "ci95_high": 0.05}}}, pbl,
        probe_languages=["hi", "mr", "or"], supported_langs={"hi", "mr"},
    )["passed"]

    # ---- synthetic frozen-like dir: resolver, synth mock server, kit ----
    with tempfile.TemporaryDirectory(prefix="v2_eval_selftest_") as td:
        tmp = pathlib.Path(td)
        eval_dir = tmp / "eval_frozen"
        (eval_dir / "audio" / "style").mkdir(parents=True)
        probes = []
        for j in range(2):
            ref = eval_dir / "audio" / "style" / f"p{j}_ref.wav"
            tgt = eval_dir / "audio" / "style" / f"p{j}_tgt.wav"
            ref.write_bytes(wav_bytes(180 + j * 10))
            tgt.write_bytes(wav_bytes(200 + j * 10))
            probes.append({
                "id": f"v2_style_test_{j}", "kind": "style", "language": "ml",
                "language_name": "Malayalam", "style": "HAPPY",
                "gender": "Female" if j == 0 else "Male", "speaker_id": "rasa_female",
                "ref_audio": str(ref.resolve()), "target_wav": str(tgt.resolve()),
                "ref_audio_rel": f"audio/style/p{j}_ref.wav",
                "target_audio_rel": f"audio/style/p{j}_tgt.wav",
                "ref_text": "പരീക്ഷണം ഒന്ന്", "target_text": "പരീക്ഷണം രണ്ട്",
            })
        probes_path = eval_dir / "probes.json"
        probes_path.write_text(json.dumps(probes, ensure_ascii=False), encoding="utf-8")
        assert resolve_probe_audio(probes[0], "ref", eval_dir) == (eval_dir / "audio/style/p0_ref.wav").resolve()
        assert resolve_probe_audio(probes[0], "target", None) == pathlib.Path(probes[0]["target_wav"]).resolve()

        # Mock sidecar /synthesize.
        captured: list[dict] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(n)
                if self.path != "/synthesize":
                    self.send_response(404)
                    self.end_headers()
                    return
                payload = json.loads(raw.decode("utf-8"))
                captured.append(payload)
                body = wav_bytes(240, seconds=1.0)
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("X-Test", "1")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *a):  # silence
                pass

        server = HTTPServer(("127.0.0.1", 0), Handler)
        port = int(server.server_address[1])
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()
        try:
            out_root = tmp / "outputs"
            ns = argparse.Namespace(
                port=port, tag="base", probes=str(probes_path), eval_dir=str(eval_dir),
                frozen_config=None, outputs_dir=str(out_root), steps=32, seed=1234,
                retries=0, timeout=20, probe_ids=None,
            )
            rc = cmd_synth(ns)
            assert rc == 0
            assert len(captured) == 2
            assert all(c["language"] == "ml" and c["num_step"] == 32 and c["seed"] == 1234 for c in captured)
            assert all(base64.b64decode(c["reference_audio"])[:4] == b"RIFF" for c in captured)
            assert (out_root / "base" / "v2_style_test_0.wav").stat().st_size > 1000
            # Re-run must skip existing.
            rc2 = cmd_synth(ns)
            assert rc2 == 0
            assert len(captured) == 2
            assert load_json(out_root / "base" / "synth_report.json")["skipped_existing"] == 2
            # A missing reference audio must fail loudly (return 1), never silently pass.
            bad_probes = [dict(probes[0], id="bad_ref", ref_audio_rel="missing.wav", ref_audio=str(tmp / "missing.wav"))]
            bad_path = tmp / "bad_probes.json"
            bad_path.write_text(json.dumps(bad_probes), encoding="utf-8")
            bad_ns = argparse.Namespace(**{**vars(ns), "probes": str(bad_path), "tag": "bad", "probe_ids": None})
            assert cmd_synth(bad_ns) == 1
        finally:
            server.shutdown()
            server.server_close()

        # Candidate outputs (different WAV) and kit build via real make_ab_sheet.
        cand_dir = out_root / "cand"
        cand_dir.mkdir(parents=True)
        for j in range(2):
            (cand_dir / f"v2_style_test_{j}.wav").write_bytes(wav_bytes(260 + j * 5))
        make_ab = REPO / "eval_indic_mio" / "make_ab_sheet.py"
        assert make_ab.is_file(), f"make_ab_sheet.py missing at {make_ab}"
        kit_out = tmp / "kit"
        kns = argparse.Namespace(
            eval_dir=str(eval_dir), frozen_config=None, probes=str(probes_path), kinds="style",
            probe_ids=None, base_dir=str(out_root / "base"), cand_dir=str(cand_dir),
            out_dir=str(kit_out), arm_a_label="base", arm_b_label="candidate",
            title="self-test kit", salt="v2-selftest", force=False,
            make_ab_script=str(make_ab),
        )
        assert cmd_kit(kns) == 0
        assert (kit_out / "ab_rating_sheet.csv").is_file()
        key = load_json(kit_out / "ab_answer_key.json")
        rep = load_json(kit_out / "build_report.json")
        assert len(key) == 2 and rep["items_built"] == 2 and rep["refs_available"] == 2, rep
        assert not (tmp / "kit_staging").exists()

    print("SELF-TEST OK: v2 gates, probe resolver, mock sidecar synth, and blind kit verified.")
    return 0


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command")

    s = sub.add_parser("synth", help="Synthesize probes through a running sidecar")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--tag", required=True, help="Output subdir/tag (e.g. base, cand)")
    s.add_argument("--probes", default=None, help="Probe JSON (default: <eval-dir>/probes.json)")
    s.add_argument("--eval-dir", default="/content/voxforge-v2/eval_frozen")
    s.add_argument("--frozen-config", default=None)
    s.add_argument("--outputs-dir", default="/content/voxforge-v2/eval_outputs")
    s.add_argument("--steps", type=int, default=32)
    s.add_argument("--seed", type=int, default=1234)
    s.add_argument("--retries", type=int, default=1)
    s.add_argument("--timeout", type=float, default=600.0)
    s.add_argument("--probe-ids", default=None, help="Optional comma list of probe ids")

    g = sub.add_parser("grade", help="Grade fresh Malayalam or spot-check outputs")
    g.add_argument("--eval-dir", default="/content/voxforge-v2/eval_frozen")
    g.add_argument("--frozen-config", default=None)
    g.add_argument("--probes", default=None, help="Default: <eval-dir>/probes.json (or spotcheck_probes.json)")
    g.add_argument("--outputs-dir", default="/content/voxforge-v2/eval_outputs")
    g.add_argument("--models", default=None, help="Comma list; default all subdirs of --outputs-dir")
    g.add_argument("--base-model", default="base")
    g.add_argument("--candidate-model", default=None)
    g.add_argument("--report-kind", choices=["fresh", "spotcheck"], default="fresh")
    g.add_argument("--out", required=True)
    g.add_argument("--asr-model", default="medium", help="faster-whisper multilingual model path/name")
    g.add_argument("--asr-device", default="cuda")
    g.add_argument("--asr-compute-type", default="int8")
    g.add_argument("--asr-supported-langs", default=",".join(WHISPER_SUPPORTED_LANGS))
    g.add_argument("--speaker-device", default="cuda")
    g.add_argument("--boot-seed", type=int, default=BOOT_SEED_DEFAULT)
    g.add_argument("--boot-n", type=int, default=BOOT_N_DEFAULT)

    ga = sub.add_parser("gate", help="Re-apply gate rules to an existing grade report")
    ga.add_argument("--report", required=True)
    ga.add_argument("--out", required=True)
    ga.add_argument("--language", choices=["fresh", "spotcheck"], default=None)
    ga.add_argument("--base-model", default=None)
    ga.add_argument("--candidate-model", default=None)
    ga.add_argument("--probes", default=None)
    ga.add_argument("--asr-supported-langs", default=",".join(WHISPER_SUPPORTED_LANGS))
    ga.add_argument("--boot-seed", type=int, default=BOOT_SEED_DEFAULT)
    ga.add_argument("--boot-n", type=int, default=BOOT_N_DEFAULT)

    k = sub.add_parser("kit", help="Build blind A/B listener kit from base/candidate outputs")
    k.add_argument("--eval-dir", default="/content/voxforge-v2/eval_frozen")
    k.add_argument("--frozen-config", default=None)
    k.add_argument("--probes", default=None)
    k.add_argument("--kinds", default="style,clone", help="Comma list of probe kinds (default style,clone)")
    k.add_argument("--probe-ids", default=None)
    k.add_argument("--base-dir", required=True)
    k.add_argument("--cand-dir", required=True)
    k.add_argument("--out-dir", required=True)
    k.add_argument("--arm-a-label", default="base")
    k.add_argument("--arm-b-label", default="candidate")
    k.add_argument("--title", default="VoxForge IndicF5 Malayalam v2 blind A/B listening kit")
    k.add_argument("--salt", default="voxforge-v2-ab")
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
    if args.command == "synth":
        return cmd_synth(args)
    if args.command == "grade":
        return cmd_grade(args)
    if args.command == "gate":
        return cmd_gate(args)
    if args.command == "kit":
        return cmd_kit(args)
    raise SystemExit(f"ERROR: unknown command {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
