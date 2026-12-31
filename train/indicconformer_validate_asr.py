#!/usr/bin/env python3
"""Standalone IndicConformer ASR-coverage validation on the pinned eval probes.

Non-pinned R&D helper (not part of the v3 frozen file pins):
  * verifies the pinned v3 config file hashes and v2 frozen-eval binding
    exactly like the v3 evaluator does (fail closed except the known
    timestamp-bound freeze_sha256 mismatch on a fresh freeze);
  * runs the pinned `v3_asr.validate_asr_languages` thresholds/format through
    `v3_eval.run_asr_validation` with `IndicConformerASRBackend` on real
    reference/target audio from `probes.json` + `spotcheck_probes.json`;
  * writes an R&D evidence report and never claims a v3 gate pass.

The output is standalone R&D evidence only: if the fresh freeze SHA differs
from the pinned value, pinned `validate-asr` remains fail-closed by design.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from indicconformer_asr import (  # noqa: E402
    ENGINE_NAME,
    REPO_ID,
    REPO_REVISION,
    SUPPORTED_LANGS,
    IndicConformerASRBackend,
    verify_snapshot,
)
from v2_common import atomic_write_json, load_json, log, sha256_file as common_sha256_file  # noqa: E402
import v3_eval  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-dir", default=str(HERE.parent))
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--v3-config", default=None, help="Default: <repo>/train/v3_eval_frozen_config.json")
    ap.add_argument("--v2-config", default=None, help="Default: <repo>/train/v2_eval_frozen_config.json")
    ap.add_argument("--model-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--languages", default="", help="Comma-separated subset; default all 11 VoxForge langs")
    ap.add_argument("--num-threads", type=int, default=2)
    ap.add_argument("--combined-probes-out", default=None)
    args = ap.parse_args()

    repo_dir = pathlib.Path(args.repo_dir).resolve()
    train_dir = repo_dir / "train"
    eval_dir = pathlib.Path(args.eval_dir).resolve()
    v3_config = pathlib.Path(args.v3_config).resolve() if args.v3_config else (train_dir / "v3_eval_frozen_config.json")
    v2_config = pathlib.Path(args.v2_config).resolve() if args.v2_config else (train_dir / "v2_eval_frozen_config.json")
    model_root = pathlib.Path(args.model_root).resolve()
    out = pathlib.Path(args.out).resolve()

    cfg, pins = v3_eval.verify_config_pins(v3_config, repo_dir=repo_dir)
    log(f"verified v3 config pins: {v3_config} ({pins['verified_files']} files)")

    # Verify the fresh freeze against the pinned v2 config, then record the
    # binding checks transparently (fresh freeze timestamps change freeze_sha256).
    from v2_common import verify_eval_freeze  # local import keeps startup light

    _excl, manifest = verify_eval_freeze(eval_dir, v2_config)
    if not (manifest.get("audit") or {}).get("ok"):
        raise SystemExit("ERROR: frozen eval manifest audit.ok is not true")
    config_sha = common_sha256_file(v2_config)
    fz = cfg["freeze"]
    files = manifest.get("files_sha256") or {}
    checks = {
        "v2_config_sha_matches_pin": config_sha == fz["v2_config_sha256"],
        "probes_sha_matches_pin": files.get("probes.json") == fz["probes_sha256"],
        "spotcheck_probes_sha_matches_pin": files.get("spotcheck_probes.json") == fz["spotcheck_probes_sha256"],
        "freeze_sha_matches_pin": manifest.get("freeze_sha256") == fz["freeze_sha256"],
        "manifest_config_bound": (manifest.get("frozen_config") or {}).get("sha256") == config_sha,
        "audit_ok": bool((manifest.get("audit") or {}).get("ok")),
    }
    log(f"binding checks: {json.dumps(checks)}")
    for key in (
        "v2_config_sha_matches_pin",
        "probes_sha_matches_pin",
        "spotcheck_probes_sha_matches_pin",
        "manifest_config_bound",
        "audit_ok",
    ):
        if not checks[key]:
            raise SystemExit(f"ERROR: frozen eval binding check failed: {key}")
    if not checks["freeze_sha_matches_pin"]:
        log(
            "WARN: fresh freeze_sha256 differs from pinned value (timestamp-bound manifest); "
            f"actual={manifest.get('freeze_sha256')} pinned={fz['freeze_sha256']}; "
            "standalone R&D evidence only, pinned validate-asr remains fail-closed"
        )

    probes_path = eval_dir / "probes.json"
    spot_path = eval_dir / "spotcheck_probes.json"
    probes_main = load_json(probes_path)
    probes_spot = load_json(spot_path)
    if not isinstance(probes_main, list) or not probes_main:
        raise SystemExit(f"ERROR: probes empty or not a list: {probes_path}")
    if not isinstance(probes_spot, list) or not probes_spot:
        raise SystemExit(f"ERROR: spotcheck probes empty or not a list: {spot_path}")
    combined = list(probes_main) + list(probes_spot)

    if args.combined_probes_out:
        combined_path = pathlib.Path(args.combined_probes_out).resolve()
        combined_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(combined_path, combined)
        combined_sha = common_sha256_file(combined_path)
    else:
        payload = json.dumps(combined, ensure_ascii=False, indent=2) + "\n"
        import hashlib

        combined_sha = hashlib.sha256(payload.encode("utf-8")).hexdigest()

    snapshot_report = verify_snapshot(model_root)
    if not snapshot_report["ok"]:
        raise SystemExit(
            "ERROR: IndicConformer pinned snapshot verification failed:\n  "
            + "\n  ".join(snapshot_report["errors"][:20])
        )
    log(f"verified IndicConformer snapshot: {snapshot_report['n_verified']}/{snapshot_report['n_expected']} files")

    languages = [x.strip() for x in args.languages.split(",") if x.strip()] or list(SUPPORTED_LANGS)
    backend = IndicConformerASRBackend(
        model_root,
        num_threads=args.num_threads,
        required_languages=languages,
        verify_hashes=False,  # verified once above; constructor checks required files
        enable_asr=True,
    )
    t0 = time.monotonic()
    validation = v3_eval.run_asr_validation(
        backend, combined, eval_dir, cfg["gates"]["asr_validation"], languages=languages
    )
    validation["elapsed_s"] = round(time.monotonic() - t0, 2)
    validation["probes"] = str(combined_path) if args.combined_probes_out else "in-memory combined probes.json+spotcheck_probes.json"
    validation["probes_sha256"] = combined_sha
    validation["individual_probe_hashes"] = {
        "probes.json": files.get("probes.json"),
        "spotcheck_probes.json": files.get("spotcheck_probes.json"),
    }
    validation["freeze_sha256"] = manifest.get("freeze_sha256")
    validation["v2_config_sha256"] = config_sha
    validation["v3_config_sha256"] = common_sha256_file(v3_config)
    validation["backend"] = {
        "asr": backend.asr_label,
        "whisper_model": backend.whisper_model,
        "engine": ENGINE_NAME,
        "repo_id": REPO_ID,
        "repo_revision": REPO_REVISION,
        "snapshot": {
            "root": snapshot_report["root"],
            "n_verified": snapshot_report["n_verified"],
            "n_expected": snapshot_report["n_expected"],
            "verified_files": snapshot_report["verified"],
        },
    }
    validation["standalone_rnd_validation"] = {
        "pinned_validate_asr_binding": False,
        "pinned_v3_asr_route": False,
        "v3_gate_pass_claimed": False,
        "pinned_binding_checks": checks,
        "pinned_freeze_sha256": fz["freeze_sha256"],
        "actual_freeze_sha256": manifest.get("freeze_sha256"),
        "manifest_config": manifest.get("config"),
        "manifest_counts": manifest.get("counts"),
        "source_revisions": manifest.get("source_revisions"),
        "files_sha256": files,
        "pinned_probe_hashes": {
            "probes_sha256": fz["probes_sha256"],
            "spotcheck_probes_sha256": fz["spotcheck_probes_sha256"],
        },
        "note": (
            "Standalone R&D evidence only. Fresh frozen eval reproduces pinned probe hashes and "
            "config binding; freeze_sha256 differs only because timestamped exclusions/manifest "
            "files are regenerated. Pinned validate-asr remains fail-closed by design. Uses "
            "IndicConformer CTC int8 ONNX instead of the pinned v3 routed Whisper stack; does "
            "not imply v3 gate pass, candidate promotion, or release clearance."
        ),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out, validation)
    log(f"wrote IndicConformer standalone ASR validation report: {out}")
    print(
        json.dumps(
            {
                "trusted_languages": validation["trusted_languages"],
                "untrusted_languages": validation["untrusted_languages"],
                "per_language": {
                    lang: {
                        "trusted": v.get("trusted"),
                        "reason": v.get("reason"),
                        "n_clips": v.get("n_clips"),
                        "script_ok_rate": v.get("script_ok_rate"),
                        "mean_cer": v.get("mean_cer"),
                    }
                    for lang, v in validation["per_language"].items()
                },
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
