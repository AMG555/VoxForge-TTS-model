#!/usr/bin/env python3
"""Build OmniVoice v3 raw JSONL manifests from the pinned v2 bounded data.

Reads ONLY the v2 data directory produced by the pinned
`train/build_v2_data.py` (train/metadata.jsonl + dev/metadata.jsonl + wavs),
verifies its manifest/hash pins, resolves every WAV path, and writes:

  <out>/train.jsonl        raw JSONL for OmniVoice token extraction
  <out>/dev.jsonl          raw JSONL for OmniVoice dev monitoring
  <out>/data_config.json   OmniVoice data config for the tokenized shards
  <out>/manifest.json      counts, hashes, tokenization commands

Row format (OmniVoice docs/data_preparation.md):
  {"id": "...", "audio_path": "...", "text": "...", "language_id": "..."}
`language_id` uses OmniVoice language codes (`or` -> `ory`). Extra provenance
fields (`sample_id`, `clip_id`, `language`, `speaker_id`, `duration`) are kept
as metadata only.

No audio or weights are written to git. CPU-only; `--self-test` uses synthetic
files and no network.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from collections import Counter
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from v2_common import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    load_json,
    load_jsonl,
    log,
    norm_text,
    sha256_file,
    write_jsonl,
)

OMNI_LANG = {"or": "ory"}
SUPPORTED_OMNI_LANGS = {"ml", "hi", "ta", "te", "bn", "kn", "mr", "gu", "pa", "as", "ory"}

DEFAULT_EXPECTED = {
    "train_rows": 8015,
    "dev_rows": 466,
    "train_hours": 13.9509,
    "dev_hours": 0.7887,
}


class ManifestError(RuntimeError):
    pass


def omni_language(lang: str) -> str:
    code = str(lang or "").strip()
    code = OMNI_LANG.get(code, code)
    if code not in SUPPORTED_OMNI_LANGS:
        raise ManifestError(f"language not supported by the pinned OmniVoice run: {lang!r} -> {code!r}")
    return code


def _resolve_wav(data_dir: pathlib.Path, row: dict[str, Any]) -> pathlib.Path:
    rel = row.get("wav_rel")
    if rel:
        p = data_dir / str(rel)
        if p.is_file():
            return p.resolve()
    raw = row.get("wav_path")
    if raw:
        p = pathlib.Path(str(raw))
        if p.is_file():
            return p.resolve()
        marker = "/data_v2/"
        s = str(raw).replace("\\", "/")
        if marker in s:
            rewritten = data_dir / s.split(marker, 1)[1]
            if rewritten.is_file():
                return rewritten.resolve()
    raise ManifestError(
        f"audio file missing for row {row.get('sample_id') or row.get('clip_id')}: "
        f"wav_rel={row.get('wav_rel')!r} wav_path={row.get('wav_path')!r}"
    )


def build_split(
    data_dir: pathlib.Path,
    split: str,
    *,
    verify_audio_hash: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta_path = data_dir / split / "metadata.jsonl"
    if not meta_path.is_file():
        raise ManifestError(f"v2 metadata missing: {meta_path}")
    raw_rows = load_jsonl(meta_path)
    if not raw_rows:
        raise ManifestError(f"v2 metadata empty: {meta_path}")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    total_dur = 0.0
    hash_checked = 0
    for idx, row in enumerate(raw_rows, 1):
        sample_id = str(row.get("sample_id") or "").strip()
        clip_id = str(row.get("clip_id") or "").strip()
        if not sample_id:
            raise ManifestError(f"{meta_path}:{idx}: missing sample_id")
        rid = f"{split}_{sample_id}"
        if rid in seen_ids:
            raise ManifestError(f"{meta_path}:{idx}: duplicate id {rid}")
        seen_ids.add(rid)
        text = norm_text(row.get("text"))
        if not text:
            raise ManifestError(f"{meta_path}:{idx}: empty text for {rid}")
        language = str(row.get("language") or "").strip()
        lang_id = omni_language(language)
        wav = _resolve_wav(data_dir, row)
        expected_hash = str(row.get("wav_sha256") or "").strip()
        if verify_audio_hash:
            actual = sha256_file(wav)
            hash_checked += 1
            if expected_hash and actual != expected_hash:
                raise ManifestError(
                    f"{meta_path}:{idx}: WAV hash mismatch for {rid}: {actual} != {expected_hash}"
                )
        duration = float(row.get("duration") or 0.0)
        total_dur += duration
        rows.append({
            "id": rid,
            "audio_path": str(wav),
            "text": text,
            "language_id": lang_id,
            "sample_id": sample_id,
            "clip_id": clip_id or None,
            "language": language,
            "speaker_id": str(row.get("speaker_id") or ""),
            "duration": round(duration, 3),
            "split": split,
        })
    langs = dict(sorted(Counter(r["language"] for r in rows).items()))
    info = {
        "rows": len(rows),
        "hours": round(total_dur / 3600.0, 4),
        "languages": langs,
        "omni_languages": dict(sorted(Counter(r["language_id"] for r in rows).items())),
        "unique_speakers": len({r["speaker_id"] for r in rows if r["speaker_id"]}),
        "audio_hashes_verified": hash_checked,
        "source_metadata": str(meta_path),
        "source_metadata_sha256": sha256_file(meta_path),
    }
    return rows, info


def build_v3_manifest(
    *,
    data_dir: pathlib.Path | str,
    out_dir: pathlib.Path | str,
    expected: dict[str, Any] | None = None,
    verify_audio_hash: bool = True,
    verify_v2_manifest: bool = True,
) -> dict[str, Any]:
    data_dir = pathlib.Path(data_dir).resolve()
    out_dir = pathlib.Path(out_dir).resolve()
    expected = dict(DEFAULT_EXPECTED if expected is None else expected)

    v2_data_sha = None
    v2_manifest_path = data_dir / "manifest.json"
    if verify_v2_manifest:
        if not v2_manifest_path.is_file():
            raise ManifestError(f"v2 data manifest missing: {v2_manifest_path}")
        v2man = load_json(v2_manifest_path)
        if not (v2man.get("audit") or {}).get("ok"):
            raise ManifestError("v2 data manifest audit.ok is not true")
        v2_data_sha = v2man.get("data_sha256")
        if expected.get("v2_data_sha256") and v2_data_sha != expected["v2_data_sha256"]:
            raise ManifestError(
                f"v2 data_sha256 mismatch: {v2_data_sha} != {expected['v2_data_sha256']}"
            )

    train_rows, train_info = build_split(data_dir, "train", verify_audio_hash=verify_audio_hash)
    dev_rows, dev_info = build_split(data_dir, "dev", verify_audio_hash=verify_audio_hash)
    overlap = sorted({r["id"] for r in train_rows} & {r["id"] for r in dev_rows})
    if overlap:
        raise ManifestError(f"train/dev id overlap: {overlap[:3]}")
    if train_info["rows"] != int(expected["train_rows"]):
        raise ManifestError(f"train row count {train_info['rows']} != expected {expected['train_rows']}")
    if dev_info["rows"] != int(expected["dev_rows"]):
        raise ManifestError(f"dev row count {dev_info['rows']} != expected {expected['dev_rows']}")
    if abs(train_info["hours"] - float(expected["train_hours"])) > 0.01:
        raise ManifestError(f"train hours {train_info['hours']} != expected {expected['train_hours']}")
    if abs(dev_info["hours"] - float(expected["dev_hours"])) > 0.01:
        raise ManifestError(f"dev hours {dev_info['hours']} != expected {expected['dev_hours']}")

    out_dir.mkdir(parents=True, exist_ok=True)
    train_jsonl = out_dir / "train.jsonl"
    dev_jsonl = out_dir / "dev.jsonl"
    write_jsonl(train_jsonl, train_rows)
    write_jsonl(dev_jsonl, dev_rows)

    data_config = {
        "train": [{
            "language_id": "multilingual",
            "manifest_path": [str(out_dir / "tokens" / "train" / "data.lst")],
            "repeat": 1,
        }],
        "dev": [{
            "language_id": "multilingual",
            "manifest_path": [str(out_dir / "tokens" / "dev" / "data.lst")],
            "repeat": 1,
        }],
    }
    data_config_path = out_dir / "data_config.json"
    atomic_write_json(data_config_path, data_config)

    manifest = {
        "schema_version": 1,
        "name": "VoxForge v3 OmniVoice LoRA R&D manifest",
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "v2_manifest_sha256": sha256_file(v2_manifest_path) if v2_manifest_path.is_file() else None,
        "v2_data_sha256": v2_data_sha,
        "train": train_info,
        "dev": dev_info,
        "files_sha256": {
            "train.jsonl": sha256_file(train_jsonl),
            "dev.jsonl": sha256_file(dev_jsonl),
            "data_config.json": sha256_file(data_config_path),
        },
        "tokenization": {
            "train_input": str(train_jsonl),
            "dev_input": str(dev_jsonl),
            "train_dir": str(out_dir / "tokens" / "train"),
            "dev_dir": str(out_dir / "tokens" / "dev"),
        },
    }
    atomic_write_json(out_dir / "manifest.json", manifest)
    return manifest


# --------------------------------------------------------------------------- #
# CPU self-test
# --------------------------------------------------------------------------- #

def self_test() -> int:
    import tempfile

    import numpy as np
    import soundfile as sf

    with tempfile.TemporaryDirectory(prefix="build_v3_manifest_selftest_") as td:
        tmp = pathlib.Path(td)
        data_dir = tmp / "data_v2"
        (data_dir / "wavs").mkdir(parents=True)
        for split, n in (("train", 3), ("dev", 2)):
            d = data_dir / split
            d.mkdir(parents=True)
            rows = []
            for i in range(n):
                sid = f"{split}_s{i}"
                wav_rel = f"wavs/{sid}.wav"
                wav = data_dir / wav_rel
                sr = 24000
                t = np.arange(sr // 2, dtype=np.float32) / sr
                sf.write(str(wav), 0.2 * np.sin(2 * np.pi * 220 * t), sr, format="WAV", subtype="PCM_16")
                langs = ["ml", "or", "hi"]
                rows.append({
                    "sample_id": sid,
                    "clip_id": f"clip:{sid}",
                    "language": langs[i % len(langs)],
                    "speaker_id": f"S{i}",
                    "text": "  പാഠം   ടെസ്റ്റ് " if i == 0 else f"text {i}",
                    "wav_path": f"/content/voxforge-v2/data_v2/{wav_rel}",
                    "wav_rel": wav_rel,
                    "wav_sha256": hashlib.sha256(wav.read_bytes()).hexdigest(),
                    "duration": 0.5,
                })
            write_jsonl(d / "metadata.jsonl", rows)
        atomic_write_json(data_dir / "manifest.json", {
            "audit": {"ok": True}, "data_sha256": "a" * 64,
        })
        expected = {
            "train_rows": 3, "dev_rows": 2, "train_hours": 0.0004, "dev_hours": 0.0003,
            "v2_data_sha256": "a" * 64,
        }
        out = (tmp / "v3_manifest").resolve()
        man = build_v3_manifest(data_dir=data_dir, out_dir=out, expected=expected)
        assert man["train"]["rows"] == 3 and man["dev"]["rows"] == 2
        trows = load_jsonl(out / "train.jsonl")
        assert trows[0]["id"] == "train_train_s0"
        assert trows[0]["text"] == "പാഠം ടെസ്റ്റ്"
        assert trows[1]["language_id"] == "ory"
        assert pathlib.Path(trows[0]["audio_path"]).is_file()
        dcfg = load_json(out / "data_config.json")
        assert dcfg["train"][0]["manifest_path"] == [str(out / "tokens" / "train" / "data.lst")]
        assert dcfg["dev"][0]["manifest_path"] == [str(out / "tokens" / "dev" / "data.lst")]

        # wrong expected count fails loudly
        bad = dict(expected, train_rows=4)
        try:
            build_v3_manifest(data_dir=data_dir, out_dir=tmp / "bad", expected=bad)
            raise AssertionError("expected count failure")
        except ManifestError:
            pass
        # wrong v2 data hash fails loudly
        bad = dict(expected, v2_data_sha256="b" * 64)
        try:
            build_v3_manifest(data_dir=data_dir, out_dir=tmp / "bad2", expected=bad)
            raise AssertionError("expected data hash failure")
        except ManifestError:
            pass
        # corrupted wav hash fails loudly
        wav0 = data_dir / "wavs" / "train_s0.wav"
        sf.write(str(wav0), np.zeros(12000, dtype=np.float32), 24000, format="WAV", subtype="PCM_16")
        try:
            build_v3_manifest(data_dir=data_dir, out_dir=tmp / "bad3", expected=expected)
            raise AssertionError("expected wav hash failure")
        except ManifestError:
            pass

    print("build_v3_manifest self-test OK")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="/content/voxforge-v2/data_v2")
    ap.add_argument("--out-dir", default="/content/voxforge-v3/data_v3")
    ap.add_argument("--config", default=None, help="v3 frozen config (for expected data counts/hash)")
    ap.add_argument("--no-audio-hash", action="store_true", help="skip per-WAV sha256 verification")
    ap.add_argument("--oracle-counts", action="store_true", help="debug: skip expected count checks")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    expected = None
    if args.config:
        cfg = load_json(args.config)
        d = cfg.get("data") or {}
        expected = {
            "train_rows": d["expected_train_rows"],
            "dev_rows": d["expected_dev_rows"],
            "train_hours": d["expected_train_hours"],
            "dev_hours": d["expected_dev_hours"],
            "v2_data_sha256": d["v2_data_sha256"],
        }
    if args.oracle_counts:
        expected = dict(expected or {})
        expected.pop("train_rows", None)
        expected.pop("dev_rows", None)
    man = build_v3_manifest(
        data_dir=args.data_dir,
        out_dir=args.out_dir,
        expected=expected,
        verify_audio_hash=not args.no_audio_hash,
    )
    log(f"v3 manifest built: train={man['train']['rows']} dev={man['dev']['rows']} -> {args.out_dir}")
    print(json.dumps(man, ensure_ascii=False)[:1200])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
