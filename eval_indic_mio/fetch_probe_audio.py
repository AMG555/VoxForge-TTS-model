#!/usr/bin/env python3
"""Re-fetch exact 112 Malayalam probe WAVs (32 clone + 80 style) for Indic-Mio shoot-out.

Downloads ONLY test shards (2 IndicVoices-R + 7 Rasa Malayalam test shards; zero train shards),
matches the exact entries in `train/stage_ab_expanded_evidence/current_run/eval/probes.json`,
writes 24 kHz mono PCM16 WAVs, and emits `probes_local.json` with resolved local paths.
Fails loudly if any probe reference or target clip cannot be matched.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import os
import pathlib
import re
import time
import unicodedata

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 24000
RASA_REV = "632f55c7ac59"
IVR_REV = "5f4495c91d50"


def norm_text(text: str | None) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def text_hash8(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()[:8]


def get_token() -> str:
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
    raise SystemExit("ERROR: HF_TOKEN missing. Set Colab Secret HF_TOKEN (read-only token, Rasa + IndicVoices-R terms accepted).")


def decode_to_mono_24k(data: bytes) -> np.ndarray:
    with sf.SoundFile(io.BytesIO(data)) as handle:
        sr = handle.samplerate
        audio = handle.read(dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    if mono.size == 0 or float(np.max(np.abs(mono))) < 1e-4:
        raise RuntimeError("empty or silent audio clip")
    return mono.astype(np.float32)


def extract_bytes(audio_obj) -> bytes | None:
    if isinstance(audio_obj, dict) and audio_obj.get("bytes") is not None:
        return bytes(audio_obj["bytes"])
    if isinstance(audio_obj, (bytes, bytearray)):
        return bytes(audio_obj)
    return None


def write_wav(path: pathlib.Path, data: bytes) -> float:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 1000:
        info = sf.info(str(path))
        return round(info.frames / float(info.samplerate), 3)
    mono = decode_to_mono_24k(data)
    sf.write(str(path), mono, TARGET_SR, subtype="PCM_16")
    return round(len(mono) / float(TARGET_SR), 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--probes",
        default="train/stage_ab_expanded_evidence/current_run/eval/probes.json",
        help="Committed 112-probe manifest JSON",
    )
    ap.add_argument("--out-dir", default="/content/indic-mio-eval")
    ap.add_argument("--skip-revision-pin", action="store_true", help="Fallback to repo main if pinned short SHA fails")
    args = ap.parse_args()

    out_dir = pathlib.Path(args.out_dir)
    audio_dir = out_dir / "probe_audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    probes_path = pathlib.Path(args.probes)
    if not probes_path.is_file():
        raise SystemExit(f"ERROR: probes file not found: {probes_path}")
    probes = json.loads(probes_path.read_text(encoding="utf-8"))
    tok = get_token()

    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    # Index wanted clips by key -> set of destination filenames
    style_wanted: dict[tuple[str, str, str], set[str]] = {}
    clone_wanted: dict[tuple[str, str], set[str]] = {}
    style_by_hash: dict[str, set[str]] = {}
    clone_by_hash: dict[str, set[str]] = {}

    for p in probes:
        ref_name = pathlib.Path(p["ref_audio"]).name
        tgt_name = pathlib.Path(p["target_wav"]).name
        if p["kind"] == "style":
            style = p["style"].strip().upper()
            gender = p["gender"].strip()
            for txt, fname in ((p["ref_text"], ref_name), (p["target_text"], tgt_name)):
                nt = norm_text(txt)
                style_wanted.setdefault((style, gender, nt), set()).add(fname)
                style_by_hash.setdefault(text_hash8(nt), set()).add(fname)
        else:
            spk = p["speaker_id"].strip()
            for txt, fname in ((p["ref_text"], ref_name), (p["target_text"], tgt_name)):
                nt = norm_text(txt)
                clone_wanted.setdefault((spk, nt), set()).add(fname)
                clone_by_hash.setdefault(f"{spk}_{text_hash8(nt)}", set()).add(fname)

    saved: dict[str, float] = {}

    def download(repo_id: str, filename: str, rev: str | None) -> str:
        kw = {"repo_id": repo_id, "repo_type": "dataset", "filename": filename, "token": tok}
        if rev and not args.skip_revision_pin:
            try:
                return hf_hub_download(**kw, revision=rev)
            except Exception as exc:
                print(f"WARN: revision {rev} failed for {repo_id}/{filename} ({exc}); retrying main", flush=True)
        return hf_hub_download(**kw)

    # 1. Rasa Malayalam test shards (0..6)
    needed_style_files = {fn for s in style_wanted.values() for fn in s}
    print(f"Matching {len(needed_style_files)} unique Rasa style WAVs across 7 test shards...", flush=True)
    for si in range(7):
        if len(needed_style_files - saved.keys()) == 0:
            break
        shard = f"Malayalam/test-{si:05d}-of-00007.parquet"
        t0 = time.time()
        path = download("ai4bharat/Rasa", shard, None)
        pf = pq.ParquetFile(path)
        cols = [c for c in ("filename", "text", "gender", "style", "audio") if c in pf.schema_arrow.names]
        hits = 0
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for row in batch.to_pylist():
                nt = norm_text(row.get("text"))
                style = str(row.get("style") or "").strip().upper()
                gender = str(row.get("gender") or "").strip()
                targets = set(style_wanted.get((style, gender, nt), ()))
                if not targets:
                    h = text_hash8(nt)
                    fname_raw = str(row.get("filename") or "")
                    for cand_fn in style_by_hash.get(h, ()):
                        if fname_raw and re.sub(r"[^A-Za-z0-9]+", "_", fname_raw) in cand_fn:
                            targets.add(cand_fn)
                if not targets:
                    continue
                data = extract_bytes(row.get("audio"))
                if not data:
                    continue
                for fn in targets:
                    if fn not in saved:
                        saved[fn] = write_wav(audio_dir / "style" / fn, data)
                        hits += 1
        print(f"  Rasa test shard {si}/6 done in {time.time()-t0:.1f}s (+{hits} clips, {len(needed_style_files & saved.keys())}/{len(needed_style_files)})", flush=True)

    # 2. IndicVoices-R Malayalam test shards (0..1)
    needed_clone_files = {fn for s in clone_wanted.values() for fn in s}
    print(f"Matching {len(needed_clone_files)} unique IndicVoices-R clone WAVs across 2 test shards...", flush=True)
    for si in range(2):
        if len(needed_clone_files - saved.keys()) == 0:
            break
        shard = f"Malayalam/test-{si:05d}-of-00002.parquet"
        t0 = time.time()
        path = download("ai4bharat/indicvoices_r", shard, None)
        pf = pq.ParquetFile(path)
        cols = [c for c in ("speaker_id", "speakerID", "text", "audio") if c in pf.schema_arrow.names]
        hits = 0
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            for row in batch.to_pylist():
                spk = str(row.get("speaker_id") or row.get("speakerID") or "").strip()
                nt = norm_text(row.get("text"))
                targets = set(clone_wanted.get((spk, nt), ()))
                if not targets:
                    targets.update(clone_by_hash.get(f"{spk}_{text_hash8(nt)}", ()))
                if not targets:
                    continue
                data = extract_bytes(row.get("audio"))
                if not data:
                    continue
                for fn in targets:
                    if fn not in saved:
                        saved[fn] = write_wav(audio_dir / "clone" / fn, data)
                        hits += 1
        print(f"  IV-R test shard {si}/1 done in {time.time()-t0:.1f}s (+{hits} clips, {len(needed_clone_files & saved.keys())}/{len(needed_clone_files)})", flush=True)

    missing_style = sorted(needed_style_files - saved.keys())
    missing_clone = sorted(needed_clone_files - saved.keys())
    if missing_style or missing_clone:
        print(f"ERROR: missing style={len(missing_style)} clone={len(missing_clone)}", flush=True)
        print("  sample missing style:", missing_style[:5], flush=True)
        print("  sample missing clone:", missing_clone[:5], flush=True)
        return 1

    # Write resolved probes manifest
    resolved = []
    for p in probes:
        sub = "style" if p["kind"] == "style" else "clone"
        item = dict(p)
        item["ref_audio"] = str((audio_dir / sub / pathlib.Path(p["ref_audio"]).name).resolve())
        item["target_wav"] = str((audio_dir / sub / pathlib.Path(p["target_wav"]).name).resolve())
        resolved.append(item)

    out_probes = out_dir / "probes_local.json"
    out_probes.write_text(json.dumps(resolved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK: matched and wrote {len(saved)} unique WAVs -> {out_probes} ({len(resolved)} probes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
