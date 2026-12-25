#!/usr/bin/env python3
"""Rebuild the expanded Malayalam Stage A+B dataset and eval probes on Colab.

Stage A: 26 IndicVoices-R train shards (0-25), filtered + bounded 125 clips/shard.
Stage B: 10 Rasa expressive styles x 2 genders x 35 clips via datasets-server rows API.
Eval: 80 style probes (10 styles x 2 genders x 4 pairs, sentence-disjoint from Stage B)
      + 32 clone probes (held-out IndicVoices-R test speakers, 2 pairs/speaker).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import io
import json
import math
import os
import pathlib
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import requests
import soundfile as sf
from scipy.signal import resample_poly

TARGET_SR = 24000
STYLES = ["HAPPY", "ANGER", "SAD", "FEAR", "SURPRISE", "DISGUST", "CONV", "NEWS", "WIKI", "BOOK"]
GENDERS = ["Female", "Male"]
ROWS_URL = "https://datasets-server.huggingface.co/rows"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def norm_text(text):
    return re.sub(r"\s+", " ", str(text or "").strip())


def text_hash(text):
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def as_float(value):
    if value is None or value == "":
        return None
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", str(value))
    if not m:
        return None
    try:
        v = float(m.group(0))
    except ValueError:
        return None
    return None if (math.isnan(v) or math.isinf(v)) else v


def token():
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not tok:
        try:
            from huggingface_hub import get_token
            tok = get_token()
        except Exception:
            tok = None
    if not tok:
        raise SystemExit("ERROR: HF_TOKEN missing")
    return tok


def decode_bytes_to_mono(data: bytes) -> np.ndarray:
    with sf.SoundFile(io.BytesIO(data)) as handle:
        sr = handle.samplerate
        audio = handle.read(dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != TARGET_SR:
        g = math.gcd(sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, sr // g).astype(np.float32)
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2))) if mono.size else 0.0
    if mono.size == 0 or peak < 1e-4 or rms < 1e-4:
        raise RuntimeError("empty or silent audio")
    return mono.astype(np.float32)


def write_wav(path: pathlib.Path, mono: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), mono, TARGET_SR, subtype="PCM_16")
    return round(len(mono) / TARGET_SR, 3)


# ---------------------------------------------------------------- Stage A
def stage_a(args):
    raw_root = args.root / "raw" / "malayalam" / "stage_a_shards"
    logs_root = args.root / "logs" / "stage_a_shards"
    raw_root.mkdir(parents=True, exist_ok=True)
    logs_root.mkdir(parents=True, exist_ok=True)

    def run_shard(i):
        out = raw_root / f"shard_{i:02d}"
        logp = logs_root / f"shard_{i:02d}.log"
        cmd = [
            sys.executable, str(args.fetch_script),
            "--source", "parquet", "--hf-repo", "ai4bharat/indicvoices_r",
            "--parquet", f"Malayalam/train-{i:05d}-of-00115.parquet",
            "--kind", "indicvoices_r", "--config", "Malayalam", "--language", "Malayalam",
            "--split", "train", "--out", str(out),
            "--max-clips", "125", "--max-scan-rows", "20000",
            "--min-duration", "2.0", "--max-duration", "10.0",
            "--min-snr", "10", "--max-cer", "0.2", "--max-per-speaker", "4",
            "--min-distinct-speakers", "30", "--seed", str(666 + i),
        ]
        t0 = time.time()
        with logp.open("w", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=os.environ.copy())
        count = 0
        rows = []
        mp = out / "metadata.jsonl"
        if mp.exists():
            rows = [json.loads(l) for l in mp.read_text(encoding="utf-8").splitlines() if l.strip()]
            count = len(rows)
        log(f"stage_a shard {i:02d} rc={proc.returncode} rows={count} {time.time()-t0:.1f}s")
        if proc.returncode != 0 or count == 0:
            tail = logp.read_text(encoding="utf-8", errors="replace")[-800:]
            raise RuntimeError(f"stage_a shard {i:02d} failed rc={proc.returncode} rows={count}: {tail}")
        for r in rows:
            r["language"] = "ml"
            r["source_split"] = "train"
        return rows

    combined = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.stage_a_workers) as ex:
        futs = [ex.submit(run_shard, i) for i in range(args.stage_a_shards)]
        for fut in concurrent.futures.as_completed(futs):
            combined.extend(fut.result())

    combined.sort(key=lambda r: (r.get("source_shard", ""), r.get("source_row_index", 0)))
    out_raw = args.root / "raw" / "malayalam" / "stage_a_raw"
    out_raw.mkdir(parents=True, exist_ok=True)
    with (out_raw / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for r in combined:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    speakers = {r["speaker_id"] for r in combined if r.get("speaker_id")}
    hours = sum(float(r["duration"]) for r in combined) / 3600.0
    log(f"Stage A combined raw {len(combined)} speakers {len(speakers)} hours {hours:.3f}")
    prep = args.root / "prepared" / "malayalam" / "stage_a"
    proc = subprocess.run([sys.executable, str(args.prepare_script), "--input", str(out_raw), "--out", str(prep)], env=os.environ.copy())
    log(f"PREP stage_a rc {proc.returncode}")
    if proc.returncode != 0:
        raise RuntimeError("prepare stage_a failed")
    rows = [json.loads(l) for l in (prep / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


# ---------------------------------------------------------------- Rasa rows API
def fetch_rows_page(session, token_str, dataset, config, split, offset, length, retries=4):
    headers = {"Authorization": f"Bearer {token_str}"}
    params = {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    last = None
    for attempt in range(retries):
        try:
            r = session.get(ROWS_URL, params=params, headers=headers, timeout=90)
            if r.status_code == 200:
                return r.json().get("rows", [])
            last = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2 * (attempt + 1))
    # One bad page should not kill the whole scan; report it loudly.
    log(f"WARN rows page offset={offset} failed: {last}")
    return []


def scan_rasa_pages(token_str, split, max_pages, page_size=100, workers=5, label="rasa"):
    session = requests.Session()
    pages = {}
    offsets = [p * page_size for p in range(max_pages)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fetch_rows_page, session, token_str, "ai4bharat/Rasa", "Malayalam", split, off, page_size): off for off in offsets}
        for fut in concurrent.futures.as_completed(futs):
            off = futs[fut]
            rows = fut.result()
            pages[off] = rows
            if len(rows) == 0:
                # stop scheduling more would be ideal; with fixed pool just accept empties
                pass
    out = []
    for off in sorted(pages):
        for entry in pages[off]:
            out.append((entry["row"], int(entry.get("row_idx", off))))
    log(f"{label} rows-api scanned rows {len(out)} across pages {len(pages)}")
    return out


def row_to_rasa_candidate(row, idx, split, shard, style_set):
    text = norm_text(row.get("text"))
    if len(text) < 5:
        return None
    dur = as_float(row.get("duration"))
    if dur is not None and not (1.95 <= dur <= 8.05):
        return None
    style = str(row.get("style") or row.get("scenario") or "").strip().upper()
    if style_set and style not in style_set:
        return None
    gender = str(row.get("gender") or "").strip()
    if gender not in GENDERS:
        return None
    return {
        "dataset": "ai4bharat/Rasa", "config": "Malayalam", "split": split, "shard": shard,
        "row_index": idx, "text": text, "text_sha256": text_hash(text),
        "language": "ml", "speaker_id": f"rasa_{gender.lower()}", "speaker_id_proxy": True,
        "style": style, "gender": gender, "district": "", "state": "",
        "scenario": str(row.get("scenario") or ""), "snr": as_float(row.get("snr")),
        "cer": as_float(row.get("cer")), "speaking_rate": as_float(row.get("speaking_rate")),
        "filename": str(row.get("filename") or ""),
    }


def download_rasa_shard(token_str, split, shard_idx, n_shards, workers=4):
    from huggingface_hub import hf_hub_download
    shard = f"Malayalam/{split}-{shard_idx:05d}-of-{n_shards:05d}.parquet"
    t0 = time.time()
    path = hf_hub_download(repo_id="ai4bharat/Rasa", repo_type="dataset", filename=shard, token=token_str)
    log(f"rasa {split} shard {shard_idx:02d} cached {time.time()-t0:.1f}s")
    return shard_idx, path


def scan_rasa_shards(token_str, split, shard_indices, n_shards, workers=4, label="rasa"):
    import pyarrow.parquet as pq
    paths = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(download_rasa_shard, token_str, split, i, n_shards, workers) for i in shard_indices]
        for fut in concurrent.futures.as_completed(futs):
            i, p = fut.result()
            paths[i] = p
    candidates = []
    for i in sorted(paths):
        path = paths[i]
        shard = pathlib.Path(path).name
        pf = pq.ParquetFile(path)
        idx = 0
        for batch in pf.iter_batches(batch_size=128, columns=["filename", "text", "language", "gender", "style", "duration"]):
            for row in batch.to_pylist():
                cand = row_to_rasa_candidate(row, idx, split, shard, set(STYLES))
                if cand:
                    cand["_parquet"] = path
                    cand["_shard_idx"] = i
                    candidates.append(cand)
                idx += 1
    log(f"{label} parquet scanned shards {len(paths)} rows {len(candidates)}")
    return candidates


def materialize_rasa_clips(cands, wav_dir, prefix):
    """cands: list of candidate dicts with _parquet/_shard_idx/row_index. Returns dict key->(wav_path,dur,error)."""
    import pyarrow.parquet as pq
    by_shard = defaultdict(list)
    for c in cands:
        by_shard[c["_parquet"]].append(c)
    out = {}

    def decode_one(item):
        key, c, data = item
        safe = re.sub(r"[^A-Za-z0-9]+", "_", c.get("filename") or f"{prefix}_{c['style']}_{c['gender']}_{c['row_index']}")
        wav_path = wav_dir / f"{prefix}_{safe}_{c['text_sha256'][:8]}.wav"
        try:
            if wav_path.exists() and wav_path.stat().st_size > 1000:
                info = sf.info(str(wav_path))
                dur = round(info.frames / info.samplerate, 3)
            else:
                mono = decode_bytes_to_mono(data)
                dur = write_wav(wav_path, mono)
            if not (1.95 <= dur <= 8.05):
                raise RuntimeError(f"duration {dur} out of range")
            return key, (wav_path, dur, None)
        except Exception as exc:
            return key, (None, None, f"{type(exc).__name__}: {exc}")

    for path, group in by_shard.items():
        wanted = {int(c["row_index"]): c for c in group}
        payload = []
        pf = pq.ParquetFile(path)
        idx = 0
        for batch in pf.iter_batches(batch_size=64, columns=["audio"]):
            for row in batch.to_pylist():
                if idx in wanted:
                    audio = row.get("audio")
                    data = None
                    if isinstance(audio, dict) and audio.get("bytes") is not None:
                        data = audio["bytes"]
                    elif isinstance(audio, (bytes, bytearray)):
                        data = bytes(audio)
                    payload.append((wanted[idx], data))
                idx += 1
        items = []
        for c, data in payload:
            key = (c["_shard_idx"], int(c["row_index"]))
            if data is None:
                out[key] = (None, None, "missing audio bytes")
            else:
                items.append((key, c, data))
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for key, res in ex.map(decode_one, items):
                out[key] = res
    return out


def stage_b(args, tok):
    raw = args.root / "raw" / "malayalam" / "stage_b_raw"
    wav_dir = raw / "wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)
    shard_ids = list(range(0, args.rasa_female_shards)) + list(range(28, 28 + args.rasa_male_shards))
    candidates = scan_rasa_shards(tok, "train", shard_ids, 56, workers=args.shard_workers, label="rasa-train")
    groups = defaultdict(list)
    seen_texts = set()
    for cand in candidates:
        if cand["text_sha256"] in seen_texts:
            continue
        seen_texts.add(cand["text_sha256"])
        groups[(cand["style"], cand["gender"])].append(cand)

    rng = random.Random(666)
    plans = []
    for style in STYLES:
        for gender in GENDERS:
            items = list(groups.get((style, gender), []))
            rng.shuffle(items)
            log(f"B group {style} {gender} available {len(items)} need {args.per_group}")
            if len(items) < args.per_group:
                raise RuntimeError(f"Stage B group {style}/{gender} only {len(items)} < {args.per_group}")
            plans.append((style, gender, items[: args.per_group + args.spares]))
    all_cands = [c for _s, _g, items in plans for c in items]
    clips = materialize_rasa_clips(all_cands, wav_dir, "rasa_train")
    saved_rows = []
    failures = 0
    for style, gender, items in plans:
        good = []
        for c in items:
            key = (c["_shard_idx"], int(c["row_index"]))
            wav_path, dur, err = clips.get(key, (None, None, "not decoded"))
            if err:
                failures += 1
                if failures <= 5:
                    log(f"WARN Stage B decode failed row={c['row_index']}: {err}")
                continue
            good.append((c, wav_path, dur))
        if len(good) < args.per_group:
            raise RuntimeError(f"Stage B group {style}/{gender} decoded only {len(good)} < {args.per_group}")
        for c, wav_path, dur in good[: args.per_group]:
            rec = {k: v for k, v in c.items() if not k.startswith("_")}
            rec.update({
                "sample_id": wav_path.stem,
                "wav_path": str(wav_path.resolve()),
                "wav_rel": f"wavs/{wav_path.name}",
                "duration": dur,
                "sample_rate": TARGET_SR,
                "source_dataset": "ai4bharat/Rasa",
                "source_config": "Malayalam",
                "source_split": "train",
                "source_shard": c.get("shard", "rows-api"),
                "source_row_index": c["row_index"],
                "language": "ml",
            })
            saved_rows.append(rec)
    with (raw / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for r in saved_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    hours = sum(r["duration"] for r in saved_rows) / 3600.0
    log(f"Stage B balanced {len(saved_rows)} speakers {len({r['speaker_id'] for r in saved_rows})} hours {hours:.3f} decode_failures {failures}")
    prep = args.root / "prepared" / "malayalam" / "stage_b"
    proc = subprocess.run([sys.executable, str(args.prepare_script), "--input", str(raw), "--out", str(prep)], env=os.environ.copy())
    log(f"PREP stage_b rc {proc.returncode}")
    if proc.returncode != 0:
        raise RuntimeError("prepare stage_b failed")
    rows = [json.loads(l) for l in (prep / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows


# ---------------------------------------------------------------- probes
def build_style_probes(args, tok, stage_b_hashes, stage_a_hashes):
    audio_dir = args.root / "eval" / "audio" / "style"
    audio_dir.mkdir(parents=True, exist_ok=True)
    candidates = scan_rasa_shards(tok, "test", list(range(args.rasa_test_shards)), 7, workers=args.shard_workers, label="rasa-test")
    groups = defaultdict(list)
    seen = set()
    excluded = stage_b_hashes | stage_a_hashes
    for cand in candidates:
        if cand["text_sha256"] in excluded or cand["text_sha256"] in seen:
            continue
        seen.add(cand["text_sha256"])
        groups[(cand["style"], cand["gender"])].append(cand)

    rng = random.Random(20261224)
    need_each = args.style_per_group * 2  # ref+target per probe
    plans = []
    for style in STYLES:
        for gender in GENDERS:
            items = list(groups.get((style, gender), []))
            if len(items) < need_each:
                raise RuntimeError(f"style probe pool {style}/{gender} has {len(items)} < {need_each}")
            rng.shuffle(items)
            plans.append((style, gender, items[:need_each + 6]))
    log(f"style pool rows {sum(len(v) for v in groups.values())} probes {args.style_per_group * len(plans)}")
    all_cands = [c for _s, _g, items in plans for c in items]
    clips = materialize_rasa_clips(all_cands, audio_dir, "style")
    probes = []
    for style, gender, items in plans:
        good = []
        for c in items:
            key = (c["_shard_idx"], int(c["row_index"]))
            wav_path, dur, err = clips.get(key, (None, None, "not decoded"))
            if err:
                log(f"WARN style probe decode failed row={c['row_index']}: {err}")
                continue
            good.append((c, wav_path, dur))
        if len(good) < need_each:
            raise RuntimeError(f"style probes {style}/{gender} decoded only {len(good)} < {need_each}")
        chosen = good[:need_each]
        for j in range(args.style_per_group):
            ref = chosen[2 * j]
            tgt = chosen[2 * j + 1]
            pid = f"style_{style.lower()}_{gender.lower()}_{j:02d}"
            probes.append({
                "id": pid, "kind": "style", "style": style, "gender": gender,
                "speaker_id": f"rasa_{gender.lower()}",
                "ref_audio": str(ref[1].resolve()), "ref_text": ref[0]["text"],
                "target_text": tgt[0]["text"], "target_wav": str(tgt[1].resolve()),
            })
    return probes


def build_clone_probes(args, tok, stage_a_speakers, stage_a_hashes):
    audio_dir = args.root / "eval" / "audio" / "clone"
    audio_dir.mkdir(parents=True, exist_ok=True)
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    shards = ["Malayalam/test-00000-of-00002.parquet", "Malayalam/test-00001-of-00002.parquet"]
    candidates = []
    idx = 0
    for shard in shards:
        t0 = time.time()
        path = hf_hub_download(repo_id="ai4bharat/indicvoices_r", repo_type="dataset", filename=shard, token=tok)
        log(f"clone test shard {shard} cached {path} {time.time()-t0:.1f}s")
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=64):
            for row in batch.to_pylist():
                text = norm_text(row.get("text"))
                if len(text) < 5:
                    idx += 1
                    continue
                dur = as_float(row.get("duration"))
                if dur is not None and not (1.95 <= dur <= 10.05):
                    idx += 1
                    continue
                spk = str(row.get("speaker_id") or row.get("speakerID") or "").strip()
                if not spk or spk in stage_a_speakers:
                    idx += 1
                    continue
                gender = str(row.get("gender") or "").strip()
                if gender not in GENDERS:
                    idx += 1
                    continue
                audio = row.get("audio")
                data = None
                if isinstance(audio, dict) and audio.get("bytes") is not None:
                    data = audio["bytes"]
                if data is None:
                    idx += 1
                    continue
                style = str(row.get("style") or row.get("scenario") or row.get("task_name") or "")
                candidates.append({
                    "idx": idx, "speaker_id": spk, "gender": gender, "style": style,
                    "text": text, "text_sha256": text_hash(text), "bytes": data,
                })
                idx += 1
    log(f"clone test candidates {len(candidates)} speakers {len({c['speaker_id'] for c in candidates})}")
    # Decode candidates in parallel (audio bytes already local); keep valid actual durations.
    def dec(c):
        try:
            mono = decode_bytes_to_mono(c["bytes"])
            dur = round(len(mono) / TARGET_SR, 3)
            if not (1.95 <= dur <= 10.05):
                return None
            return c, mono, dur
        except Exception:
            return None
    valid = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, args.decode_workers)) as ex:
        for out in ex.map(dec, candidates):
            if out:
                valid.append(out)
    by_spk = defaultdict(list)
    for c, mono, dur in valid:
        by_spk[c["speaker_id"]].append((c, mono, dur))
    pool_speakers = {s: v for s, v in by_spk.items() if len(v) >= 4}
    log(f"clone pool rows {len(valid)} speakers_with_ge4 {len(pool_speakers)} speakers_all {len(by_spk)}")
    if len(pool_speakers) < 16:
        raise RuntimeError(f"clone pool only {len(pool_speakers)} speakers with >=4 clips")
    # Balance genders deterministically, up to 8 speakers per gender (16 total).
    picked = []
    for gender in GENDERS:
        gs = sorted([s for s, v in pool_speakers.items() if v[0][0]["gender"] == gender],
                    key=lambda s: (-len(pool_speakers[s]), s))
        picked.extend(gs[:args.clone_speakers // 2])
    if len(picked) < args.clone_speakers:
        # backfill if one gender has fewer speakers
        rest = sorted([s for s in pool_speakers if s not in picked])
        picked.extend(rest[: args.clone_speakers - len(picked)])
    picked = picked[: args.clone_speakers]
    probes = []
    for si, spk in enumerate(sorted(picked)):
        items = sorted(pool_speakers[spk], key=lambda x: x[0]["idx"])[:4]
        saved = []
        for c, mono, dur in items:
            wav_path = audio_dir / f"clone_{spk}_{c['idx']}_{c['text_sha256'][:8]}.wav"
            if not (wav_path.exists() and wav_path.stat().st_size > 1000):
                write_wav(wav_path, mono)
            saved.append((c, wav_path, dur))
        for j in range(2):
            ref = saved[2 * j]
            tgt = saved[2 * j + 1]
            pid = f"clone_{spk}_{j:02d}"
            probes.append({
                "id": pid, "kind": "clone", "style": ref[0]["style"], "gender": ref[0]["gender"],
                "speaker_id": spk,
                "ref_audio": str(ref[1].resolve()), "ref_text": ref[0]["text"],
                "target_text": tgt[0]["text"], "target_wav": str(tgt[1].resolve()),
            })
    return probes


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/content/voxforge-ml")
    ap.add_argument("--fetch-script", default="/content/voxforge-ml/fetch_slice.py")
    ap.add_argument("--prepare-script", default="/content/voxforge-ml/prepare_dataset.py")
    ap.add_argument("--stage-a-shards", type=int, default=26)
    ap.add_argument("--stage-a-workers", type=int, default=3)
    ap.add_argument("--per-group", type=int, default=35)
    ap.add_argument("--spares", type=int, default=8)
    ap.add_argument("--rasa-female-shards", type=int, default=8)
    ap.add_argument("--rasa-male-shards", type=int, default=8)
    ap.add_argument("--rasa-test-shards", type=int, default=7)
    ap.add_argument("--shard-workers", type=int, default=4)
    ap.add_argument("--style-per-group", type=int, default=4)
    ap.add_argument("--clone-speakers", type=int, default=16)
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument("--fresh-stage-a", action="store_true")
    ap.add_argument("--fresh-stage-b", action="store_true")
    args = ap.parse_args()
    args.root = pathlib.Path(args.root)
    args.root.mkdir(parents=True, exist_ok=True)
    tok = token()
    os.environ["HF_TOKEN"] = tok
    os.environ["HUGGING_FACE_HUB_TOKEN"] = tok
    t_start = time.time()

    stage_a_prep = args.root / "prepared" / "malayalam" / "stage_a" / "metadata.jsonl"
    if stage_a_prep.exists() and not args.fresh_stage_a:
        stage_a_rows = [json.loads(l) for l in stage_a_prep.read_text(encoding="utf-8").splitlines() if l.strip()]
        log(f"reusing prepared Stage A rows {len(stage_a_rows)}")
    else:
        stage_a_rows = stage_a(args)
    stage_b_prep = args.root / "prepared" / "malayalam" / "stage_b" / "metadata.jsonl"
    if stage_b_prep.exists() and not args.fresh_stage_b:
        stage_b_rows = [json.loads(l) for l in stage_b_prep.read_text(encoding="utf-8").splitlines() if l.strip()]
        log(f"reusing prepared Stage B rows {len(stage_b_rows)}")
    else:
        stage_b_rows = stage_b(args, tok)

    # Combined prepared train metadata
    train_dir = args.root / "prepared" / "malayalam" / "train"
    train_dir.mkdir(parents=True, exist_ok=True)
    combined = []
    for r in stage_a_rows + stage_b_rows:
        r = dict(r)
        r["language"] = "ml"
        combined.append(r)
    with (train_dir / "metadata.jsonl").open("w", encoding="utf-8") as fh:
        for r in combined:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stage_a_hashes = {r["text_sha256"] for r in stage_a_rows}
    stage_b_hashes = {r["text_sha256"] for r in stage_b_rows}
    stage_a_speakers = {str(r["speaker_id"]) for r in stage_a_rows if r.get("speaker_id")}
    train_summary = {
        "rows": len(combined),
        "total_hours": round(sum(float(r["duration"]) for r in combined) / 3600.0, 4),
        "unique_speakers": len({r["speaker_id"] for r in combined if r.get("speaker_id")}),
        "unique_styles": len({r["style"] for r in combined if r.get("style")}),
        "unique_languages": sorted({r.get("language") for r in combined if r.get("language")}),
        "stage_a": {
            "rows": len(stage_a_rows),
            "hours": round(sum(float(r["duration"]) for r in stage_a_rows) / 3600.0, 4),
            "speakers": len({r["speaker_id"] for r in stage_a_rows if r.get("speaker_id")}),
            "styles": dict(Counter(r.get("style") or "" for r in stage_a_rows if r.get("style"))),
        },
        "stage_b": {
            "rows": len(stage_b_rows),
            "hours": round(sum(float(r["duration"]) for r in stage_b_rows) / 3600.0, 4),
            "speakers": len({r["speaker_id"] for r in stage_b_rows if r.get("speaker_id")}),
            "styles": dict(Counter(r.get("style") or "" for r in stage_b_rows if r.get("style"))),
            "gender_style": dict(Counter(f"{r.get('style')}|{r.get('gender')}" for r in stage_b_rows)),
        },
        "genders": dict(Counter(r.get("gender") or "" for r in combined if r.get("gender"))),
        "source_datasets": sorted({str(r.get("source_dataset") or "") for r in combined if r.get("source_dataset")}),
    }
    (args.root / "train_data_summary.json").write_text(json.dumps(train_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("TRAIN COMBINED " + json.dumps(train_summary, ensure_ascii=False))

    eval_dir = args.root / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    probes_style = build_style_probes(args, tok, stage_b_hashes, stage_a_hashes)
    probes_clone = build_clone_probes(args, tok, stage_a_speakers, stage_a_hashes)
    probes = probes_style + probes_clone
    if len(probes) != 112:
        raise RuntimeError(f"expected 112 probes, got {len(probes)}")
    ids = [p["id"] for p in probes]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate probe ids")
    for p in probes:
        for k in ("ref_audio", "target_wav"):
            if not pathlib.Path(p[k]).exists():
                raise RuntimeError(f"probe audio missing {p['id']} {k} {p[k]}")
        if p["kind"] == "style":
            if text_hash(p["target_text"]) in stage_b_hashes:
                raise RuntimeError(f"style target text leaks Stage B: {p['id']}")
            if text_hash(p["ref_text"]) in stage_b_hashes:
                raise RuntimeError(f"style ref text leaks Stage B: {p['id']}")
        if p["kind"] == "clone" and p["speaker_id"] in stage_a_speakers:
            raise RuntimeError(f"clone speaker leaks Stage A: {p['id']}")
    (eval_dir / "probes.json").write_text(json.dumps(probes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    design = {
        "n_probes": len(probes),
        "n_clone": len(probes_clone),
        "n_style": len(probes_style),
        "clone": {
            "source": "ai4bharat/indicvoices_r Malayalam/test-00000-of-00002.parquet + test-00001-of-00002.parquet",
            "speakers": len({p["speaker_id"] for p in probes_clone}),
            "probes_per_speaker": 2,
            "clips_per_speaker": 4,
            "speaker_disjoint_from_stage_a": True,
            "genders": dict(Counter(p["gender"] for p in probes_clone)),
        },
        "style": {
            "source": f"ai4bharat/Rasa Malayalam test parquet shards 0-{args.rasa_test_shards - 1} of 7",
            "styles": STYLES,
            "genders": GENDERS,
            "probes_per_style_gender": args.style_per_group,
            "disjoint_clips_per_group": args.style_per_group * 2,
            "target_text_disjoint_from_stage_b": True,
            "ref_text_disjoint_from_stage_b": True,
        },
        "exclusions": {
            "stage_a_train_text_hashes": len(stage_a_hashes),
            "stage_b_train_text_hashes": len(stage_b_hashes),
            "stage_a_train_speakers": len(stage_a_speakers),
        },
        "created_unix": time.time(),
    }
    (eval_dir / "probes_design.json").write_text(json.dumps(design, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    hashes = {
        "stage_a": sorted(stage_a_hashes),
        "stage_b": sorted(stage_b_hashes),
        "all": sorted(stage_a_hashes | stage_b_hashes),
    }
    (eval_dir / "train_text_hashes.json").write_text(json.dumps(hashes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"wrote probes.json {len(probes)} style {len(probes_style)} clone {len(probes_clone)}")
    log(f"ALL DONE elapsed {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
